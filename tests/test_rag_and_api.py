from fastapi.testclient import TestClient

from app.config import Settings
from app.main import app
from app.services.pdf_parser import PDFDocumentParser, mask_pii
from app.services.rag_retriever import HybridRAGRetriever


def test_mask_pii_redacts_sensitive_identifiers() -> None:
    raw = "Taxpayer PAN ABCDE1234F, Aadhaar 1234 5678 9012, email anoop.test@example.com"
    masked = mask_pii(raw)

    assert "ABCDE1234F" not in masked
    assert "1234 5678 9012" not in masked
    assert "anoop.test@example.com" not in masked
    assert "[REDACTED_PAN]" in masked
    assert "[REDACTED_AADHAAR]" in masked
    assert "[REDACTED_EMAIL]" in masked


def test_pdf_parser_extracts_tabular_form16_text() -> None:
    sample_form16 = """
    Form 16 Part B Summary
    Gross Salary | ₹16,50,000
    House Rent Allowance 10(13A) | Rs. 2,40,000
    Section 80C | 1,50,000
    Section 80D | 25,000
    Short-Term Capital Gains | 40,000
    Total Tax Deducted | 1,20,000
    """
    parser = PDFDocumentParser()
    profile, warnings = parser.parse_text_to_profile(sample_form16)

    assert warnings == []
    assert profile.is_salaried is True
    assert profile.gross_salary == 1_650_000.0
    assert profile.hra_exemption == 240_000.0
    assert profile.section_80c == 150_000.0
    assert profile.section_80d == 25_000.0
    assert profile.capital_gains_stcg == 40_000.0
    assert profile.tds_paid == 120_000.0


def test_hybrid_rag_retriever_returns_relevant_statutory_citations() -> None:
    settings = Settings(qdrant_url=":memory:", kb_data_dir="data/tax_rules")
    retriever = HybridRAGRetriever(settings)
    # Use deterministic hash embeddings during unit test to avoid network model downloads
    retriever._embedder_initialized = True
    retriever._embedder = None

    count = retriever.ingest_directory("data/tax_rules")
    assert count >= 10

    hits = retriever.retrieve("Section 112A long term capital gains 1.25 lakh exemption", top_k=3)
    assert len(hits) == 3
    assert any("capital_gains_111a_112a" in h.doc_id for h in hits)
    assert all(h.rrf_score > 0 for h in hits)


def test_api_endpoints_end_to_end() -> None:
    with TestClient(app) as client:
        root = client.get("/")
        assert root.status_code == 200
        assert "help-me-in-ITR" in root.text

        health = client.get("/health")
        assert health.status_code == 200
        health_data = health.json()
        assert health_data["status"] == "ok"
        assert health_data["indexed_chunks"] >= 10

        health_head = client.head("/health")
        assert health_head.status_code == 200

        analyze = client.post(
            "/api/v1/analyze-itr",
            json={
                "is_salaried": True,
                "gross_salary": 1_200_000,
                "residential_status": "resident",
            },
        )
        assert analyze.status_code == 200
        body = analyze.json()
        assert body["tax_comparison"]["recommended_itr_form"] == "ITR-1"
        assert body["tax_comparison"]["recommended_regime"] == "new"
        assert body["tax_comparison"]["new_regime"]["total_tax_liability"] == 0.0
        assert len(body["citations"]) > 0
        assert body["llm_provider_used"] == "fallback"

        qa = client.post(
            "/api/v1/ask-tax-rules",
            json={"question": "What is the Section 87A rebate under Section 115BAC?", "top_k": 3},
        )
        assert qa.status_code == 200
        qa_body = qa.json()
        assert len(qa_body["citations"]) == 3
        assert qa_body["answer"]
        assert "LLM_PROVIDER" not in qa_body["answer"]

        itr2_qa = client.post(
            "/api/v1/ask-tax-rules",
            json={"question": "who should take itr 2 ?", "top_k": 4},
        )
        assert itr2_qa.status_code == 200
        itr2_body = itr2_qa.json()
        assert "ITR-2" in itr2_body["citations"][0]["section_title"]
        assert "Capital gains" in itr2_body["answer"]

        itr4_qa = client.post(
            "/api/v1/ask-tax-rules",
            json={"question": "who should take itr-4?", "top_k": 4},
        )
        assert itr4_qa.status_code == 200
        itr4_body = itr4_qa.json()
        assert "ITR-4" in itr4_body["citations"][0]["section_title"]
        assert "44ADA" in itr4_body["answer"]

        compare_qa = client.post(
            "/api/v1/ask-tax-rules",
            json={"question": "what is the difference between ITR1 & ITR2", "top_k": 4},
        )
        assert compare_qa.status_code == 200
        compare_body = compare_qa.json()
        top_two_titles = [c["section_title"] for c in compare_body["citations"][:2]]
        assert any("ITR-1" in t for t in top_two_titles)
        assert any("ITR-2" in t for t in top_two_titles)
        assert "**" not in compare_body["answer"]
        assert "ITR-1" in compare_body["answer"] and "ITR-2" in compare_body["answer"]


def test_pdf_parser_ignores_statutory_section_numbers_in_traces_form16() -> None:
    traces_form16 = """
    PART B (Annexure)
    1. Gross Salary
    (a) Salary as per provisions contained in section 17(1) | 26,50,000.00
    (b) Value of perquisites under section 17(2) | 0.00
    2. Less: Allowances to the extent exempt under section 10
    (a) House rent allowance under section 10(13A) | 1,80,000.00
    10. Deductions under Chapter VI-A
    (a) Deduction in respect of life insurance premia, etc. under section 80C | 1,50,000.00
    (b) Deduction in respect of health insurance premia under section 80D | 25,000.00
    Total Tax Deducted at Source | 3,45,000.00
    """
    parser = PDFDocumentParser()
    profile, warnings = parser.parse_text_to_profile(traces_form16)

    assert warnings == []
    assert profile.gross_salary == 2_650_000.0
    assert profile.hra_exemption == 180_000.0
    assert profile.section_80c == 150_000.0
    assert profile.section_80d == 25_000.0
    assert profile.tds_paid == 345_000.0


def test_pdf_parser_extracts_ais_part_b1_b7_and_b3_tables() -> None:
    sample_ais = """
    Annual Information Statement (AIS) Financial Year 2025-26
    SR. NO. | INFORMATION CODE | INFORMATION DESCRIPTION | INFORMATION SOURCE | COUNT | AMOUNT
    1 | TDS-192 | Salary received (Section 192) | J P MORGAN SERVICES INDIA PRIVATE LIMITED | 12 | 18,63,848
    SR. NO. | QUARTER | DATE OF PAYMENT/CREDIT | AMOUNT PAID/CREDITED | TDS DEDUCTED | TDS DEPOSITED | STATUS
    1 | Q4(Jan-Mar) | 31/03/2026 | 1,24,234 | 5,181 | 5,181 | Active
    2 | Q4(Jan-Mar) | 28/02/2026 | 2,15,800 | 25,574 | 25,574 | Active
    SR. NO. | INFORMATION CODE | INFORMATION DESCRIPTION | INFORMATION SOURCE | COUNT | AMOUNT
    2 | TDS-194A | Interest other than "Interest on Securities" received (Section 194A) | HDFC BANK LIMITED | 1 | 50,166
    SR. NO. | QUARTER | DATE OF PAYMENT/CREDIT | AMOUNT PAID/CREDITED | TDS DEDUCTED | TDS DEPOSITED | STATUS
    1 | Q4(Jan-Mar) | 31/03/2026 | 50,166 | 5,017 | 5,017 | Active
    SR. NO. | INFORMATION CODE | INFORMATION DESCRIPTION | INFORMATION SOURCE | COUNT | AMOUNT
    1 | SFT-015 | Dividend income (SFT-015) | I T C LIMITED | 1 | 325
    SR. NO. | INFORMATION CODE | INFORMATION DESCRIPTION | INFORMATION SOURCE | COUNT | AMOUNT
    2 | SFT-016(SB) | Interest income (SFT-016) – Savings | HDFC BANK LIMITED | 1 | 11,647
    SR. NO. | INFORMATION CODE | INFORMATION DESCRIPTION | INFORMATION SOURCE | COUNT | AMOUNT
    3 | SFT-016(SB) | Interest income (SFT-016) – Savings | STATE BANK OF INDIA | 2 | 716
    SR. NO. | INFORMATION CODE | INFORMATION DESCRIPTION | INFORMATION SOURCE | COUNT | AMOUNT
    4 | SFT-016(TD) | Interest income (SFT-016) – Term Deposit | HDFC BANK LIMITED | 2 | 50,166
    SR. NO. | AMC NAME (CODE) | DATE OF SALE/ TRANSFER | SECURITY CLASS | SECURITY NAME | DEBIT TYPE | CREDIT TYPE | ASSET TYPE | QUANTITY | SALE PRICE PER UNIT | SALES CONSIDERATION | STT | COST OF ACQUISITION | UNIT FMV | FAIR MARKET VALUE | INDEXED COST OF ACQUISITION | STATUS
    1 | DSP AMC | 02/05/2025 | Unit of Equity Oriented Mutual Fund | DSP Nifty Next 50 | AMC (redemption) | AMC (purchase) | Short term | 1,243.83 | 25.30 | 31,469 | 0.31 | 30,000.00 | 0 | 0 | 0 | Active
    2 | Quant MF | 02/05/2025 | Unit of Equity Oriented Mutual Fund | Quant Small Cap | AMC (redemption) | AMC (purchase) | Short term | 78.03 | 253.38 | 19,770 | 0.20 | 20,000.14 | 0 | 0 | 0 | Active
    SR. NO. | INFORMATION CODE | INFORMATION DESCRIPTION | INFORMATION SOURCE | COUNT | AMOUNT
    1 | TDS-Ann.II-SAL | Salary (TDS Annexure II) | J P MORGAN SERVICES INDIA PRIVATE LIMITED | 1 | 18,63,845
    SR. NO. | EMPLOYMENT START DATE | EMPLOYMENT END DATE | GROSS SALARY U/S 17(1) | VALUE OF PERQUISITES U/S 17(2) | PROFITS IN LIEU OF SALARY U/S 17(3) | GROSS SALARY | STATUS
    1 | 01/04/2025 | 31/03/2026 | 18,56,578 | 7,267 | 0 | 18,63,845 | Active
    """
    parser = PDFDocumentParser()
    profile, warnings = parser.parse_text_to_profile(sample_ais)

    assert warnings == []
    assert profile.gross_salary == 1_863_845.0
    assert profile.other_sources_income == 62_854.0
    assert profile.capital_gains_stcg == 1_238.86
    assert profile.tds_paid == 35_772.0
