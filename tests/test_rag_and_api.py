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
    Annual Information Statement (AIS)
    Part B1-Information relating to tax deducted or collected at source
    Interest from deposit
    2 | TDS-194A | Interest other than "Interest on Securities" received (Section 194A) | HDFC BANK LIMITED
    SR. NO. | QUARTER | DATE OF PAYMENT/CREDIT | AMOUNT PAID/CREDITED
    1 | Q4(Jan-Mar) | 31/03/2026 | 50,166
    Part B7-Any other information in relation to sub-rule (2) of rule 114-I
    1 | TDS-Ann.II-SAL | Salary (TDS Annexure II) | J P MORGAN SERVICES INDIA PRIVATE LIMITED
    SR. NO. | EMPLOYMENT START DATE | EMPLOYMENT END DATE | GROSS SALARY U/S 17(1) | VALUE OF PERQUISITES U/S 17(2)
    1 | 01/04/2025 | 31/03/2026 | 18,56,578 | 7,267
    Part B3-Information relating to payment of taxes
    SR. NO. | FINANCIAL YEAR | MAJOR HEAD | MINOR HEAD | TAX (A) | SURCHARGE (B) | EDUCATION CESS (C) | OTHERS (D) | TOTAL (A+B+C+D)
    1 | 2024-25 | Income Tax | Self Assessment | 5,940 | 0 | 0 | 0 | 5,940
    """
    parser = PDFDocumentParser()
    profile, warnings = parser.parse_text_to_profile(sample_ais)

    assert warnings == []
    assert profile.gross_salary == 1_863_845.0
    assert profile.other_sources_income == 50_166.0
    assert profile.tds_paid == 5_940.0
