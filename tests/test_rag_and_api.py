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
