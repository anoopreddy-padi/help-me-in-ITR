from typing import List, Tuple

from app.config import Settings
from app.schemas.itr_schemas import (
    AskTaxRulesResponse,
    DocumentExtractionResponse,
    ITRAnalysisResponse,
    TaxpayerProfile,
)
from app.services.llm_client import LLMClient
from app.services.pdf_parser import PDFDocumentParser
from app.services.rag_retriever import HybridRAGRetriever
from app.services.tax_engine import TaxEngine


class AdvisorService:
    """Orchestrates PDF extraction, deterministic tax calculation, Hybrid RAG, and LLM synthesis."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.tax_engine = TaxEngine()
        self.pdf_parser = PDFDocumentParser()
        self.retriever = HybridRAGRetriever(settings)
        self.llm_client = LLMClient(settings)

    def extract_documents(
        self, files: List[Tuple[str, bytes]], password: str = ""
    ) -> DocumentExtractionResponse:
        profile, warnings = self.pdf_parser.parse_documents(files, password=password)
        return DocumentExtractionResponse(
            extracted_profile=profile,
            files_processed=[name for name, _ in files],
            warnings=warnings,
        )

    async def analyze_profile(self, profile: TaxpayerProfile) -> ITRAnalysisResponse:
        comparison = self.tax_engine.compare_regimes(profile)

        query = (
            f"{comparison.recommended_itr_form} eligibility rules "
            f"Section 115BAC New Tax Regime vs Old Tax Regime 87A rebate "
            f"80C 80D HRA deductions FY 2025-26"
        )
        citations = self.retriever.retrieve(query=query, top_k=4)
        filing_guide, provider_used = await self.llm_client.generate_filing_guide(
            comparison=comparison, citations=citations
        )

        return ITRAnalysisResponse(
            tax_comparison=comparison,
            citations=citations,
            filing_guide=filing_guide,
            llm_provider_used=provider_used,
        )

    async def ask_tax_rules(
        self, question: str, top_k: int = 4
    ) -> AskTaxRulesResponse:
        citations = self.retriever.retrieve(query=question, top_k=top_k)
        answer, provider_used = await self.llm_client.answer_tax_question(
            question=question, citations=citations
        )
        return AskTaxRulesResponse(
            question=question,
            answer=answer,
            citations=citations,
            llm_provider_used=provider_used,
        )
