import logging
from typing import List, Tuple

import httpx

from app.config import Settings
from app.schemas.itr_schemas import CitationChunk, TaxComparisonResult
from app.services.pdf_parser import mask_pii

logger = logging.getLogger(__name__)


class LLMClient:
    """Async LLM client supporting Groq, local Ollama, and deterministic zero-key fallback."""

    def __init__(self, settings: Settings):
        self.settings = settings

    @staticmethod
    def _format_citations_block(citations: List[CitationChunk]) -> str:
        lines = []
        for c in citations:
            lines.append(f"[{c.doc_id}] ({c.source_file} — {c.section_title}):\n{c.content}")
        return "\n\n".join(lines)

    @staticmethod
    def _deterministic_itr_fallback(
        comparison: TaxComparisonResult, citations: List[CitationChunk]
    ) -> str:
        """Clean, consumer-friendly filing guide when running without an external LLM key."""
        rec_regime = (
            "New Tax Regime (Section 115BAC)"
            if comparison.recommended_regime == "new"
            else "Old Tax Regime"
        )
        reasons_str = "; ".join(comparison.itr_form_reasons)
        sections_str = ", ".join(c.section_title for c in citations[:3]) or "FY 2025-26 Tax Rules"

        return (
            f"Recommended ITR Form: {comparison.recommended_itr_form}\n"
            f"Why: {reasons_str}\n\n"
            f"Best Tax Regime: {rec_regime}\n"
            f"You save ₹{comparison.tax_savings:,.2f} compared to the alternative "
            f"(New Regime: ₹{comparison.new_regime.total_tax_liability:,.2f} vs "
            f"Old Regime: ₹{comparison.old_regime.total_tax_liability:,.2f}).\n\n"
            f"Filing Checklist:\n"
            f"1. Cross-check Form 16 Part A & B against your AIS and Form 26AS on the Income Tax e-Filing portal.\n"
            f"2. File {comparison.recommended_itr_form} for {comparison.assessment_year} and select the {rec_regime}.\n"
            f"3. Confirm pre-filled TDS credits and complete Aadhaar OTP e-Verification within 30 days of submission.\n\n"
            f"Key Rules Applied: {sections_str}."
        )

    @staticmethod
    def _deterministic_qa_fallback(question: str, citations: List[CitationChunk]) -> str:
        """Return the complete top-ranked statutory guidance cleanly without developer jargon."""
        if not citations:
            return (
                f"No matching Indian tax rules were found for '{question}'. "
                "Try asking about ITR-1, ITR-2, ITR-3, Section 115BAC slabs, Section 87A rebate, "
                "80C/80D/HRA deductions, or Section 111A/112A capital gains."
            )

        primary = citations[0]
        parts = [f"{primary.section_title}\n{primary.content}"]

        # Include a second closely related section if its score is close to the top hit
        if len(citations) > 1 and citations[1].rrf_score >= primary.rrf_score * 0.85:
            secondary = citations[1]
            parts.append(f"Related — {secondary.section_title}\n{secondary.content}")

        return "\n\n".join(parts)

    async def _call_groq(self, system_prompt: str, user_prompt: str, api_key: str) -> str:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.groq_model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": mask_pii(user_prompt)},
            ],
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                self.settings.groq_api_url, headers=headers, json=payload
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()

    async def _call_ollama(self, system_prompt: str, user_prompt: str) -> str:
        payload = {
            "model": self.settings.ollama_model,
            "stream": False,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": mask_pii(user_prompt)},
            ],
        }
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self.settings.ollama_base_url.rstrip('/')}/api/chat",
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["message"]["content"].strip()

    async def generate_filing_guide(
        self, comparison: TaxComparisonResult, citations: List[CitationChunk]
    ) -> Tuple[str, str]:
        """Generate a citation-backed filing guide without altering deterministic numbers."""
        system_prompt = (
            "You are an Indian Income Tax filing assistant for FY 2025-26 (AY 2026-27). "
            "NEVER alter or recalculate any numbers provided by the deterministic TaxEngine. "
            "Cite supporting rules strictly using their [doc_id] tags."
        )
        user_prompt = (
            f"Deterministic TaxEngine Output:\n{comparison.model_dump_json(indent=2)}\n\n"
            f"Retrieved Statutory Context:\n{self._format_citations_block(citations)}\n\n"
            "Produce a concise, step-by-step ITR filing plan referencing the exact [doc_id] citations."
        )

        provider = self.settings.llm_provider
        groq_key = self.settings.resolve_groq_api_key()
        if provider == "groq" and groq_key:
            try:
                return await self._call_groq(system_prompt, user_prompt, groq_key), f"groq:{self.settings.groq_model}"
            except Exception as exc:
                logger.warning("Groq call failed (%s); falling back to deterministic guide.", exc)
        elif provider == "ollama":
            try:
                return await self._call_ollama(system_prompt, user_prompt), f"ollama:{self.settings.ollama_model}"
            except Exception as exc:
                logger.warning("Ollama call failed (%s); falling back to deterministic guide.", exc)

        return self._deterministic_itr_fallback(comparison, citations), "fallback"

    async def answer_tax_question(
        self, question: str, citations: List[CitationChunk]
    ) -> Tuple[str, str]:
        """Answer a natural-language Indian tax question grounded in retrieved chunks."""
        system_prompt = (
            "You are an Indian Income Tax statutory reference assistant for FY 2025-26 (AY 2026-27). "
            "Answer strictly using the provided statutory context and cite each claim with [doc_id]."
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"Retrieved Statutory Context:\n{self._format_citations_block(citations)}"
        )

        provider = self.settings.llm_provider
        groq_key = self.settings.resolve_groq_api_key()
        if provider == "groq" and groq_key:
            try:
                return await self._call_groq(system_prompt, user_prompt, groq_key), f"groq:{self.settings.groq_model}"
            except Exception as exc:
                logger.warning("Groq QA call failed (%s); falling back to deterministic excerpts.", exc)
        elif provider == "ollama":
            try:
                return await self._call_ollama(system_prompt, user_prompt), f"ollama:{self.settings.ollama_model}"
            except Exception as exc:
                logger.warning("Ollama QA call failed (%s); falling back to deterministic excerpts.", exc)

        return self._deterministic_qa_fallback(question, citations), "fallback"
