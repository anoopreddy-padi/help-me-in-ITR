import logging
import re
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
            lines.append(f"Section: {c.section_title}\n{c.content}")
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
    def _strip_markdown(text: str) -> str:
        """Remove raw markdown bold/code markers for clean plain-text rendering."""
        cleaned = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
        cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
        return cleaned

    @classmethod
    def _deterministic_qa_fallback(cls, question: str, citations: List[CitationChunk]) -> str:
        """Return the complete top-ranked statutory guidance cleanly without developer jargon."""
        if not citations:
            return (
                f"No matching Indian tax rules were found for '{question}'. "
                "Try asking about ITR-1, ITR-2, ITR-3, ITR-4, Section 115BAC slabs, Section 87A rebate, "
                "80C/80D/HRA deductions, or Section 111A/112A capital gains."
            )

        primary = citations[0]
        parts = [f"{primary.section_title}\n{cls._strip_markdown(primary.content)}"]

        # Include closely related sections (essential for comparison questions like ITR-1 vs ITR-2)
        for secondary in citations[1:3]:
            if secondary.rrf_score >= primary.rrf_score * 0.72:
                parts.append(f"{secondary.section_title}\n{cls._strip_markdown(secondary.content)}")

        return "\n\n".join(parts)

    async def _call_groq(self, system_prompt: str, user_prompt: str, api_key: str) -> str:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        # Try configured model first; fall back to Groq's current free-tier production models
        # if an older/deprecated model ID (e.g. llama-3.3-70b-versatile) returns 404.
        candidate_models = [self.settings.groq_model]
        for fallback_model in ("openai/gpt-oss-120b", "openai/gpt-oss-20b"):
            if fallback_model not in candidate_models:
                candidate_models.append(fallback_model)

        last_exc: Exception | None = None
        async with httpx.AsyncClient(timeout=30.0) as client:
            for model_id in candidate_models:
                payload = {
                    "model": model_id,
                    "temperature": 0.1,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": mask_pii(user_prompt)},
                    ],
                }
                if model_id.startswith("openai/gpt-oss"):
                    payload["reasoning_effort"] = "low"

                resp = await client.post(
                    self.settings.groq_api_url, headers=headers, json=payload
                )
                if resp.status_code == 404:
                    logger.warning(
                        "Groq model '%s' returned 404 (%s); trying next model.",
                        model_id,
                        resp.text[:200],
                    )
                    last_exc = httpx.HTTPStatusError(
                        f"404 for model {model_id}", request=resp.request, response=resp
                    )
                    continue
                if resp.status_code >= 400:
                    logger.warning(
                        "Groq HTTP %s response for '%s': %s",
                        resp.status_code,
                        model_id,
                        resp.text[:300],
                    )
                resp.raise_for_status()
                data = resp.json()
                return self._strip_markdown(data["choices"][0]["message"]["content"].strip())

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No Groq models succeeded.")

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
        """Generate a clean, grounded filing guide without altering calculated tax numbers."""
        system_prompt = (
            "You are a helpful Indian Income Tax filing advisor. "
            "NEVER alter or recalculate any numbers provided in the tax calculation JSON. "
            "Write in clear, concise plain text (no markdown bold ** or raw file IDs). "
            "Refer to tax rules by their human-readable names (e.g., Section 115BAC, Section 87A, ITR-2)."
        )
        user_prompt = (
            f"Calculated Tax Comparison:\n{comparison.model_dump_json(indent=2)}\n\n"
            f"Relevant Tax Rules:\n{self._format_citations_block(citations)}\n\n"
            "Write a concise, practical step-by-step ITR filing checklist (under 180 words) "
            "using the exact calculated figures above."
        )

        provider = self.settings.llm_provider
        groq_key = self.settings.resolve_groq_api_key()
        if groq_key and provider in ("groq", "fallback"):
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
            "You are a knowledgeable Indian Income Tax advisor. "
            "Start with a direct 1-2 sentence answer to the user's specific question, followed by "
            "3-5 concise bullet points explaining the relevant rules or next steps. "
            "Use the provided FY 2025-26 (AY 2026-27) tax rule excerpts as your primary source of truth "
            "for slab rates, rebates, and ITR form rules; for broader Indian Income Tax questions not "
            "fully covered in the excerpts (such as term insurance under 80C/10(10D), HRA, or NPS), "
            "answer accurately using established Indian Income Tax Act rules without contradicting the excerpts. "
            "Write in clean plain text (no markdown bold **, no tables, no raw chunk IDs). "
            "Keep the total response concise (under 180 words)."
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"Relevant Tax Rules:\n{self._format_citations_block(citations)}"
        )

        provider = self.settings.llm_provider
        groq_key = self.settings.resolve_groq_api_key()
        if groq_key and provider in ("groq", "fallback"):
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
