from io import BytesIO
import re
from typing import List, Tuple

import pdfplumber

from app.schemas.itr_schemas import TaxpayerProfile

# Regex patterns for PII masking prior to any external LLM call
PAN_REGEX = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
AADHAAR_REGEX = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")


def mask_pii(text: str) -> str:
    """Mask PAN, Aadhaar, and email addresses in text before external LLM calls."""
    masked = PAN_REGEX.sub("[REDACTED_PAN]", text)
    masked = AADHAAR_REGEX.sub("[REDACTED_AADHAAR]", masked)
    masked = EMAIL_REGEX.sub("[REDACTED_EMAIL]", masked)
    return masked


def _extract_first_amount(text: str, patterns: List[str]) -> float:
    """Extract the first numeric INR figure matching any of the supplied regex patterns."""
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            raw_num = match.group(1).replace(",", "").strip()
            try:
                return max(0.0, float(raw_num))
            except ValueError:
                continue
    return 0.0


class PDFDocumentParser:
    """In-memory Form 16 / AIS PDF parser using pdfplumber (never writes uploads to disk)."""

    @staticmethod
    def extract_text_from_bytes(pdf_bytes: bytes) -> str:
        """Read PDF text and tabular rows directly from BytesIO without touching disk."""
        sections: List[str] = []
        with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                if page_text:
                    sections.append(page_text)
                tables = page.extract_tables() or []
                for table in tables:
                    for row in table:
                        cells = [str(c).strip() for c in row if c and str(c).strip()]
                        if cells:
                            sections.append(" | ".join(cells))
        return "\n".join(sections)

    def parse_text_to_profile(self, combined_text: str) -> Tuple[TaxpayerProfile, List[str]]:
        """Parse extracted Form 16 / AIS text into a structured TaxpayerProfile."""
        warnings: List[str] = []

        gross_salary = _extract_first_amount(
            combined_text,
            [
                r"Gross\s+Salary[^0-9\n]{0,40}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
                r"Total\s+Salary\s+Received[^0-9\n]{0,40}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
                r"Salary\s+as\s+per\s+provisions[^0-9\n]{0,40}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
            ],
        )
        hra_exemption = _extract_first_amount(
            combined_text,
            [
                r"10\(13A\)[^0-9\n]{0,40}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
                r"House\s+Rent\s+Allowance(?:\s*(?:u/s|section|sec\.?)?\s*10\(13A\))?[^0-9\n]{0,40}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
            ],
        )
        section_80c = _extract_first_amount(
            combined_text,
            [
                r"Section\s+80C\b[^0-9\n]{0,40}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
                r"80C\s+Deduction[^0-9\n]{0,40}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
            ],
        )
        section_80d = _extract_first_amount(
            combined_text,
            [
                r"Section\s+80D\b[^0-9\n]{0,40}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
                r"80D\s+Health\s+Insurance[^0-9\n]{0,40}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
            ],
        )
        section_80ccd_1b = _extract_first_amount(
            combined_text,
            [
                r"80CCD\(1B\)[^0-9\n]{0,40}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
            ],
        )
        other_sources = _extract_first_amount(
            combined_text,
            [
                r"Interest\s+from\s+(?:Savings|Deposits|Other\s+Sources)[^0-9\n]{0,40}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
                r"Dividend\s+Income[^0-9\n]{0,40}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
            ],
        )
        stcg = _extract_first_amount(
            combined_text,
            [
                r"Short[\s-]+Term\s+Capital\s+Gain[s]?[^0-9\n]{0,40}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
                r"\bSTCG\b[^0-9\n]{0,30}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
            ],
        )
        ltcg = _extract_first_amount(
            combined_text,
            [
                r"Long[\s-]+Term\s+Capital\s+Gain[s]?[^0-9\n]{0,40}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
                r"\bLTCG\b[^0-9\n]{0,30}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
            ],
        )
        tds_paid = _extract_first_amount(
            combined_text,
            [
                r"Total\s+Tax\s+Deducted[^0-9\n]{0,40}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
                r"TDS\s+Deposited[^0-9\n]{0,40}(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
            ],
        )

        if gross_salary == 0.0 and other_sources == 0.0 and stcg == 0.0 and ltcg == 0.0:
            warnings.append(
                "Could not extract income figures automatically; verify PDF layout or submit JSON via /api/v1/analyze-itr."
            )

        profile = TaxpayerProfile(
            is_salaried=gross_salary > 0,
            gross_salary=gross_salary,
            other_sources_income=other_sources,
            capital_gains_stcg=stcg,
            capital_gains_ltcg=ltcg,
            hra_exemption=hra_exemption,
            section_80c=section_80c,
            section_80d=section_80d,
            section_80ccd_1b=section_80ccd_1b,
            tds_paid=tds_paid,
        )
        return profile, warnings

    def parse_documents(
        self, files: List[Tuple[str, bytes]]
    ) -> Tuple[TaxpayerProfile, List[str]]:
        """Parse one or more Form 16 / AIS PDF byte payloads into a TaxpayerProfile."""
        combined_text_parts: List[str] = []
        warnings: List[str] = []

        for filename, content in files:
            try:
                text = self.extract_text_from_bytes(content)
                if not text.strip():
                    warnings.append(
                        f"{filename}: No extractable text found (may be a scanned image PDF)."
                    )
                else:
                    combined_text_parts.append(text)
            except Exception as exc:
                warnings.append(f"{filename}: Failed to parse PDF ({exc}).")

        profile, parse_warnings = self.parse_text_to_profile("\n".join(combined_text_parts))
        return profile, warnings + parse_warnings
