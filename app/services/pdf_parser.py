from io import BytesIO
import re
from typing import List, Tuple

import pdfplumber

from app.schemas.itr_schemas import TaxpayerProfile

# Regex patterns for PII masking prior to any external LLM call
PAN_REGEX = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
AADHAAR_REGEX = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")

# Statutory section references that must be stripped before extracting rupee amounts
# (prevents matching "17" from "section 17(1)", "10" from "10(13A)", "80" from "80C", etc.)
STATUTORY_REF_REGEX = re.compile(
    r"(?:"
    r"(?:under\s+|u/s\.?\s*)?(?:sec(?:tion)?\.?\s*)?"
    r"(?:17\(\d+\)|10\(\d+[a-z]*\)|16\([a-z]+\)|24\([a-z]+\)|80[a-z]{1,4}(?:\([0-9a-z]+\))*|115bac|111a|112a|87a|192)"
    r"|\b\d{4}-\d{2,4}\b"  # financial/assessment years like 2025-26 or 2025-2026
    r"|\(\d+\)"           # clause numbers like (1), (2)
    r")",
    flags=re.IGNORECASE,
)

AMOUNT_TOKEN_REGEX = re.compile(r"(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)", flags=re.IGNORECASE)


def mask_pii(text: str) -> str:
    """Mask PAN, Aadhaar, and email addresses in text before external LLM calls."""
    masked = PAN_REGEX.sub("[REDACTED_PAN]", text)
    masked = AADHAAR_REGEX.sub("[REDACTED_AADHAAR]", masked)
    masked = EMAIL_REGEX.sub("[REDACTED_EMAIL]", masked)
    return masked


def _extract_amount_from_line(line: str, min_value: float = 0.0) -> float:
    """Strip statutory section numbers from a line and return the rightmost monetary figure."""
    cleaned = STATUTORY_REF_REGEX.sub(" ", line)
    # Remove leading row numbering like "1." or "2(a)"
    cleaned = re.sub(r"^\s*\d+[\.\)]\s*", "", cleaned)

    candidates: List[float] = []
    for match in AMOUNT_TOKEN_REGEX.finditer(cleaned):
        raw = match.group(1).replace(",", "").strip()
        if not raw:
            continue
        try:
            val = float(raw)
        except ValueError:
            continue
        if val >= min_value:
            candidates.append(val)

    if not candidates:
        return 0.0
    # In Indian Form 16 Part B and AIS tables, the final column on the right is the amount
    return candidates[-1]


def _find_line_amount(lines: List[str], label_patterns: List[str], min_value: float = 100.0) -> float:
    """Find the first line matching any label pattern and extract its rightmost rupee amount."""
    for pattern in label_patterns:
        regex = re.compile(pattern, flags=re.IGNORECASE)
        for idx, line in enumerate(lines):
            if regex.search(line):
                val = _extract_amount_from_line(line, min_value=min_value)
                if val > 0:
                    return val
                # Some TRACES Form 16 PDFs wrap the rupee total onto the next line
                if idx + 1 < len(lines):
                    next_val = _extract_amount_from_line(lines[idx + 1], min_value=min_value)
                    if next_val > 0:
                        return next_val
    return 0.0


class PDFDocumentParser:
    """In-memory Form 16 / AIS PDF parser using pdfplumber (never writes uploads to disk)."""

    @staticmethod
    def extract_text_from_bytes(pdf_bytes: bytes, password: str = "") -> str:
        """Read PDF text and tabular rows directly from BytesIO without touching disk."""
        sections: List[str] = []
        with pdfplumber.open(BytesIO(pdf_bytes), password=password or None) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                if page_text:
                    sections.append(page_text)
                tables = page.extract_tables() or []
                for table in tables:
                    for row in table:
                        cells = [
                            " ".join(str(c).split())
                            for c in row
                            if c and str(c).strip()
                        ]
                        if cells:
                            sections.append(" | ".join(cells))
        return "\n".join(sections)

    def parse_text_to_profile(self, combined_text: str) -> Tuple[TaxpayerProfile, List[str]]:
        """Parse extracted Form 16 / AIS text into a structured TaxpayerProfile."""
        warnings: List[str] = []
        lines = [ln.strip() for ln in combined_text.splitlines() if ln.strip()]

        gross_salary = _find_line_amount(
            lines,
            [
                r"Gross\s+Salary",
                r"Total\s+Salary\s+Received",
                r"Salary\s+as\s+per\s+provisions\s+contained\s+in\s+section\s+17\(1\)",
                r"Salary\s+as\s+per\s+provisions",
                r"\bTotal\s*\(a\s*\+\s*b\s*\+\s*c\)",
                r"^Salary\b.*\|",
            ],
            min_value=1000.0,
        )
        hra_exemption = _find_line_amount(
            lines,
            [
                r"House\s+Rent\s+Allowance",
                r"10\(13A\)",
            ],
            min_value=100.0,
        )
        section_80c = _find_line_amount(
            lines,
            [
                r"Section\s+80C\b",
                r"80C\s+Deduction",
                r"under\s+section\s+80C\b",
                r"life\s+insurance\s+premia.*80C",
            ],
            min_value=100.0,
        )
        section_80d = _find_line_amount(
            lines,
            [
                r"Section\s+80D\b",
                r"80D\s+Health\s+Insurance",
                r"health\s+insurance\s+premia.*80D",
            ],
            min_value=100.0,
        )
        section_80ccd_1b = _find_line_amount(
            lines,
            [
                r"80CCD\s*\(1B\)",
            ],
            min_value=100.0,
        )
        other_sources = _find_line_amount(
            lines,
            [
                r"Interest\s+from\s+(?:Savings|Deposits|Other\s+Sources|saving\s+bank)",
                r"Dividend\s+Income",
                r"Income\s+from\s+Other\s+Sources",
            ],
            min_value=10.0,
        )
        stcg = _find_line_amount(
            lines,
            [
                r"Short[\s-]+Term\s+Capital\s+Gain",
                r"\bSTCG\b",
            ],
            min_value=10.0,
        )
        ltcg = _find_line_amount(
            lines,
            [
                r"Long[\s-]+Term\s+Capital\s+Gain",
                r"\bLTCG\b",
            ],
            min_value=10.0,
        )
        tds_paid = _find_line_amount(
            lines,
            [
                r"Total\s+Tax\s+Deducted",
                r"Total\s*\(Rs\.?\).*tax\s+deducted",
                r"TDS\s+Deposited",
                r"Tax\s+Deducted\s+at\s+Source",
                r"Net\s+Tax\s+Payable",
            ],
            min_value=10.0,
        )

        if gross_salary == 0.0 and other_sources == 0.0 and stcg == 0.0 and ltcg == 0.0:
            warnings.append(
                "Could not extract income figures automatically (PDF may be password-protected, scanned, or use a custom employer template). You can enter or adjust figures in the Tax Regime Studio."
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
        self, files: List[Tuple[str, bytes]], password: str = ""
    ) -> Tuple[TaxpayerProfile, List[str]]:
        """Parse one or more Form 16 / AIS PDF byte payloads into a TaxpayerProfile."""
        combined_text_parts: List[str] = []
        warnings: List[str] = []

        for filename, content in files:
            try:
                text = self.extract_text_from_bytes(content, password=password)
                if not text.strip():
                    warnings.append(
                        f"{filename}: No extractable text found (may be a scanned or password-protected PDF)."
                    )
                else:
                    combined_text_parts.append(text)
            except Exception as exc:
                warnings.append(f"{filename}: Could not read PDF ({exc}).")

        profile, parse_warnings = self.parse_text_to_profile("\n".join(combined_text_parts))
        return profile, warnings + parse_warnings
