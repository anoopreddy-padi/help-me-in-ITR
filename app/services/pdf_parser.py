from io import BytesIO
import re
from typing import Dict, List, Optional, Tuple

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
    r"(?:17\(\d+\)|10\(\d+[a-z]*\)|16\([a-z]+\)|24\([a-z]+\)|80[a-z]{1,4}(?:\s*\([0-9a-z]+\))*|115bac(?:\([0-9a-z]+\))?|111a|112a|87a|192(?:\([0-9a-z]+\))?|194[a-z]*)"
    r"|\b\d{4}-\d{2,4}\b"        # financial/assessment years like 2025-26 or 2024-2025
    r"|\[[0-9a-z\+\-\(\)]+\]"    # formula annotations like [1(d)-2(i)] or [4(a)+4(b)+4(c)]
    r"|\([0-9a-z]+\)"            # clause numbers like (1), (2), (a), (d)
    r")",
    flags=re.IGNORECASE,
)

AMOUNT_TOKEN_REGEX = re.compile(r"(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)", flags=re.IGNORECASE)
PURE_NUMBER_REGEX = re.compile(r"^\s*(?:Rs\.?|INR|₹)?\s*([\d,]+(?:\.\d{1,2})?)\s*$", flags=re.IGNORECASE)
DATE_REGEX = re.compile(r"\b\d{2}[/-]\d{2}[/-]\d{4}\b")


def mask_pii(text: str) -> str:
    """Mask PAN, Aadhaar, and email addresses in text before external LLM calls."""
    masked = PAN_REGEX.sub("[REDACTED_PAN]", text)
    masked = AADHAAR_REGEX.sub("[REDACTED_AADHAAR]", masked)
    masked = EMAIL_REGEX.sub("[REDACTED_EMAIL]", masked)
    return masked


def _parse_pure_number(cell: str) -> Optional[float]:
    """Parse a single table cell as a monetary float, ignoring dates and non-numeric strings."""
    cleaned = cell.strip()
    if not cleaned or DATE_REGEX.search(cleaned):
        return None
    match = PURE_NUMBER_REGEX.match(cleaned)
    if not match:
        return None
    try:
        return float(match.group(1).replace(",", ""))
    except ValueError:
        return None


def _extract_amount_from_line(line: str, min_value: float = 0.0) -> Optional[float]:
    """Strip statutory section numbers from a line and return the rightmost monetary figure, or None."""
    cleaned = STATUTORY_REF_REGEX.sub(" ", line)
    cleaned = DATE_REGEX.sub(" ", cleaned)
    # Remove leading row numbering like "1." or "3." or "21."
    cleaned = re.sub(r"^\s*\d+[\.\)]\s*", "", cleaned)
    # Remove pipe-separated leading row numbers like "1. | ..."
    cleaned = re.sub(r"\|\s*\d+[\.\)]\s*", "| ", cleaned)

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
        return None
    # In Indian Form 16 Part B and AIS tables, the final column on the right is the deductible/total amount
    return candidates[-1]


def _find_line_amount(
    lines: List[str],
    label_patterns: List[str],
    min_value: float = 100.0,
    allow_next_line: bool = True,
    stop_on_zero_match: bool = False,
) -> float:
    """Find the first line matching any label pattern and extract its rightmost rupee amount."""
    for pattern in label_patterns:
        regex = re.compile(pattern, flags=re.IGNORECASE)
        for idx, line in enumerate(lines):
            if not regex.search(line):
                continue
            raw_val = _extract_amount_from_line(line, min_value=0.0)
            if raw_val is not None:
                if raw_val >= min_value:
                    return raw_val
                if stop_on_zero_match and raw_val == 0.0:
                    return 0.0
            if allow_next_line and idx + 1 < len(lines):
                next_val = _extract_amount_from_line(lines[idx + 1], min_value=0.0)
                if next_val is not None:
                    if next_val >= min_value:
                        return next_val
                    if stop_on_zero_match and next_val == 0.0:
                        return 0.0
    return 0.0


def _extract_ais_sections(lines: List[str]) -> Dict[str, float]:
    """Parse Income Tax Portal Annual Information Statement (AIS) multi-row tables.

    Handles:
      - Part B7 (TDS-Ann.II-SAL): GROSS SALARY U/S 17(1) + VALUE OF PERQUISITES U/S 17(2) + PROFITS IN LIEU U/S 17(3)
      - Part B1 (TDS-192): Monthly/quarterly salary AMOUNT PAID/CREDITED rows (fallback if Part B7 absent)
      - Part B1 (TDS-194A / Interest from deposit / savings bank / Dividend): AMOUNT PAID/CREDITED rows
      - Part B3 (Payment of taxes): TOTAL (A+B+C+D)
    """
    ais: Dict[str, float] = {
        "gross_salary_b7": 0.0,
        "gross_salary_b1": 0.0,
        "other_sources": 0.0,
        "tds_or_tax_paid": 0.0,
    }

    current_section: Optional[str] = None
    active_amount_col: Optional[int] = None
    b7_salary_cols: List[int] = []
    b3_total_col: Optional[int] = None

    for line in lines:
        low = line.lower()

        # Detect AIS section transitions
        if "tds-ann.ii-sal" in low or "salary (tds annexure ii)" in low:
            current_section = "salary_b7"
            active_amount_col = None
            b7_salary_cols = []
            continue
        if "tds-192" in low or "salary received (section 192)" in low:
            current_section = "salary_b1"
            active_amount_col = None
            continue
        if (
            "tds-194a" in low
            or "interest from deposit" in low
            or "interest from savings" in low
            or "interest other than" in low
            or "sft-16" in low
            or "dividend" in low
            and ("sft-15" in low or "tds-194" in low or low.strip() == "dividend")
        ):
            current_section = "other_sources"
            active_amount_col = None
            continue
        if "part b3" in low or "information relating to payment of taxes" in low:
            current_section = "tax_payment"
            active_amount_col = None
            b3_total_col = None
            continue
        if (
            "sft-005" in low
            or "purchase of time deposits" in low
            or "sft-18" in low
            or "purchase of mutual funds" in low
            or "part b4" in low
            or "part b2" in low
        ):
            current_section = None
            active_amount_col = None
            b7_salary_cols = []
            b3_total_col = None
            continue

        # Parse pipe-delimited table rows extracted by pdfplumber
        if "|" in line:
            cells = [c.strip() for c in line.split("|")]
            cells_low = [c.lower() for c in cells]

            # Part B7 Salary header row: GROSS SALARY U/S 17(1) | VALUE OF PERQUISITES U/S 17(2) | ...
            if any("gross salary" in c and "17(1)" in c for c in cells_low):
                current_section = "salary_b7"
                b7_salary_cols = [
                    i
                    for i, c in enumerate(cells_low)
                    if ("gross salary" in c or "perquisite" in c or "profits in lieu" in c)
                ]
                continue

            # Part B1 detail header row: SR. NO. | QUARTER | DATE OF PAYMENT/CREDIT | AMOUNT PAID/CREDITED
            if any("amount paid/credited" in c or "amount paid / credited" in c for c in cells_low):
                for i, c in enumerate(cells_low):
                    if "amount paid" in c or "gross amount" in c:
                        active_amount_col = i
                        break
                continue

            # Part B3 tax payment header row: ... | TOTAL (A+B+C+D)
            if any("total (a+b+c+d)" in c or "total(a+b+c+d)" in c for c in cells_low):
                current_section = "tax_payment"
                for i, c in enumerate(cells_low):
                    if "total" in c and "a+b" in c:
                        b3_total_col = i
                        break
                continue

            # Consume data rows for the active AIS table
            if current_section == "salary_b7" and b7_salary_cols:
                row_total = 0.0
                for col_idx in b7_salary_cols:
                    if col_idx < len(cells):
                        val = _parse_pure_number(cells[col_idx])
                        if val is not None and val > 0:
                            row_total += val
                if row_total > 0:
                    ais["gross_salary_b7"] += row_total
                    continue

            if current_section in ("salary_b1", "other_sources") and active_amount_col is not None:
                if active_amount_col < len(cells):
                    val = _parse_pure_number(cells[active_amount_col])
                    if val is not None and val > 0:
                        if current_section == "salary_b1":
                            ais["gross_salary_b1"] += val
                        else:
                            ais["other_sources"] += val
                        continue

            if current_section == "tax_payment" and b3_total_col is not None:
                if b3_total_col < len(cells):
                    val = _parse_pure_number(cells[b3_total_col])
                    if val is not None and val > 0:
                        ais["tds_or_tax_paid"] += val
                        continue

        # Also handle plain-text (non-pipe) quarterly rows under Part B1 (e.g., "1 Q4(Jan-Mar) 31/03/2026 50,166")
        elif current_section in ("salary_b1", "other_sources") and re.search(r"\bQ[1-4]\s*\(", line):
            val = _extract_amount_from_line(line, min_value=1.0)
            if val is not None and val > 0:
                if current_section == "salary_b1":
                    ais["gross_salary_b1"] += val
                else:
                    ais["other_sources"] += val

    return ais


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

        # Extract structured AIS multi-row tables if present
        ais = _extract_ais_sections(lines)

        # 1. Gross Salary: prefer explicit single-line Gross Salary, Form 16 Part B Item 1(d) Total,
        # Gross emoluments, or Item 3 Total salary before falling back to AIS Part B7 / B1 or Section 17(1).
        gross_salary = _find_line_amount(
            lines,
            [
                r"Gross\s+Salary\s*[\|:]",
                r"Gross\s+Salary\s+(?:Rs\.?|INR|₹)?\s*[\d,]{4,}",
                r"\(d\)\s*\|?\s*Total\b",
                r"Gross\s+emoluments",
                r"Total\s+amount\s+of\s+salary\s+received\s+from\s+current\s+employer",
                r"Total\s+Salary\s+Received",
                r"Salary\s+as\s+per\s+provisions\s+contained\s+in\s+section\s+17\(1\)",
                r"Salary\s+as\s+per\s+provisions",
                r"\bTotal\s*\(a\s*\+\s*b\s*\+\s*c\)",
                r"^Salary\b.*\|",
            ],
            min_value=1000.0,
            allow_next_line=False,
        )
        if gross_salary == 0.0:
            gross_salary = ais["gross_salary_b7"] or ais["gross_salary_b1"]
        if gross_salary == 0.0:
            gross_salary = _find_line_amount(
                lines,
                [
                    r"Total\s+amount\s+of\s+salary\s+received",
                    r"Salary\s+as\s+per\s+provisions\s+contained\s+in\s+section\s+17\(1\)",
                ],
                min_value=1000.0,
                allow_next_line=True,
            )

        # 2. HRA Exemption u/s 10(13A): check explicit 10(13A) row first and stop if explicitly 0.00
        # so an employer's salary breakup annexure ("House Rent Allowance 149375.00") isn't misread as exempt HRA.
        hra_exemption = _find_line_amount(
            lines,
            [
                r"House\s+rent\s+allowance\s+under\s+section\s+10\(13A\)",
                r"10\(13A\)",
            ],
            min_value=100.0,
            allow_next_line=False,
            stop_on_zero_match=True,
        )
        if hra_exemption == 0.0 and not any(re.search(r"10\(13A\)", ln, re.IGNORECASE) for ln in lines):
            hra_exemption = _find_line_amount(
                lines,
                [r"House\s+Rent\s+Allowance.*exempt"],
                min_value=100.0,
                allow_next_line=False,
            )

        section_80c = _find_line_amount(
            lines,
            [
                r"Total\s+deduction\s+under\s+section\s+80C",
                r"Section\s+80C\b",
                r"80C\s+Deduction",
                r"under\s+section\s+80C\b",
                r"life\s+insurance\s+premia.*80C",
            ],
            min_value=100.0,
            stop_on_zero_match=True,
        )
        section_80d = _find_line_amount(
            lines,
            [
                r"Section\s+80D\b",
                r"80D\s+Health\s+Insurance",
                r"health\s+insurance\s+premia.*80D",
            ],
            min_value=100.0,
            stop_on_zero_match=True,
        )
        section_80ccd_1b = _find_line_amount(
            lines,
            [
                r"80CCD\s*\(1B\)",
            ],
            min_value=100.0,
            stop_on_zero_match=True,
        )
        other_sources = _find_line_amount(
            lines,
            [
                r"Interest\s+from\s+(?:Savings|Deposits|Other\s+Sources|saving\s+bank)",
                r"Dividend\s+Income",
                r"Income\s+from\s+Other\s+Sources",
                r"Income\s+under\s+the\s+head\s+Other\s+Sources",
                r"Total\s+income\s+from\s+other\s+sources",
            ],
            min_value=10.0,
        )
        if other_sources == 0.0 and ais["other_sources"] > 0:
            other_sources = ais["other_sources"]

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
                r"Tax\s+deducted\s+from\s+salary\s+of\s+the\s+employee",
                r"Total\s+tax\s+paid",
                r"TDS\s+Deposited",
                r"Net\s+tax\s+payable",
                r"Tax\s+Deducted\s+at\s+Source",
            ],
            min_value=10.0,
        )
        if tds_paid == 0.0 and ais["tds_or_tax_paid"] > 0:
            tds_paid = ais["tds_or_tax_paid"]

        if gross_salary == 0.0 and other_sources == 0.0 and stcg == 0.0 and ltcg == 0.0:
            warnings.append(
                "Could not extract income figures automatically (PDF may be password-protected, scanned/flattened, or use a custom template). You can enter or adjust figures in the Tax Calculator."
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
                        f"{filename}: No selectable text found (Income Tax portal AIS PDFs or printed-to-PDF copies often render text as vector outlines). Upload Form 16 Part B for automatic extraction, or enter your AIS figures in the Tax Calculator."
                    )
                else:
                    combined_text_parts.append(text)
            except Exception as exc:
                warnings.append(f"{filename}: Could not read PDF ({exc}).")

        profile, parse_warnings = self.parse_text_to_profile("\n".join(combined_text_parts))
        return profile, warnings + parse_warnings
