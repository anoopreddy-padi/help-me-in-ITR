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
    """Parse Income Tax Portal Annual Information Statement (AIS) pipe-delimited tables.

    Uses only pipe-delimited table rows extracted by pdfplumber so values are never
    double-counted between plain text and table extraction.

    Handles:
      - Part B7 (TDS-Ann.II-SAL): Gross Salary (prefers standalone GROSS SALARY column)
      - Part B1 (TDS-192): Salary summary AMOUNT (fallback if Part B7 absent) + sum of TDS DEDUCTED
      - Part B1 / B2 Other Sources:
          * Term Deposit Interest: max(TDS-194A, SFT-016(TD)) to avoid AIS B1/B2 duplication
          * Savings Interest: sum of SFT-016(SB)
          * Dividends: sum of SFT-015
          * Non-salary TDS: sum of TDS DEDUCTED from TDS-194A / TDS-194 detail rows
      - Part B2 Capital Gains (SFT-18-EMF / SFT-17):
          * Computes net STCG and LTCG from (SALES CONSIDERATION - COST OF ACQUISITION) per Active row
    """
    ais: Dict[str, float] = {
        "is_ais": 0.0,
        "gross_salary_b7": 0.0,
        "gross_salary_b1": 0.0,
        "fd_interest_tds": 0.0,
        "fd_interest_sft": 0.0,
        "sb_interest": 0.0,
        "dividend": 0.0,
        "stcg_net": 0.0,
        "ltcg_net": 0.0,
        "has_cg_txn": 0.0,
        "tds_deducted": 0.0,
        "tds_non_salary": 0.0,
        "other_sources": 0.0,
    }

    full_low = "\n".join(lines).lower()
    if (
        "annual information statement" not in full_low
        and "information code" not in full_low
        and "tds-ann.ii-sal" not in full_low
    ):
        return ais

    ais["is_ais"] = 1.0

    # Active table mode for detail rows
    table_mode: Optional[str] = None
    col_map: Dict[str, int] = {}
    summary_code_col: Optional[int] = None
    summary_amount_col: Optional[int] = None
    last_tds_code: str = ""

    for line in lines:
        if "|" not in line:
            continue

        cells = [c.strip() for c in line.split("|")]
        cells_low = [c.lower() for c in cells]

        # 1. AIS Summary Header Row: SR. NO. | INFORMATION CODE | INFORMATION DESCRIPTION | ... | AMOUNT
        if any("information code" in c for c in cells_low) and any(c == "amount" for c in cells_low):
            table_mode = "summary"
            summary_code_col = next((i for i, c in enumerate(cells_low) if "information code" in c), None)
            summary_amount_col = next((i for i, c in enumerate(cells_low) if c == "amount"), None)
            continue

        # 2. AIS Part B7 Salary Detail Header: ... | GROSS SALARY U/S 17(1) | ... | GROSS SALARY | STATUS
        if any("gross salary" in c and "17(1)" in c for c in cells_low):
            table_mode = "salary_b7"
            col_map = {}
            for i, c in enumerate(cells_low):
                if c == "gross salary":
                    col_map["gross_total"] = i
                elif "gross salary" in c and "17(1)" in c:
                    col_map["s17_1"] = i
                elif "perquisite" in c:
                    col_map["s17_2"] = i
                elif "profits in lieu" in c:
                    col_map["s17_3"] = i
                elif c == "status":
                    col_map["status"] = i
            continue

        # 3. AIS TDS Detail Header: SR. NO. | QUARTER | DATE | AMOUNT PAID/CREDITED | TDS DEDUCTED | ...
        if any("amount paid/credited" in c or "amount paid / credited" in c for c in cells_low):
            table_mode = "tds_detail"
            col_map = {}
            for i, c in enumerate(cells_low):
                if "amount paid" in c:
                    col_map["amount"] = i
                elif "tds deducted" in c:
                    col_map["tds"] = i
                elif c == "status":
                    col_map["status"] = i
            continue

        # 4. AIS Capital Gains Detail Header (SFT-18-EMF / SFT-17):
        #    ... | ASSET TYPE | ... | SALES CONSIDERATION | ... | COST OF ACQUISITION | ...
        if any("sales consideration" in c for c in cells_low) and any("cost of acquisition" in c for c in cells_low):
            table_mode = "cg_detail"
            col_map = {}
            for i, c in enumerate(cells_low):
                if "asset type" in c:
                    col_map["asset_type"] = i
                elif "sales consideration" in c:
                    col_map["sale"] = i
                elif "indexed" in c and "cost" in c:
                    col_map["indexed_cost"] = i
                elif "cost of acquisition" in c:
                    col_map["cost"] = i
                elif c == "status":
                    col_map["status"] = i
            continue

        # 5. Any other header row resets table_mode so we don't misread unrelated tables (like SFT-005 FD purchases or SFT-18(Pur))
        if cells_low and (cells_low[0] in ("sr. no.", "sl. no.") or "total purchase amount" in cells_low):
            table_mode = None
            col_map = {}
            continue

        # Check row status (skip Inactive/Duplicate rows if marked)
        status_idx = col_map.get("status")
        if status_idx is not None and status_idx < len(cells_low):
            if cells_low[status_idx] not in ("active", ""):
                continue

        # Consume AIS Summary Rows
        if table_mode == "summary" and summary_code_col is not None and summary_amount_col is not None:
            if summary_code_col < len(cells) and summary_amount_col < len(cells):
                code = cells[summary_code_col].strip().upper()
                amt = _parse_pure_number(cells[summary_amount_col]) or 0.0
                if code == "TDS-ANN.II-SAL":
                    ais["gross_salary_b7"] += amt
                    last_tds_code = code
                elif code == "TDS-192":
                    ais["gross_salary_b1"] += amt
                    last_tds_code = code
                elif code == "TDS-194A":
                    ais["fd_interest_tds"] += amt
                    last_tds_code = code
                elif code.startswith("TDS-"):
                    last_tds_code = code
                elif code == "SFT-016(TD)":
                    ais["fd_interest_sft"] += amt
                elif code == "SFT-016(SB)":
                    ais["sb_interest"] += amt
                elif code == "SFT-015":
                    ais["dividend"] += amt
            continue

        # Consume Part B7 Salary Detail Rows (only if summary didn't already capture it)
        if table_mode == "salary_b7" and ais["gross_salary_b7"] == 0.0:
            if "gross_total" in col_map and col_map["gross_total"] < len(cells):
                val = _parse_pure_number(cells[col_map["gross_total"]])
                if val is not None and val > 0:
                    ais["gross_salary_b7"] += val
            else:
                row_sum = 0.0
                for key in ("s17_1", "s17_2", "s17_3"):
                    idx = col_map.get(key)
                    if idx is not None and idx < len(cells):
                        val = _parse_pure_number(cells[idx])
                        if val is not None and val > 0:
                            row_sum += val
                if row_sum > 0:
                    ais["gross_salary_b7"] += row_sum
            continue

        # Consume TDS Detail Rows (sum TDS DEDUCTED across all quarters/months)
        if table_mode == "tds_detail":
            tds_idx = col_map.get("tds")
            if tds_idx is not None and tds_idx < len(cells):
                tds_val = _parse_pure_number(cells[tds_idx])
                if tds_val is not None and tds_val > 0:
                    ais["tds_deducted"] += tds_val
                    if last_tds_code != "TDS-192":
                        ais["tds_non_salary"] += tds_val
            continue

        # Consume Capital Gains Detail Rows (SFT-18-EMF / SFT-17)
        if table_mode == "cg_detail":
            sale_idx = col_map.get("sale")
            cost_idx = col_map.get("cost")
            idx_cost_idx = col_map.get("indexed_cost")
            asset_idx = col_map.get("asset_type")
            if sale_idx is not None and sale_idx < len(cells):
                sale_val = _parse_pure_number(cells[sale_idx])
                if sale_val is not None and sale_val > 0:
                    cost_val = 0.0
                    if idx_cost_idx is not None and idx_cost_idx < len(cells):
                        ic = _parse_pure_number(cells[idx_cost_idx])
                        if ic is not None and ic > 0:
                            cost_val = ic
                    if cost_val == 0.0 and cost_idx is not None and cost_idx < len(cells):
                        c_raw = _parse_pure_number(cells[cost_idx])
                        if c_raw is not None and c_raw > 0:
                            cost_val = c_raw

                    gain = sale_val - cost_val
                    asset_text = cells_low[asset_idx] if (asset_idx is not None and asset_idx < len(cells_low)) else ""
                    ais["has_cg_txn"] = 1.0
                    if "long" in asset_text:
                        ais["ltcg_net"] += gain
                    else:
                        ais["stcg_net"] += gain
            continue

    # Deduplicate Term Deposit interest reported in both Part B1 (TDS-194A) and Part B2 (SFT-016(TD))
    fd_interest = max(ais["fd_interest_tds"], ais["fd_interest_sft"])
    ais["other_sources"] = round(fd_interest + ais["sb_interest"] + ais["dividend"], 2)
    ais["stcg_net"] = round(ais["stcg_net"], 2)
    ais["ltcg_net"] = round(ais["ltcg_net"], 2)
    ais["tds_deducted"] = round(ais["tds_deducted"], 2)
    ais["tds_non_salary"] = round(ais["tds_non_salary"], 2)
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
        is_ais = ais["is_ais"] > 0

        # 1. Gross Salary: prefer Form 16 Part B Item 1(d) Total / Gross emoluments / explicit Gross Salary,
        #    and fall back to AIS Part B7 (TDS-Ann.II-SAL) or Part B1 (TDS-192).
        gross_salary = _find_line_amount(
            lines,
            [
                r"Gross\s+Salary\s*:\s*[\d,]",
                r"Gross\s+Salary\s*\|\s*(?:Rs\.?|INR|₹)?\s*[\d,]{4,}",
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

        # 3. Other Sources: when AIS is present, prefer AIS aggregated FD + Savings + Dividend total
        if is_ais and ais["other_sources"] > 0:
            other_sources = ais["other_sources"]
        else:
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

        # 4. Capital Gains: prefer AIS SFT-18-EMF / SFT-17 net gains (Sale - Cost) when present
        if is_ais and ais["has_cg_txn"] > 0:
            stcg = max(0.0, ais["stcg_net"])
            ltcg = max(0.0, ais["ltcg_net"])
            if ais["stcg_net"] < 0 or ais["ltcg_net"] < 0:
                warnings.append(
                    "Detected capital loss on mutual fund/equity redemptions in AIS. You must still file ITR-2 to report Schedule CG and carry forward capital losses."
                )
        else:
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

        # 5. TDS Paid: prefer Form 16 TDS (+ AIS non-salary TDS if both uploaded), else AIS total TDS
        form16_tds = _find_line_amount(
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
            allow_next_line=False,
        )
        if form16_tds > 0:
            tds_paid = round(form16_tds + (ais["tds_non_salary"] if is_ais else 0.0), 2)
        elif is_ais and ais["tds_deducted"] > 0:
            tds_paid = ais["tds_deducted"]
        else:
            tds_paid = 0.0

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
                        f"{filename}: No selectable text found (this happens when a locked AIS/Form 16 is printed to PDF to remove its password). Upload the original PDF with its password, or enter those figures in the Tax Calculator."
                    )
                else:
                    combined_text_parts.append(text)
            except Exception as exc:
                warnings.append(f"{filename}: Could not read PDF ({exc}).")

        profile, parse_warnings = self.parse_text_to_profile("\n".join(combined_text_parts))
        return profile, warnings + parse_warnings
