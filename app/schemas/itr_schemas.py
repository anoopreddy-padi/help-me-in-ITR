from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class TaxpayerProfile(BaseModel):
    """Structured taxpayer income and deduction profile for FY 2025-26 (AY 2026-27)."""

    age: int = Field(default=30, ge=18, le=120, description="Taxpayer age in years")
    residential_status: Literal["resident", "nri", "rnor"] = Field(
        default="resident",
        description="Residential status under Section 6 of the Income Tax Act",
    )
    is_salaried: bool = Field(default=True, description="Whether taxpayer has salary/pension income")

    # Income heads (INR)
    gross_salary: float = Field(default=0.0, ge=0.0, description="Gross salary before exemptions")
    other_sources_income: float = Field(
        default=0.0, ge=0.0, description="Savings/FD interest, dividends, etc."
    )
    house_property_income: float = Field(
        default=0.0, description="Net rental income (can be negative for self-occupied loan interest)"
    )
    capital_gains_stcg: float = Field(
        default=0.0, ge=0.0, description="Equity Short-Term Capital Gains u/s 111A (20%)"
    )
    capital_gains_ltcg: float = Field(
        default=0.0, ge=0.0, description="Equity Long-Term Capital Gains u/s 112A (12.5% above 1.25L)"
    )
    has_business_or_profession_income: bool = Field(
        default=False, description="Freelance, F&O, or business/profession income"
    )
    has_foreign_assets: bool = Field(
        default=False, description="Foreign stocks (e.g., RSUs), bank accounts, or foreign income"
    )
    num_house_properties: int = Field(
        default=1, ge=0, description="Number of house properties owned"
    )

    # Deductions & Exemptions (INR)
    hra_exemption: float = Field(default=0.0, ge=0.0, description="Section 10(13A) HRA exemption")
    lta_exemption: float = Field(default=0.0, ge=0.0, description="Section 10(5) LTA exemption")
    professional_tax: float = Field(
        default=0.0, ge=0.0, le=2500.0, description="Section 16(iii) professional tax paid"
    )
    section_80c: float = Field(
        default=0.0, ge=0.0, description="EPF, PPF, ELSS, LIC, tuition fees (capped at 1.5L)"
    )
    section_80d: float = Field(
        default=0.0, ge=0.0, description="Health insurance premiums for self and parents"
    )
    section_80ccd_1b: float = Field(
        default=0.0, ge=0.0, description="Additional NPS contribution (capped at 50K, Old Regime)"
    )
    section_80ccd_2: float = Field(
        default=0.0, ge=0.0, description="Employer NPS contribution (allowed in both regimes)"
    )
    home_loan_interest_24b: float = Field(
        default=0.0, ge=0.0, description="Self-occupied home loan interest u/s 24(b) (capped at 2L)"
    )
    other_deductions: float = Field(
        default=0.0, ge=0.0, description="Other Chapter VI-A deductions (80G, 80E, 80TTA, etc.)"
    )
    tds_paid: float = Field(default=0.0, ge=0.0, description="Total TDS/TCS/Advance tax already paid")


class RegimeTaxBreakdown(BaseModel):
    """Deterministic tax calculation breakdown for a single tax regime."""

    regime: Literal["new", "old"]
    gross_total_income: float
    standard_deduction: float
    total_deductions_and_exemptions: float
    normal_taxable_income: float
    special_rate_income: float
    taxable_income: float
    slab_tax: float
    special_rate_tax: float
    rebate_87a: float
    marginal_relief: float
    tax_after_rebate: float
    surcharge: float
    health_education_cess: float
    total_tax_liability: float
    net_tax_payable_or_refund: float = Field(
        description="Positive = tax due; Negative = refund due after TDS"
    )


class TaxComparisonResult(BaseModel):
    """Complete deterministic comparison across regimes + ITR form recommendation."""

    financial_year: str = "FY 2025-26"
    assessment_year: str = "AY 2026-27"
    recommended_itr_form: Literal["ITR-1", "ITR-2", "ITR-3"]
    itr_form_reasons: List[str]
    new_regime: RegimeTaxBreakdown
    old_regime: RegimeTaxBreakdown
    recommended_regime: Literal["new", "old"]
    tax_savings: float


class CitationChunk(BaseModel):
    """Retrieved statutory knowledge-base chunk with RRF score."""

    doc_id: str
    source_file: str
    section_title: str
    content: str
    rrf_score: float


class ITRAnalysisResponse(BaseModel):
    """Full response combining deterministic tax math, retrieved citations, and grounded guide."""

    tax_comparison: TaxComparisonResult
    citations: List[CitationChunk]
    filing_guide: str
    llm_provider_used: str
    extracted_profile: Optional[TaxpayerProfile] = None
    extraction_warnings: List[str] = Field(default_factory=list)


class AskTaxRulesRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Natural-language Indian tax question")
    top_k: int = Field(default=4, ge=1, le=10)


class AskTaxRulesResponse(BaseModel):
    question: str
    answer: str
    citations: List[CitationChunk]
    llm_provider_used: str


class DocumentExtractionResponse(BaseModel):
    extracted_profile: TaxpayerProfile
    files_processed: List[str]
    warnings: List[str] = Field(default_factory=list)


class IngestResponse(BaseModel):
    status: str
    chunks_indexed: int
    collection: str
    qdrant_url: str


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    llm_provider: str
    indexed_chunks: int
    qdrant_collection: str
    embedding_model: str
    financial_year: str
    assessment_year: str
    note: Optional[str] = None
