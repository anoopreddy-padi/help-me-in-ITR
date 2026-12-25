from typing import List, Literal, Tuple

from app.schemas.itr_schemas import (
    RegimeTaxBreakdown,
    TaxComparisonResult,
    TaxpayerProfile,
)

# FY 2025-26 (AY 2026-27) New Tax Regime Slabs (Section 115BAC)
NEW_REGIME_SLABS: List[Tuple[float, float]] = [
    (400_000.0, 0.00),
    (800_000.0, 0.05),
    (1_200_000.0, 0.10),
    (1_600_000.0, 0.15),
    (2_000_000.0, 0.20),
    (2_400_000.0, 0.25),
    (float("inf"), 0.30),
]

# FY 2025-26 (AY 2026-27) Old Tax Regime Slabs (Age < 60)
OLD_REGIME_SLABS_GENERAL: List[Tuple[float, float]] = [
    (250_000.0, 0.00),
    (500_000.0, 0.05),
    (1_000_000.0, 0.20),
    (float("inf"), 0.30),
]

# Old Tax Regime Slabs (Senior Citizen 60 <= Age < 80)
OLD_REGIME_SLABS_SENIOR: List[Tuple[float, float]] = [
    (300_000.0, 0.00),
    (500_000.0, 0.05),
    (1_000_000.0, 0.20),
    (float("inf"), 0.30),
]

# Old Tax Regime Slabs (Super Senior Citizen Age >= 80)
OLD_REGIME_SLABS_SUPER_SENIOR: List[Tuple[float, float]] = [
    (500_000.0, 0.00),
    (1_000_000.0, 0.20),
    (float("inf"), 0.30),
]

# Special Capital Gains Rates (FY 2025-26)
STCG_111A_RATE = 0.20
LTCG_112A_EXEMPTION = 125_000.0
LTCG_112A_RATE = 0.125

HEALTH_EDUCATION_CESS_RATE = 0.04


def _compute_progressive_slab_tax(
    taxable_income: float, slabs: List[Tuple[float, float]]
) -> float:
    """Compute progressive slab tax deterministically."""
    if taxable_income <= 0:
        return 0.0

    tax = 0.0
    lower_bound = 0.0
    for upper_bound, rate in slabs:
        if taxable_income <= lower_bound:
            break
        taxable_in_slab = min(taxable_income, upper_bound) - lower_bound
        tax += taxable_in_slab * rate
        lower_bound = upper_bound
    return round(tax, 2)


def _compute_special_rate_tax(stcg: float, ltcg: float) -> float:
    """Compute equity STCG u/s 111A (20%) and LTCG u/s 112A (12.5% above ₹1.25L exemption)."""
    stcg_tax = max(0.0, stcg) * STCG_111A_RATE
    taxable_ltcg = max(0.0, ltcg - LTCG_112A_EXEMPTION)
    ltcg_tax = taxable_ltcg * LTCG_112A_RATE
    return round(stcg_tax + ltcg_tax, 2)


def _compute_surcharge(
    total_taxable_income: float,
    normal_tax_after_rebate: float,
    special_rate_tax: float,
    regime: Literal["new", "old"],
) -> float:
    """Compute statutory surcharge with 15% cap on equity capital gains and 25% cap on New Regime."""
    if total_taxable_income <= 5_000_000.0:
        return 0.0

    if total_taxable_income <= 10_000_000.0:
        normal_rate = 0.10
    elif total_taxable_income <= 20_000_000.0:
        normal_rate = 0.15
    elif total_taxable_income <= 50_000_000.0:
        normal_rate = 0.25
    else:
        normal_rate = 0.25 if regime == "new" else 0.37

    # Surcharge on Section 111A / 112A equity capital gains is capped at 15%
    special_rate = min(normal_rate, 0.15)
    surcharge = (normal_tax_after_rebate * normal_rate) + (special_rate_tax * special_rate)
    return round(surcharge, 2)


class TaxEngine:
    """Deterministic Indian Income Tax computation engine for FY 2025-26 (AY 2026-27)."""

    @staticmethod
    def determine_itr_form(
        profile: TaxpayerProfile, gross_total_income: float
    ) -> Tuple[Literal["ITR-1", "ITR-2", "ITR-3"], List[str]]:
        """Determine the applicable ITR form (ITR-1, ITR-2, or ITR-3) with explicit reasons."""
        reasons: List[str] = []

        if profile.has_business_or_profession_income:
            reasons.append(
                "Business, freelance, or profession income requires ITR-3 (or ITR-4 if opting for presumptive taxation)."
            )
            return "ITR-3", reasons

        itr2_triggers: List[str] = []
        if profile.capital_gains_stcg > 0 or profile.capital_gains_ltcg > 0:
            itr2_triggers.append("Capital gains (STCG/LTCG) reported")
        if profile.has_foreign_assets:
            itr2_triggers.append("Foreign assets/RSUs or foreign income require Schedule FA in ITR-2")
        if profile.num_house_properties > 1:
            itr2_triggers.append("More than one house property owned")
        if profile.residential_status != "resident":
            itr2_triggers.append("Non-resident (NRI/RNOR) individuals are ineligible for ITR-1")
        if gross_total_income > 5_000_000.0:
            itr2_triggers.append("Total income exceeds ₹50,00,000 threshold for ITR-1 (Sahaj)")

        if itr2_triggers:
            return "ITR-2", itr2_triggers

        reasons.append(
            "Resident individual with total income ≤ ₹50,00,000 from salary/other sources, "
            "at most one house property, and no capital gains, business income, or foreign assets."
        )
        return "ITR-1", reasons

    @staticmethod
    def compute_new_regime(profile: TaxpayerProfile) -> RegimeTaxBreakdown:
        """Compute FY 2025-26 New Tax Regime (Section 115BAC) tax liability."""
        normal_gross_income = round(
            profile.gross_salary
            + profile.other_sources_income
            + max(profile.house_property_income, 0.0),
            2,
        )
        special_rate_income = round(profile.capital_gains_stcg + profile.capital_gains_ltcg, 2)
        gross_total_income = round(normal_gross_income + special_rate_income, 2)

        # FY 2025-26 New Regime allows ₹75,000 standard deduction for salaried + Sec 80CCD(2)
        standard_deduction = (
            min(75_000.0, profile.gross_salary) if profile.is_salaried and profile.gross_salary > 0 else 0.0
        )
        allowed_deductions = round(standard_deduction + profile.section_80ccd_2, 2)
        normal_taxable_income = max(0.0, round(normal_gross_income - allowed_deductions, 2))
        total_taxable_income = round(normal_taxable_income + special_rate_income, 2)

        slab_tax = _compute_progressive_slab_tax(normal_taxable_income, NEW_REGIME_SLABS)
        special_rate_tax = _compute_special_rate_tax(
            profile.capital_gains_stcg, profile.capital_gains_ltcg
        )

        # Section 87A Rebate under FY 2025-26 New Regime applies ONLY to normal slab income
        rebate_87a = 0.0
        marginal_relief = 0.0
        if profile.residential_status == "resident":
            if normal_taxable_income <= 1_200_000.0:
                rebate_87a = min(slab_tax, 60_000.0)
            else:
                # Marginal relief when normal taxable income slightly exceeds ₹12,00,000
                excess_income = normal_taxable_income - 1_200_000.0
                if slab_tax > excess_income:
                    marginal_relief = round(slab_tax - excess_income, 2)

        normal_tax_after_rebate = max(0.0, round(slab_tax - rebate_87a - marginal_relief, 2))
        tax_after_rebate = round(normal_tax_after_rebate + special_rate_tax, 2)
        surcharge = _compute_surcharge(
            total_taxable_income, normal_tax_after_rebate, special_rate_tax, regime="new"
        )
        cess = round((tax_after_rebate + surcharge) * HEALTH_EDUCATION_CESS_RATE, 2)
        total_tax_liability = round(tax_after_rebate + surcharge + cess, 2)
        net_payable = round(total_tax_liability - profile.tds_paid, 2)

        return RegimeTaxBreakdown(
            regime="new",
            gross_total_income=gross_total_income,
            standard_deduction=standard_deduction,
            total_deductions_and_exemptions=allowed_deductions,
            normal_taxable_income=normal_taxable_income,
            special_rate_income=special_rate_income,
            taxable_income=total_taxable_income,
            slab_tax=slab_tax,
            special_rate_tax=special_rate_tax,
            rebate_87a=round(rebate_87a, 2),
            marginal_relief=marginal_relief,
            tax_after_rebate=tax_after_rebate,
            surcharge=surcharge,
            health_education_cess=cess,
            total_tax_liability=total_tax_liability,
            net_tax_payable_or_refund=net_payable,
        )

    @staticmethod
    def compute_old_regime(profile: TaxpayerProfile) -> RegimeTaxBreakdown:
        """Compute FY 2025-26 Old Tax Regime tax liability with statutory deduction caps."""
        normal_gross_income = round(
            profile.gross_salary
            + profile.other_sources_income
            + profile.house_property_income,
            2,
        )
        special_rate_income = round(profile.capital_gains_stcg + profile.capital_gains_ltcg, 2)
        gross_total_income = round(normal_gross_income + special_rate_income, 2)

        standard_deduction = (
            min(50_000.0, profile.gross_salary) if profile.is_salaried and profile.gross_salary > 0 else 0.0
        )

        # Enforce statutory caps under the Old Regime
        capped_80c = min(profile.section_80c, 150_000.0)
        capped_80d = min(profile.section_80d, 100_000.0)
        capped_80ccd_1b = min(profile.section_80ccd_1b, 50_000.0)
        capped_24b = min(profile.home_loan_interest_24b, 200_000.0)
        capped_prof_tax = min(profile.professional_tax, 2_500.0)

        total_deductions = round(
            standard_deduction
            + profile.hra_exemption
            + profile.lta_exemption
            + capped_prof_tax
            + capped_80c
            + capped_80d
            + capped_80ccd_1b
            + profile.section_80ccd_2
            + capped_24b
            + profile.other_deductions,
            2,
        )

        normal_taxable_income = max(0.0, round(normal_gross_income - total_deductions, 2))
        total_taxable_income = round(normal_taxable_income + special_rate_income, 2)

        if profile.age >= 80:
            slabs = OLD_REGIME_SLABS_SUPER_SENIOR
        elif profile.age >= 60:
            slabs = OLD_REGIME_SLABS_SENIOR
        else:
            slabs = OLD_REGIME_SLABS_GENERAL

        slab_tax = _compute_progressive_slab_tax(normal_taxable_income, slabs)
        special_rate_tax = _compute_special_rate_tax(
            profile.capital_gains_stcg, profile.capital_gains_ltcg
        )

        # Section 87A Rebate under Old Regime: resident total income <= ₹5,00,000 -> up to ₹12,500 on slab tax
        rebate_87a = 0.0
        if profile.residential_status == "resident" and total_taxable_income <= 500_000.0:
            rebate_87a = min(slab_tax, 12_500.0)

        normal_tax_after_rebate = max(0.0, round(slab_tax - rebate_87a, 2))
        tax_after_rebate = round(normal_tax_after_rebate + special_rate_tax, 2)
        surcharge = _compute_surcharge(
            total_taxable_income, normal_tax_after_rebate, special_rate_tax, regime="old"
        )
        cess = round((tax_after_rebate + surcharge) * HEALTH_EDUCATION_CESS_RATE, 2)
        total_tax_liability = round(tax_after_rebate + surcharge + cess, 2)
        net_payable = round(total_tax_liability - profile.tds_paid, 2)

        return RegimeTaxBreakdown(
            regime="old",
            gross_total_income=gross_total_income,
            standard_deduction=standard_deduction,
            total_deductions_and_exemptions=total_deductions,
            normal_taxable_income=normal_taxable_income,
            special_rate_income=special_rate_income,
            taxable_income=total_taxable_income,
            slab_tax=slab_tax,
            special_rate_tax=special_rate_tax,
            rebate_87a=round(rebate_87a, 2),
            marginal_relief=0.0,
            tax_after_rebate=tax_after_rebate,
            surcharge=surcharge,
            health_education_cess=cess,
            total_tax_liability=total_tax_liability,
            net_tax_payable_or_refund=net_payable,
        )

    def compare_regimes(self, profile: TaxpayerProfile) -> TaxComparisonResult:
        """Compare Old vs. New Tax Regimes and determine the optimal regime & ITR form."""
        new_breakdown = self.compute_new_regime(profile)
        old_breakdown = self.compute_old_regime(profile)

        itr_form, reasons = self.determine_itr_form(
            profile, max(new_breakdown.gross_total_income, old_breakdown.gross_total_income)
        )

        if new_breakdown.total_tax_liability <= old_breakdown.total_tax_liability:
            recommended_regime: Literal["new", "old"] = "new"
            tax_savings = round(
                old_breakdown.total_tax_liability - new_breakdown.total_tax_liability, 2
            )
        else:
            recommended_regime = "old"
            tax_savings = round(
                new_breakdown.total_tax_liability - old_breakdown.total_tax_liability, 2
            )

        return TaxComparisonResult(
            recommended_itr_form=itr_form,
            itr_form_reasons=reasons,
            new_regime=new_breakdown,
            old_regime=old_breakdown,
            recommended_regime=recommended_regime,
            tax_savings=tax_savings,
        )
