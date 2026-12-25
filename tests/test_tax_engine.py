from app.schemas.itr_schemas import TaxpayerProfile
from app.services.tax_engine import TaxEngine


def test_12l_salaried_zero_tax_new_regime() -> None:
    """12L salaried resident taxpayer pays zero tax under FY 2025-26 New Regime via Sec 87A."""
    engine = TaxEngine()
    profile = TaxpayerProfile(
        is_salaried=True,
        gross_salary=1_200_000.0,
        residential_status="resident",
    )

    result = engine.compare_regimes(profile)

    assert result.recommended_itr_form == "ITR-1"
    assert result.new_regime.standard_deduction == 75_000.0
    assert result.new_regime.taxable_income == 1_125_000.0
    assert result.new_regime.total_tax_liability == 0.0
    assert result.recommended_regime == "new"
    assert result.tax_savings > 0.0


def test_capital_gains_triggers_itr2() -> None:
    """Any STCG or LTCG capital gains routes a salaried taxpayer to ITR-2."""
    engine = TaxEngine()
    profile = TaxpayerProfile(
        is_salaried=True,
        gross_salary=1_500_000.0,
        capital_gains_stcg=85_000.0,
    )

    result = engine.compare_regimes(profile)

    assert result.recommended_itr_form == "ITR-2"
    assert any("Capital gains" in reason for reason in result.itr_form_reasons)


def test_high_deductions_favor_old_regime() -> None:
    """High HRA + 80C + 80D + 80CCD(1B) + 24(b) deductions make Old Regime cheaper than New."""
    engine = TaxEngine()
    profile = TaxpayerProfile(
        is_salaried=True,
        gross_salary=1_800_000.0,
        hra_exemption=300_000.0,
        section_80c=150_000.0,
        section_80d=50_000.0,
        section_80ccd_1b=50_000.0,
        home_loan_interest_24b=200_000.0,
    )

    result = engine.compare_regimes(profile)

    assert result.old_regime.total_tax_liability < result.new_regime.total_tax_liability
    assert result.recommended_regime == "old"
    assert result.tax_savings > 0.0
