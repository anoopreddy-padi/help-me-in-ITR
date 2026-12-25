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
    assert result.new_regime.normal_taxable_income == 1_125_000.0
    assert result.new_regime.total_tax_liability == 0.0
    assert result.recommended_regime == "new"
    assert result.tax_savings > 0.0


def test_new_regime_marginal_relief_above_12l() -> None:
    """Normal taxable income of ₹12.20L receives marginal relief so pre-cess tax equals ₹20,000."""
    engine = TaxEngine()
    profile = TaxpayerProfile(
        is_salaried=True,
        gross_salary=1_295_000.0,  # 12.95L - 75K std ded = 12.20L normal taxable
        residential_status="resident",
    )

    new_res = engine.compute_new_regime(profile)

    assert new_res.normal_taxable_income == 1_220_000.0
    assert new_res.slab_tax == 63_000.0  # 0 + 20k + 40k + 3k
    assert new_res.marginal_relief == 43_000.0  # 63k - 20k excess over 12L
    assert new_res.tax_after_rebate == 20_000.0
    assert new_res.health_education_cess == 800.0
    assert new_res.total_tax_liability == 20_800.0


def test_capital_gains_special_rates_and_itr2_trigger() -> None:
    """STCG (20% u/s 111A) and LTCG (12.5% above 1.25L u/s 112A) trigger ITR-2 and bypass 87A."""
    engine = TaxEngine()
    profile = TaxpayerProfile(
        is_salaried=True,
        gross_salary=1_000_000.0,  # Normal taxable = 9.25L -> slab tax rebated u/s 87A
        capital_gains_stcg=100_000.0,  # 20% = 20,000
        capital_gains_ltcg=225_000.0,  # (2.25L - 1.25L) * 12.5% = 12,500
    )

    result = engine.compare_regimes(profile)

    assert result.recommended_itr_form == "ITR-2"
    assert any("Capital gains" in reason for reason in result.itr_form_reasons)
    assert result.new_regime.special_rate_tax == 32_500.0
    # 87A rebates normal slab tax to 0, leaving only 32,500 special-rate tax + 4% cess
    assert result.new_regime.tax_after_rebate == 32_500.0
    assert result.new_regime.total_tax_liability == 33_800.0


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


def test_old_regime_enforces_statutory_caps() -> None:
    """Excess claims above statutory limits (80C 1.5L, 80CCD(1B) 50K, 24(b) 2L) are capped."""
    engine = TaxEngine()
    profile = TaxpayerProfile(
        is_salaried=True,
        gross_salary=1_500_000.0,
        section_80c=300_000.0,  # capped at 150,000
        section_80ccd_1b=100_000.0,  # capped at 50,000
        home_loan_interest_24b=350_000.0,  # capped at 200,000
    )

    old_res = engine.compute_old_regime(profile)
    # 50k std + 150k 80C + 50k 80CCD(1B) + 200k 24(b) = 450,000
    assert old_res.total_deductions_and_exemptions == 450_000.0
    assert old_res.normal_taxable_income == 1_050_000.0


def test_senior_citizen_old_regime_exemption() -> None:
    """Senior citizens (age >= 60) get ₹3,00,000 basic exemption under Old Regime."""
    engine = TaxEngine()
    profile = TaxpayerProfile(
        age=65,
        is_salaried=False,
        other_sources_income=600_000.0,
    )

    old_res = engine.compute_old_regime(profile)
    # 0-3L: 0, 3L-5L: 10,000, 5L-6L: 20,000 -> 30,000 slab tax
    assert old_res.slab_tax == 30_000.0


def test_surcharge_above_50l_and_itr2_trigger() -> None:
    """Total income above ₹50L attracts 10% surcharge and requires ITR-2."""
    engine = TaxEngine()
    profile = TaxpayerProfile(
        is_salaried=True,
        gross_salary=6_075_000.0,  # Normal taxable = 60L under New Regime
    )

    result = engine.compare_regimes(profile)

    assert result.recommended_itr_form == "ITR-2"
    assert result.new_regime.surcharge > 0.0
    assert result.new_regime.surcharge == round(result.new_regime.tax_after_rebate * 0.10, 2)


def test_business_income_triggers_itr3_and_foreign_assets_triggers_itr2() -> None:
    """Business income routes to ITR-3; foreign RSUs without business income route to ITR-2."""
    engine = TaxEngine()

    biz_profile = TaxpayerProfile(
        is_salaried=False,
        other_sources_income=1_000_000.0,
        has_business_or_profession_income=True,
    )
    assert engine.compare_regimes(biz_profile).recommended_itr_form == "ITR-3"

    rsu_profile = TaxpayerProfile(
        is_salaried=True,
        gross_salary=1_500_000.0,
        has_foreign_assets=True,
    )
    rsu_result = engine.compare_regimes(rsu_profile)
    assert rsu_result.recommended_itr_form == "ITR-2"
    assert any("Schedule FA" in reason for reason in rsu_result.itr_form_reasons)
