import numpy as np
import pytest

from synthqa_core.calibration.doserad_materials import DoseRADMaterial
from synthqa_core.calibration.stopping_power import (
    MASS_FRACTION_SUM_TOLERANCE,
    WATER_MASS_FRACTIONS,
    calculate_linear_stopping_power,
    calculate_mass_stopping_power,
    calculate_mixture_z_over_a,
    calculate_spr,
    proton_kinematics,
)


def _material(fractions):
    return DoseRADMaterial(
        material_id=1,
        name="TestMaterial",
        hu_min=0.0,
        hu_max=1.0,
        nominal_density_g_cm3=1.0,
        elemental_mass_fractions=fractions,
        mean_excitation_energy_eV=75.0,
        source_variable="TestMaterial",
    )


def test_mixture_z_over_a_accepts_rounding_sum_above_one():
    fractions = {"H": 0.11112, "O": 0.88889}  # 1.00001
    original = dict(fractions)

    value = calculate_mixture_z_over_a(fractions)

    normalized_expected = (
        (0.11112 / 1.00001) * 1.0 / 1.00794
        + (0.88889 / 1.00001) * 8.0 / 15.9994
    )
    assert value == pytest.approx(normalized_expected, rel=1e-12)
    assert fractions == original


def test_mixture_z_over_a_accepts_rounding_sum_below_one():
    fractions = {"H": 0.11111, "O": 0.88888}  # 0.99999
    value = calculate_mixture_z_over_a(fractions)
    assert np.isfinite(value)
    assert value > 0.0


def test_mixture_z_over_a_rejects_materially_incomplete_composition():
    with pytest.raises(ValueError, match="approximately 1"):
        calculate_mixture_z_over_a({"H": 0.1, "O": 0.8})


def test_mixture_z_over_a_rejects_unknown_element():
    with pytest.raises(ValueError, match="Unsupported element"):
        calculate_mixture_z_over_a({"H": 0.5, "Xx": 0.5})


def test_mixture_z_over_a_rejects_negative_fraction():
    with pytest.raises(ValueError, match="Invalid elemental mass fraction"):
        calculate_mixture_z_over_a({"H": 1.00001, "O": -0.00001})


def test_water_z_over_a_is_finite():
    value = calculate_mixture_z_over_a(WATER_MASS_FRACTIONS)
    assert value == pytest.approx(
        0.111894 / 1.00794 + 0.888106 * 8.0 / 15.9994
    )


def test_proton_kinematics_150_mev():
    result = proton_kinematics(150.0)
    assert result.gamma > 1.0
    assert 0.0 < result.beta_squared < 1.0
    assert result.t_max_mev > 0.0


def test_mass_stopping_power_accepts_doserad_rounded_fractions():
    result = calculate_mass_stopping_power(
        {"H": 0.02704, "C": 0.12078, "N": 0.04395, "O": 0.44402,
         "Na": 0.00105, "Mg": 0.00218, "P": 0.11234, "S": 0.00314,
         "Ca": 0.2455},  # sum 1.00000? source-style rounded composition
        mean_excitation_energy_eV=117.9222,
        kinetic_energy_mev=150.0,
    )
    assert result.mass_stopping_power_mev_cm2_g > 0.0
    assert result.input_mass_fraction_sum == pytest.approx(1.0, abs=2e-5)


def test_mass_stopping_power_reports_normalization():
    result = calculate_mass_stopping_power(
        {"H": 0.11112, "O": 0.88889},
        mean_excitation_energy_eV=78.0,
        kinetic_energy_mev=150.0,
    )
    assert result.input_mass_fraction_sum == pytest.approx(1.00001)
    assert result.mass_fractions_normalized_for_calculation is True


def test_linear_stopping_power_density_scaling():
    fractions = {"H": 0.111894, "O": 0.888106}
    at_one = calculate_linear_stopping_power(
        fractions, 78.0, density_g_cm3=1.0
    )
    at_twelve = calculate_linear_stopping_power(
        fractions, 78.0, density_g_cm3=1.2
    )
    assert at_twelve.linear_stopping_power_mev_mm == pytest.approx(
        1.2 * at_one.linear_stopping_power_mev_mm
    )


def test_spr_water_like_material_is_one():
    water_like = _material(WATER_MASS_FRACTIONS)
    water_like = DoseRADMaterial(
        material_id=1,
        name="WaterLike",
        hu_min=0.0,
        hu_max=1.0,
        nominal_density_g_cm3=1.0,
        elemental_mass_fractions=WATER_MASS_FRACTIONS,
        mean_excitation_energy_eV=78.0,
        source_variable="WaterLike",
    )
    spr = calculate_spr(
        water_like,
        density_g_cm3=1.0,
        water_mean_excitation_energy_ev=78.0,
    )
    assert spr == pytest.approx(1.0, rel=1e-12)


def test_spr_scales_with_density_for_same_composition():
    material = DoseRADMaterial(
        material_id=1,
        name="WaterLike",
        hu_min=0.0,
        hu_max=1.0,
        nominal_density_g_cm3=1.0,
        elemental_mass_fractions=WATER_MASS_FRACTIONS,
        mean_excitation_energy_eV=78.0,
        source_variable="WaterLike",
    )
    spr_one = calculate_spr(material, 1.0)
    spr_high = calculate_spr(material, 1.2)
    assert spr_high == pytest.approx(1.2 * spr_one, rel=1e-12)


def test_fraction_sum_tolerance_is_rounding_scale():
    assert MASS_FRACTION_SUM_TOLERANCE == pytest.approx(1.0e-3)
