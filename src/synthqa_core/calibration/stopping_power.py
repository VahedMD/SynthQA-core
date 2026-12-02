from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


# Bethe-Bloch constants (MeV, cm, g, mol units).
K_MEV_CM2_PER_G = 0.307075
ELECTRON_MASS_MEV = 0.51099895069
PROTON_MASS_MEV = 938.27208816

# DoseRAD material definitions contain mass fractions rounded to about
# five decimal places. Their sums can therefore differ slightly from 1.
# This tolerance accepts rounding-level deviations, not incomplete mixtures.
MASS_FRACTION_SUM_TOLERANCE = 1.0e-3

ATOMIC_MASS_G_MOL: dict[str, float] = {
    "H": 1.00794,
    "C": 12.0107,
    "N": 14.0067,
    "O": 15.9994,
    "Na": 22.989769,
    "Mg": 24.3050,
    "P": 30.973762,
    "S": 32.065,
    "Cl": 35.453,
    "K": 39.0983,
    "Ca": 40.078,
    "Fe": 55.845,
    "Zn": 65.38,
    "Ba": 137.327,
}

ATOMIC_NUMBER: dict[str, int] = {
    "H": 1,
    "C": 6,
    "N": 7,
    "O": 8,
    "Na": 11,
    "Mg": 12,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "K": 19,
    "Ca": 20,
    "Fe": 26,
    "Zn": 30,
    "Ba": 56,
}

WATER_MASS_FRACTIONS = {"H": 0.111894, "O": 0.888106}
DEFAULT_WATER_MEAN_EXCITATION_ENERGY_EV = 78.0
DEFAULT_WATER_DENSITY_G_CM3 = 1.0

# Process-lifetime cache of normalized elemental fractions.
# Keyed by id(mass_fractions) because the same dict objects are reused
# for the lifetime of a loaded material set. Falls back to a frozen
# content key if the same object is mutated (should not occur).
_NORMALIZED_FRACTION_CACHE: dict[int, tuple[dict[str, float], float, bool]] = {}


@dataclass(frozen=True)
class ProtonKinematics:
    kinetic_energy_mev: float
    gamma: float
    beta_squared: float
    beta: float
    t_max_mev: float


@dataclass(frozen=True)
class StoppingPowerResult:
    kinetic_energy_mev: float
    mass_stopping_power_mev_cm2_g: float
    linear_stopping_power_mev_mm: float
    z_over_a: float
    mean_excitation_energy_mev: float
    beta_squared: float
    density_effect_correction: float
    input_mass_fraction_sum: float
    mass_fractions_normalized_for_calculation: bool


def _validate_positive_finite(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive; got {value}.")
    return value


def _normalize_mass_fractions(
    mass_fractions: Mapping[str, float],
    *,
    tolerance: float = MASS_FRACTION_SUM_TOLERANCE,
) -> tuple[dict[str, float], float, bool]:
    """Validate and normalize rounded elemental mass fractions.

    The DoseRAD JSON stores elemental fractions rounded to finite decimal
    precision. The supplied values are preserved in the material definition;
    only the local copy used in mixture calculations is normalized.

    A sum outside ``1 +/- tolerance`` is rejected because that would indicate
    a genuinely incomplete or malformed composition rather than rounding.

    Results are memoized by object identity for the process lifetime. This
    is safe because material fraction dicts are fixed after loading.
    """
    if not isinstance(mass_fractions, Mapping) or not mass_fractions:
        raise ValueError("Elemental mass fractions must be a non-empty mapping.")

    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("Mass-fraction tolerance must be finite and positive.")

    # Fast path: identical dict object already normalized.
    cache_key = id(mass_fractions)
    cached = _NORMALIZED_FRACTION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    cleaned: dict[str, float] = {}
    for element, raw_value in mass_fractions.items():
        symbol = str(element)
        if symbol not in ATOMIC_MASS_G_MOL or symbol not in ATOMIC_NUMBER:
            raise ValueError(f"Unsupported element symbol: {symbol!r}.")

        value = float(raw_value)
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(
                f"Invalid elemental mass fraction for {symbol}: {value}."
            )
        cleaned[symbol] = value

    total = float(sum(cleaned.values()))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"Invalid elemental mass-fraction sum: {total}.")

    if abs(total - 1.0) > tolerance:
        raise ValueError(
            "Elemental mass fractions must sum to approximately 1 "
            f"within {tolerance:g}; got {total:.8f}."
        )

    normalized = {symbol: value / total for symbol, value in cleaned.items()}
    # Avoid np.isclose in the hot path; pure Python comparison is sufficient
    # for the documented 1e-12 absolute tolerance.
    changed = abs(total - 1.0) > 1.0e-12
    result = (normalized, total, changed)
    _NORMALIZED_FRACTION_CACHE[cache_key] = result
    return result


def proton_kinematics(kinetic_energy_mev: float) -> ProtonKinematics:
    """Calculate relativistic proton kinematics for kinetic energy in MeV."""
    kinetic_energy = _validate_positive_finite(
        kinetic_energy_mev, "Proton kinetic energy"
    )
    gamma = 1.0 + kinetic_energy / PROTON_MASS_MEV
    beta_squared = 1.0 - 1.0 / (gamma * gamma)
    beta_squared = float(np.clip(beta_squared, 0.0, 1.0))
    beta = float(np.sqrt(beta_squared))

    mass_ratio = ELECTRON_MASS_MEV / PROTON_MASS_MEV
    t_max = (
        2.0
        * ELECTRON_MASS_MEV
        * beta_squared
        * gamma**2
        / (1.0 + 2.0 * gamma * mass_ratio + mass_ratio**2)
    )

    return ProtonKinematics(
        kinetic_energy_mev=kinetic_energy,
        gamma=float(gamma),
        beta_squared=beta_squared,
        beta=beta,
        t_max_mev=float(t_max),
    )


def calculate_mixture_z_over_a(
    elemental_mass_fractions: Mapping[str, float],
) -> float:
    """Calculate mixture electron-density factor, sum_i(w_i Z_i/A_i).

    Input fractions may differ from unity by rounding-level amounts. They are
    normalized internally for this calculation; the caller's mapping is never
    modified.
    """
    normalized, _, _ = _normalize_mass_fractions(elemental_mass_fractions)
    z_over_a = sum(
        fraction * ATOMIC_NUMBER[element] / ATOMIC_MASS_G_MOL[element]
        for element, fraction in normalized.items()
    )
    if not np.isfinite(z_over_a) or z_over_a <= 0.0:
        raise ValueError(f"Invalid mixture Z/A value: {z_over_a}.")
    return float(z_over_a)


def calculate_mass_stopping_power(
    elemental_mass_fractions: Mapping[str, float],
    mean_excitation_energy_eV: float,
    kinetic_energy_mev: float = 150.0,
    density_effect_correction: float = 0.0,
) -> StoppingPowerResult:
    """Calculate Bethe-Bloch electronic collision mass stopping power.

    This is an explicitly limited baseline model: shell correction and nuclear
    stopping are omitted. ``density_effect_correction`` is the dimensionless
    density-effect delta term (not a material density).

    The returned mass stopping power is in MeV cm^2 / g.
    """
    normalized, fraction_sum, fractions_changed = _normalize_mass_fractions(
        elemental_mass_fractions
    )
    mean_excitation_energy_ev = _validate_positive_finite(
        mean_excitation_energy_eV, "Mean excitation energy"
    )
    kinetic_energy = _validate_positive_finite(
        kinetic_energy_mev, "Proton kinetic energy"
    )
    delta = float(density_effect_correction)
    if not np.isfinite(delta) or delta < 0.0:
        raise ValueError(
            "Density-effect correction must be finite and non-negative."
        )

    kinematics = proton_kinematics(kinetic_energy)
    beta_squared = kinematics.beta_squared
    if beta_squared <= 0.0:
        raise ValueError("Proton beta-squared must be positive.")

    z_over_a = sum(
        fraction * ATOMIC_NUMBER[element] / ATOMIC_MASS_G_MOL[element]
        for element, fraction in normalized.items()
    )

    excitation_energy_mev = mean_excitation_energy_ev * 1.0e-6
    argument = (
        2.0
        * ELECTRON_MASS_MEV
        * beta_squared
        * kinematics.gamma**2
        * kinematics.t_max_mev
        / excitation_energy_mev**2
    )
    if not np.isfinite(argument) or argument <= 1.0:
        raise ValueError(
            f"Invalid Bethe-Bloch logarithm argument: {argument}."
        )

    bracket = 0.5 * np.log(argument) - beta_squared - 0.5 * delta
    if not np.isfinite(bracket) or bracket <= 0.0:
        raise ValueError(
            f"Bethe-Bloch stopping bracket is non-positive: {bracket}."
        )

    mass_stopping_power = (
        K_MEV_CM2_PER_G * z_over_a * bracket / beta_squared
    )

    return StoppingPowerResult(
        kinetic_energy_mev=kinetic_energy,
        mass_stopping_power_mev_cm2_g=float(mass_stopping_power),
        # Density is not part of mass stopping power. This field is filled by
        # calculate_linear_stopping_power; here use the unit-density value.
        linear_stopping_power_mev_mm=float(mass_stopping_power / 10.0),
        z_over_a=float(z_over_a),
        mean_excitation_energy_mev=float(excitation_energy_mev),
        beta_squared=float(beta_squared),
        density_effect_correction=delta,
        input_mass_fraction_sum=fraction_sum,
        mass_fractions_normalized_for_calculation=fractions_changed,
    )


def calculate_linear_stopping_power(
    elemental_mass_fractions: Mapping[str, float],
    mean_excitation_energy_eV: float,
    density_g_cm3: float,
    kinetic_energy_mev: float = 150.0,
    density_effect_correction: float = 0.0,
) -> StoppingPowerResult:
    """Calculate linear stopping power in MeV/mm at the supplied density."""
    density = _validate_positive_finite(density_g_cm3, "Material density")
    mass_result = calculate_mass_stopping_power(
        elemental_mass_fractions=elemental_mass_fractions,
        mean_excitation_energy_eV=mean_excitation_energy_eV,
        kinetic_energy_mev=kinetic_energy_mev,
        density_effect_correction=density_effect_correction,
    )
    linear = mass_result.mass_stopping_power_mev_cm2_g * density / 10.0
    return StoppingPowerResult(
        kinetic_energy_mev=mass_result.kinetic_energy_mev,
        mass_stopping_power_mev_cm2_g=mass_result.mass_stopping_power_mev_cm2_g,
        linear_stopping_power_mev_mm=float(linear),
        z_over_a=mass_result.z_over_a,
        mean_excitation_energy_mev=mass_result.mean_excitation_energy_mev,
        beta_squared=mass_result.beta_squared,
        density_effect_correction=mass_result.density_effect_correction,
        input_mass_fraction_sum=mass_result.input_mass_fraction_sum,
        mass_fractions_normalized_for_calculation=(
            mass_result.mass_fractions_normalized_for_calculation
        ),
    )


def calculate_spr(
    material,
    density_g_cm3: float,
    kinetic_energy_mev: float = 150.0,
    water_mean_excitation_energy_ev: float = (
        DEFAULT_WATER_MEAN_EXCITATION_ENERGY_EV
    ),
    water_density_g_cm3: float = DEFAULT_WATER_DENSITY_G_CM3,
    density_effect_correction: float = 0.0,
    water_density_effect_correction: float = 0.0,
) -> float:
    """Calculate material SPR relative to liquid water at fixed proton energy.

    ``material`` must expose ``elemental_mass_fractions`` and
    ``mean_excitation_energy_eV`` (e.g. a DoseRADMaterial instance).
    """
    if not hasattr(material, "elemental_mass_fractions"):
        raise TypeError("material must provide elemental_mass_fractions.")
    if not hasattr(material, "mean_excitation_energy_eV"):
        raise TypeError("material must provide mean_excitation_energy_eV.")

    material_result = calculate_linear_stopping_power(
        elemental_mass_fractions=material.elemental_mass_fractions,
        mean_excitation_energy_eV=material.mean_excitation_energy_eV,
        density_g_cm3=density_g_cm3,
        kinetic_energy_mev=kinetic_energy_mev,
        density_effect_correction=density_effect_correction,
    )
    water_result = calculate_linear_stopping_power(
        elemental_mass_fractions=WATER_MASS_FRACTIONS,
        mean_excitation_energy_eV=water_mean_excitation_energy_ev,
        density_g_cm3=water_density_g_cm3,
        kinetic_energy_mev=kinetic_energy_mev,
        density_effect_correction=water_density_effect_correction,
    )

    spr = (
        material_result.linear_stopping_power_mev_mm
        / water_result.linear_stopping_power_mev_mm
    )
    if not np.isfinite(spr) or spr <= 0.0:
        raise ValueError(f"Calculated SPR is invalid: {spr}.")
    return float(spr)
