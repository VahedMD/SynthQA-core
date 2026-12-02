#!/usr/bin/env python3
"""Axis-aligned digital-phantom localization matching the original benchmark.

Uses the analytical dose from synthetic_benchmark.create_analytical_dose
(Gaussian peak, sigma=5 mm, plus entrance ramp) and the same slab geometry
as the original figure pipeline.

  PYTHONPATH=src python scripts/eval_digital_phantom_axis.py
"""
from __future__ import annotations

import numpy as np


def _hu_to_density(hu: np.ndarray) -> np.ndarray:
    curve = np.array([
        [-1024, 1.200000e-03], [-999, 1.210000e-03],
        [-200, 8.043754e-01], [-199, 8.183035e-01],
        [-10, 1.006579e+00], [-9, 9.966749e-01],
        [120, 1.126553e+00], [121, 1.095097e+00],
        [3000, 3.027294e+00], [4000, 3.698428e+00],
    ])
    h = np.clip(hu, curve[0, 0], curve[-1, 0])
    return np.interp(h, curve[:, 0], curve[:, 1])


def create_synthetic_ct(shape=(100, 100, 100)):
    """Water background + bone slab (original geometry)."""
    ct = np.zeros(shape, dtype=np.float64)
    ct[40:50, 30:70, 30:70] = 1000.0
    return ct


def create_synthetic_sct(ct_ref: np.ndarray, error_magnitude: float = 200.0) -> np.ndarray:
    """Regional bone underestimation (HU > 500)."""
    sct = ct_ref.copy()
    sct[ct_ref > 500] -= error_magnitude
    return sct


def compute_wepl_along_axis(spr: np.ndarray, spacing_z: float) -> np.ndarray:
    return np.cumsum(spr, axis=0) * spacing_z


def create_analytical_dose(
    spr_array: np.ndarray,
    spacing_z: float,
    nominal_range: float = 150.0,
    max_dose: float = 10.0,
    sigma: float = 5.0,
) -> np.ndarray:
    """Analytical dose from the original synthetic_benchmark."""
    wepl = compute_wepl_along_axis(spr_array, spacing_z)
    dose = max_dose * np.exp(-0.5 * ((wepl - nominal_range) / sigma) ** 2)
    entrance_dose = 0.3 * max_dose
    entrance_mask = wepl < nominal_range
    dose[entrance_mask] = np.maximum(
        dose[entrance_mask],
        entrance_dose * (wepl[entrance_mask] / nominal_range),
    )
    return dose


def dice_sens_spec(pred: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    pred = pred.astype(bool)
    ref = ref.astype(bool)
    tp = np.count_nonzero(pred & ref)
    fp = np.count_nonzero(pred & ~ref)
    fn = np.count_nonzero(~pred & ref)
    tn = np.count_nonzero(~pred & ~ref)
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return dice, sens, spec


def main() -> int:
    print("Building phantom (original analytical model)...")
    ct_ref = create_synthetic_ct()
    ct_sct = create_synthetic_sct(ct_ref, 200.0)
    spacing_z = 2.0

    # Linear SPR approximation (SPR ≈ ρ).
    spr_ref = _hu_to_density(ct_ref)
    spr_sct = _hu_to_density(ct_sct)
    delta_spr = spr_sct - spr_ref
    delta_wepl = compute_wepl_along_axis(delta_spr, spacing_z)

    dose_ref = create_analytical_dose(spr_ref, spacing_z)
    dose_sct = create_analytical_dose(spr_sct, spacing_z)
    dose_error = np.abs(dose_sct - dose_ref)

    grad = np.abs(np.gradient(dose_ref, spacing_z, axis=0))
    risk = np.abs(delta_wepl) * grad

    # Relative threshold (fraction of each map max). Raw 95th-percentile of
    # the full volume is dominated by near-zero tails.
    frac = 0.20
    risk_bin = risk >= frac * np.nanmax(risk)
    err_bin = dose_error >= frac * np.nanmax(dose_error)
    dice, sens, spec = dice_sens_spec(risk_bin, err_bin)

    # Correlation in the high-dose region (as in the original benchmark).
    mask = dose_ref > 0.05 * dose_ref.max()
    if np.std(risk[mask]) > 0:
        corr = float(np.corrcoef(risk[mask], dose_error[mask])[0, 1])
    else:
        corr = float("nan")

    print()
    print("Digital phantom localization (Model B, original analytical dose)")
    print("-" * 60)
    print(f"Dice (rel. {frac:.0%}):   {dice:.3f}")
    print(f"Sensitivity:         {sens:.3f}")
    print(f"Specificity:         {spec:.3f}")
    print(f"Correlation:         {corr:.3f}")
    print(f"Max |ΔWEPL|:         {np.max(np.abs(delta_wepl)):.2f} mm")
    print()
    print("Manuscript reference: Dice 0.939, sens 0.920, spec 0.998")

    # Same ray as the plot (index 50, 50).
    z_mm = (np.arange(ct_ref.shape[0]) + 0.5) * spacing_z
    def r80(profile):
        peak = profile.max()
        thr = 0.8 * peak
        idx = int(np.argmax(profile))
        for i in range(idx, len(profile) - 1):
            if profile[i] >= thr and profile[i + 1] < thr:
                frac = (thr - profile[i]) / (profile[i + 1] - profile[i])
                return float(z_mm[i] + frac * (z_mm[i + 1] - z_mm[i]))
        return float("nan")
    r_ref = r80(dose_ref[:, 50, 50])
    r_sct = r80(dose_sct[:, 50, 50])
    print(f"Through-slab ΔR80 (index 50,50): {r_sct - r_ref:+.2f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
