"""First-order and finite WEPL-mapping estimators.

First-order (local):
    ΔR_first ≈ −ΔWEPL(R80_ref) / SPR_ref(R80_ref)

Finite mapping:
    D_sCT(z) = D_ref(z + ΔWEPL(z)); ΔR_finite = R80(D_sCT) − R80(D_ref)

The finite mapping is an analytical remapping of the reference profile.
It is not an independent dose recalculation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from synthqa_core.risk.validity import classify_spr_validity, low_spr_path_flag
from synthqa_core.risk.wepl_dose_gradient import (
    RiskProfile,
    extract_r80,
    reconstruct_perturbed_dose,
)


@dataclass
class EstimatorResult:
    """Range-displacement estimators and SPR diagnostics for one beamlet."""

    r80_ref_mm: float
    r80_finite_map_mm: float
    first_order_mm: float
    finite_map_mm: float
    remapped_profile_mm: float
    inverse_vs_profile_mm: float
    delta_wepl_r80_mm: float
    spr_ref_r80: float
    spr_sct_r80: float
    spr_ref_min_path: float
    low_spr_path_flag: bool | None
    spr_validity_regime: str
    effective_spr_interval: float
    linearization_error_mm: float
    linearization_relative_error: float
    effective_to_local_spr_ratio: float
    interval_length_mm: float
    spr_interval_mean: float
    spr_interval_min: float
    spr_interval_max: float
    spr_interval_std: float
    spr_interval_cv: float
    r80_status: str


def _interp(x: float, xp: NDArray, fp: NDArray) -> float:
    if not np.isfinite(x) or xp.size < 2:
        return float("nan")
    return float(np.interp(x, xp, fp))


def compute_estimators(
    profile: RiskProfile,
    spr_ref: NDArray | None = None,
    spr_sct: NDArray | None = None,
) -> EstimatorResult:
    """Compute first-order and finite-mapping estimators from a risk profile.

    Parameters
    ----------
    profile:
        RiskProfile with path_mm, cumulative_delta_wepl_mm, and dose.
    spr_ref, spr_sct:
        Optional per-sample SPR arrays (same length as path_mm). When
        provided, local and interval SPR diagnostics are filled.
    """
    path = np.asarray(profile.path_mm, dtype=np.float64)
    delta = np.asarray(profile.cumulative_delta_wepl_mm, dtype=np.float64)
    dose = np.asarray(profile.dose, dtype=np.float64)

    r80_ref = extract_r80(path, dose)
    d_sct = reconstruct_perturbed_dose(path, dose, delta)
    r80_finite = extract_r80(path, d_sct)
    finite_map = (
        r80_finite - r80_ref
        if np.isfinite(r80_ref) and np.isfinite(r80_finite)
        else float("nan")
    )
    # Remapped-profile R80 is the same finite mapping by construction.
    remapped = finite_map
    inverse_vs_profile = 0.0 if np.isfinite(finite_map) else float("nan")

    delta_at_r80 = _interp(r80_ref, path, delta) if np.isfinite(r80_ref) else float("nan")

    # Local SPR at R80.
    spr_ref_arr = None if spr_ref is None else np.asarray(spr_ref, dtype=np.float64)
    spr_sct_arr = None if spr_sct is None else np.asarray(spr_sct, dtype=np.float64)
    if spr_ref_arr is not None and spr_ref_arr.shape != path.shape:
        raise ValueError("spr_ref must have the same shape as profile.path_mm.")
    if spr_sct_arr is not None and spr_sct_arr.shape != path.shape:
        raise ValueError("spr_sct must have the same shape as profile.path_mm.")
    if spr_ref_arr is not None and np.isfinite(r80_ref):
        spr_local = _interp(r80_ref, path, spr_ref_arr)
    else:
        spr_local = float("nan")
    if spr_sct_arr is not None and np.isfinite(r80_ref):
        spr_sct_local = _interp(r80_ref, path, spr_sct_arr)
    else:
        spr_sct_local = float("nan")

    finite_spr = (spr_ref_arr[np.isfinite(spr_ref_arr)]
                  if spr_ref_arr is not None else np.empty(0, dtype=np.float64))
    spr_min_path = float(np.min(finite_spr)) if finite_spr.size else float("nan")
    path_low_flag = low_spr_path_flag(spr_ref_arr)
    validity_regime = classify_spr_validity(spr_local)

    # First-order: −ΔWEPL(R80) / SPR_ref(R80). Missing/invalid SPR is
    # explicitly unclassifiable; never substitute SPR=1.0.
    if np.isfinite(delta_at_r80) and np.isfinite(spr_local) and spr_local > 1e-6:
        first_order = -delta_at_r80 / spr_local
    else:
        first_order = float("nan")

    # Effective SPR over the finite interval [min(R80_ref, R80_finite), max(...)].
    # If the interval contains fewer than 2 samples (narrow shift), expand
    # to the nearest samples so the diagnostic is still defined.
    if np.isfinite(r80_ref) and np.isfinite(r80_finite) and spr_ref is not None:
        spr_arr = np.asarray(spr_ref, dtype=np.float64)
        lo, hi = sorted([r80_ref, r80_finite])
        mask = (path >= lo) & (path <= hi)
        if mask.sum() < 2 and path.size >= 2:
            # Include the samples immediately bracketing the interval.
            i_lo = int(np.searchsorted(path, lo))
            i_hi = int(np.searchsorted(path, hi, side="right"))
            i_lo = max(0, i_lo - 1)
            i_hi = min(path.size, i_hi + 1)
            if i_hi - i_lo >= 2:
                mask = np.zeros(path.size, dtype=bool)
                mask[i_lo:i_hi] = True
        if mask.sum() >= 2:
            spr_int = spr_arr[mask]
            length = float(hi - lo)
            mean_spr = float(np.mean(spr_int))
            effective = mean_spr
            ratio = effective / spr_local if abs(spr_local) > 1e-6 else float("nan")
            std = float(np.std(spr_int))
            cv = std / mean_spr if abs(mean_spr) > 1e-6 else float("nan")
            smin, smax = float(np.min(spr_int)), float(np.max(spr_int))
        else:
            length = mean_spr = effective = ratio = std = cv = smin = smax = float("nan")
    else:
        length = mean_spr = effective = ratio = std = cv = smin = smax = float("nan")

    lin_err = (
        first_order - finite_map
        if np.isfinite(first_order) and np.isfinite(finite_map)
        else float("nan")
    )
    lin_rel = (
        lin_err / abs(finite_map)
        if np.isfinite(lin_err) and abs(finite_map) > 1e-6
        else float("nan")
    )

    status = "ok" if np.isfinite(r80_ref) else "r80_unavailable"

    return EstimatorResult(
        r80_ref_mm=r80_ref,
        r80_finite_map_mm=r80_finite,
        first_order_mm=first_order,
        finite_map_mm=finite_map,
        remapped_profile_mm=remapped,
        inverse_vs_profile_mm=inverse_vs_profile,
        delta_wepl_r80_mm=delta_at_r80,
        spr_ref_r80=spr_local,
        spr_sct_r80=spr_sct_local,
        spr_ref_min_path=spr_min_path,
        low_spr_path_flag=path_low_flag,
        spr_validity_regime=validity_regime,
        effective_spr_interval=effective,
        linearization_error_mm=lin_err,
        linearization_relative_error=lin_rel,
        effective_to_local_spr_ratio=ratio,
        interval_length_mm=length,
        spr_interval_mean=mean_spr,
        spr_interval_min=smin,
        spr_interval_max=smax,
        spr_interval_std=std,
        spr_interval_cv=cv,
        r80_status=status,
    )
