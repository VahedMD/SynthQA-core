"""Dependency-light metrics for CT/sCT pencil-beam dose-profile comparisons."""
from __future__ import annotations

import numpy as np


def fit_reference_scale(reference: np.ndarray, calculated: np.ndarray, mask: np.ndarray) -> float:
    """Least-squares scalar mapping calculated CT dose to reference CT dose.

    The same scale must subsequently be applied to both CT and sCT PB profiles;
    fitting a separate scale to sCT would conceal perturbation-induced changes.
    """
    ref = np.asarray(reference, dtype=np.float64)
    calc = np.asarray(calculated, dtype=np.float64)
    use = np.asarray(mask, dtype=bool) & np.isfinite(ref) & np.isfinite(calc)
    if ref.shape != calc.shape or use.shape != ref.shape:
        raise ValueError("reference, calculated and mask must have identical shapes")
    denom = float(np.dot(calc[use], calc[use])) if np.any(use) else 0.0
    if denom <= np.finfo(float).eps:
        return float("nan")
    return float(np.dot(ref[use], calc[use]) / denom)


def compare_profiles(reference: np.ndarray, estimate: np.ndarray, mask: np.ndarray | None = None) -> dict[str, float | int]:
    """Return paired profile errors on a pre-defined common valid mask."""
    ref = np.asarray(reference, dtype=np.float64)
    est = np.asarray(estimate, dtype=np.float64)
    if ref.shape != est.shape:
        raise ValueError("reference and estimate must have identical shapes")
    use = np.isfinite(ref) & np.isfinite(est)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != ref.shape:
            raise ValueError("mask must have the same shape as profiles")
        use &= m
    n = int(use.sum())
    if n == 0:
        return {"n": 0, "mae": float("nan"), "rmse": float("nan"), "nrmse": float("nan"), "pearson_r": float("nan")}
    delta = est[use] - ref[use]
    mae = float(np.mean(np.abs(delta)))
    rmse = float(np.sqrt(np.mean(delta ** 2)))
    scale = float(np.max(np.abs(ref[use])))
    nrmse = rmse / scale if scale > 0 else float("nan")
    if n >= 2 and np.std(ref[use]) > 0 and np.std(est[use]) > 0:
        corr = float(np.corrcoef(ref[use], est[use])[0, 1])
    else:
        corr = float("nan")
    return {"n": n, "mae": mae, "rmse": rmse, "nrmse": nrmse, "pearson_r": corr}
