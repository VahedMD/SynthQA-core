"""Controlled HU perturbations for analytical sCT QA verification.

The DoseRAD2026 training set contains only the reference CT. Synthetic CT
errors are therefore introduced by perturbing the CT itself. The resulting
volume is supplied as the sCT argument to the on-demand ray pathway.

Supported perturbations (Stage A analytical checks):
- Global HU offset
- Slab (axis-aligned) HU offset
- Optional clipping to the official HU calibration interval

These functions do not modify the input array.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from synthqa_core.calibration.doserad_materials import DOSERAD_HU_MAX, DOSERAD_HU_MIN


@dataclass(frozen=True)
class PerturbationSpec:
    """Description of a single HU perturbation."""

    kind: str  # "global_offset" or "slab_offset"
    delta_hu: float
    axis: int | None = None          # 0=Z, 1=Y, 2=X for slab
    start: int | None = None
    stop: int | None = None
    clip_to_calibration: bool = True


def apply_global_hu_offset(
    hu: NDArray,
    delta_hu: float,
    *,
    clip_to_calibration: bool = True,
) -> NDArray[np.float64]:
    """Return a copy of ``hu`` with a constant offset added.

    Parameters
    ----------
    hu:
        Reference CT in ZYX order.
    delta_hu:
        Offset in Hounsfield units. Positive values increase stopping power.
    clip_to_calibration:
        If True, values outside [DOSERAD_HU_MIN, DOSERAD_HU_MAX] are clipped.
        The original pipeline rejects out-of-range HU, so clipping is the
        safe default for exploratory perturbations.
    """
    out = np.asarray(hu, dtype=np.float64) + float(delta_hu)
    if clip_to_calibration:
        out = np.clip(out, DOSERAD_HU_MIN, DOSERAD_HU_MAX)
    return out


def apply_slab_hu_offset(
    hu: NDArray,
    delta_hu: float,
    axis: int,
    start: int,
    stop: int,
    *,
    clip_to_calibration: bool = True,
) -> NDArray[np.float64]:
    """Add ``delta_hu`` inside an axis-aligned slab.

    Parameters
    ----------
    axis:
        0 = Z, 1 = Y, 2 = X (NumPy ZYX convention).
    start, stop:
        Half-open index range along ``axis``.
    """
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0 (Z), 1 (Y) or 2 (X).")
    arr = np.asarray(hu)
    if not (0 <= start < stop <= arr.shape[axis]):
        raise ValueError(
            f"Invalid slab range [{start}, {stop}) for axis {axis} "
            f"of length {arr.shape[axis]}."
        )
    out = np.array(arr, dtype=np.float64, copy=True)
    sl = [slice(None)] * 3
    sl[axis] = slice(start, stop)
    out[tuple(sl)] += float(delta_hu)
    if clip_to_calibration:
        out = np.clip(out, DOSERAD_HU_MIN, DOSERAD_HU_MAX)
    return out


def apply_perturbation(
    hu: NDArray,
    spec: PerturbationSpec,
) -> NDArray[np.float64]:
    """Dispatch a PerturbationSpec to the corresponding function."""
    if spec.kind == "global_offset":
        return apply_global_hu_offset(
            hu, spec.delta_hu, clip_to_calibration=spec.clip_to_calibration
        )
    if spec.kind == "slab_offset":
        if spec.axis is None or spec.start is None or spec.stop is None:
            raise ValueError("slab_offset requires axis, start and stop.")
        return apply_slab_hu_offset(
            hu,
            spec.delta_hu,
            spec.axis,
            spec.start,
            spec.stop,
            clip_to_calibration=spec.clip_to_calibration,
        )
    raise ValueError(f"Unknown perturbation kind: {spec.kind!r}")


def apply_model_a(hu: NDArray) -> NDArray[np.float64]:
    """Model A: uniform +50 HU calibration offset (Eq. 8).

    Accumulates coherently along every ray and produces large range shifts
    (Taylor-breakdown regime for single-beamlet distal fall-off widths).
    """
    return apply_global_hu_offset(hu, 50.0, clip_to_calibration=True)


def apply_model_b(hu: NDArray, bone_threshold_hu: float = 300.0) -> NDArray[np.float64]:
    """Model B: cortical-bone underestimation (Eq. 8).

    Voxels with HU_ref > bone_threshold_hu receive −200 HU; all other voxels
    are unchanged. This produces spatially localized ΔWEPL whose magnitude
    depends on the bone path length of each ray. Rays that never traverse
    bone receive exactly zero perturbation (built-in negative controls).
    """
    arr = np.asarray(hu, dtype=np.float64)
    out = arr.copy()
    bone = arr > float(bone_threshold_hu)
    out[bone] -= 200.0
    # Clip only the modified voxels to stay inside the calibration interval.
    out = np.clip(out, DOSERAD_HU_MIN, DOSERAD_HU_MAX)
    return out


def apply_model_c(
    hu: NDArray,
    *,
    sigma_soft_hu: float = 30.0,
    sigma_bone_hu: float = 60.0,
    bone_threshold_hu: float = 300.0,
    correlation_mm: float = 5.0,
    spacing_mm: float = 1.0,
    seed: int = 42,
) -> NDArray[np.float64]:
    """Realistic sCT error: spatially correlated, HU-dependent noise.

    Soft tissue receives ~30 HU RMS; bone receives ~60 HU RMS.
    Noise is smoothed to a correlation length of ~5 mm so that
    adjacent voxels are not independent.
    """
    rng = np.random.RandomState(seed)
    noise = rng.normal(0.0, 1.0, hu.shape)
    # Box smooth as a scipy-free approximation to Gaussian correlation.
    k = max(1, int(round(correlation_mm / spacing_mm)))
    if k > 1:
        kernel = np.ones(k) / k
        for axis in range(noise.ndim):
            noise = np.apply_along_axis(
                lambda m: np.convolve(m, kernel, mode="same"), axis, noise
            )
    noise = noise / (noise.std() + 1e-12)

    sigma = np.where(hu > bone_threshold_hu, sigma_bone_hu, sigma_soft_hu)
    out = np.asarray(hu, dtype=np.float64) + sigma * noise
    # Keep HU inside the DoseRAD calibration range.
    return np.clip(out, -1024.0, 4000.0)
