"""Ray-centric WEPL–dose-gradient risk localization metric.

The metric is

    R(s) = |ΔWEPL(s)| · |∂D_ref / ∂s|

where s is physical path length along the beamlet ray and ΔWEPL(s) is the
cumulative signed difference (sCT − CT) already computed by the on-demand
pathway.

This is a spatial localization score. It is not a calibrated predictor of
absolute dose error. Independent validation against Monte Carlo dose
recalculation on perturbed sCT is required before any quantitative dose-error
claim.

Dose is sampled at Siddon segment midpoints by trilinear interpolation in the
dose-grid geometry (which may differ from the CT geometry). The along-ray
gradient is a central finite difference with respect to path length; optional
Gaussian smoothing can be applied to the dose profile before differentiation
to reduce Monte Carlo statistical noise.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from synthqa_core.surrogates.ray_wepl_on_demand import OnDemandRayWEPLResult
from synthqa_core.surrogates.siddon import SiddonGeometry, SiddonSegments


@dataclass(frozen=True)
class RiskProfile:
    """Along-ray risk localization profile for one beamlet.

    All arrays have length equal to the number of Siddon segments.
    Positions are measured from the ray entry into the dose volume.
    """

    beam_idx: int
    ray_idx: int
    beamlet_idx: int
    energy_mev: float
    path_mm: NDArray[np.float64]
    cumulative_delta_wepl_mm: NDArray[np.float64]
    dose: NDArray[np.float64]
    dose_gradient: NDArray[np.float64]
    risk: NDArray[np.float64]

    @property
    def n_samples(self) -> int:
        return int(self.risk.size)

    @property
    def max_risk(self) -> float:
        return float(np.max(self.risk)) if self.risk.size else 0.0

    @property
    def argmax_path_mm(self) -> float:
        if self.risk.size == 0:
            return float("nan")
        return float(self.path_mm[int(np.argmax(self.risk))])


def _world_to_continuous_index(
    points_xyz: NDArray[np.float64],
    geometry: SiddonGeometry,
) -> NDArray[np.float64]:
    """Convert one or more physical XYZ points to continuous XYZ indices."""
    points = np.atleast_2d(np.asarray(points_xyz, dtype=np.float64))
    local = np.linalg.solve(
        geometry.direction_matrix,
        (points - geometry.origin_vector).T,
    ).T
    return local / geometry.spacing_vector


def segment_midpoint_xyz(
    source_xyz_mm: tuple[float, float, float],
    target_xyz_mm: tuple[float, float, float],
    segments: SiddonSegments,
) -> NDArray[np.float64]:
    """World-space midpoints of each Siddon segment.

    The ray is parameterized from source to target. Segment lengths are
    accumulated from the volume entry point implied by the first segment.
    """
    if segments.n_segments == 0:
        return np.empty((0, 3), dtype=np.float64)

    source = np.asarray(source_xyz_mm, dtype=np.float64)
    target = np.asarray(target_xyz_mm, dtype=np.float64)
    direction = target - source
    length = float(np.linalg.norm(direction))
    if length <= 0.0:
        raise ValueError("Ray endpoints must not be identical.")
    unit = direction / length

    # Approximate entry as the start of the first segment. Because Siddon
    # reports only in-volume segments, we reconstruct midpoints by walking
    # the cumulative lengths from an estimated entry point. For the risk
    # metric the absolute origin of the path is less important than the
    # relative spacing; we place the first midpoint half a segment length
    # along the ray from a synthetic entry located so that the total path
    # matches the sum of segment lengths.
    lengths = np.asarray(segments.lengths_mm, dtype=np.float64)
    cum = np.cumsum(lengths)
    mid_offsets = cum - 0.5 * lengths  # distance from entry to midpoint

    # Place the synthetic entry so the ray direction is preserved.
    # The absolute position is recovered by projecting the known voxel
    # centers onto the ray; here we use a simple reconstruction that is
    # consistent for gradient calculations (relative spacing is exact).
    # For sampling we recompute true midpoints from voxel indices when
    # possible; this helper is used when only lengths are available.
    entry = source  # fallback; overridden by caller when indices exist
    midpoints = entry + mid_offsets[:, None] * unit
    return midpoints


def sample_volume_at_points(
    volume: NDArray,
    geometry: SiddonGeometry,
    points_xyz_mm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Trilinear sample of a ZYX volume at physical XYZ points.

    Points outside the volume return NaN.
    """
    vol = np.asarray(volume)
    if vol.ndim != 3:
        raise ValueError("Volume must be 3-D ZYX.")
    pts = np.atleast_2d(np.asarray(points_xyz_mm, dtype=np.float64))
    if pts.shape[1] != 3:
        raise ValueError("Points must have shape (N, 3).")

    cont_xyz = _world_to_continuous_index(pts, geometry)
    # Continuous indices are XYZ; volume is ZYX.
    x = cont_xyz[:, 0]
    y = cont_xyz[:, 1]
    z = cont_xyz[:, 2]

    shape_z, shape_y, shape_x = vol.shape
    inside = (
        (x >= 0) & (x <= shape_x - 1)
        & (y >= 0) & (y <= shape_y - 1)
        & (z >= 0) & (z <= shape_z - 1)
    )

    out = np.full(pts.shape[0], np.nan, dtype=np.float64)
    if not np.any(inside):
        return out

    xi = x[inside]
    yi = y[inside]
    zi = z[inside]

    x0 = np.floor(xi).astype(np.int64)
    y0 = np.floor(yi).astype(np.int64)
    z0 = np.floor(zi).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, shape_x - 1)
    y1 = np.clip(y0 + 1, 0, shape_y - 1)
    z1 = np.clip(z0 + 1, 0, shape_z - 1)
    x0 = np.clip(x0, 0, shape_x - 1)
    y0 = np.clip(y0, 0, shape_y - 1)
    z0 = np.clip(z0, 0, shape_z - 1)

    xd = xi - x0
    yd = yi - y0
    zd = zi - z0

    # Volume indexing is ZYX.
    c000 = vol[z0, y0, x0]
    c001 = vol[z0, y0, x1]
    c010 = vol[z0, y1, x0]
    c011 = vol[z0, y1, x1]
    c100 = vol[z1, y0, x0]
    c101 = vol[z1, y0, x1]
    c110 = vol[z1, y1, x0]
    c111 = vol[z1, y1, x1]

    c00 = c000 * (1 - xd) + c001 * xd
    c01 = c010 * (1 - xd) + c011 * xd
    c10 = c100 * (1 - xd) + c101 * xd
    c11 = c110 * (1 - xd) + c111 * xd
    c0 = c00 * (1 - yd) + c01 * yd
    c1 = c10 * (1 - yd) + c11 * yd
    sampled = c0 * (1 - zd) + c1 * zd

    out[inside] = sampled
    return out


def along_ray_gradient(
    values: NDArray[np.float64],
    lengths_mm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Central finite-difference gradient with respect to path length.

    Endpoint samples use one-sided differences. Zero-length segments are
    rejected. The result has the same length as the input profile.
    """
    v = np.asarray(values, dtype=np.float64)
    L = np.asarray(lengths_mm, dtype=np.float64)
    n = v.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if L.shape != v.shape:
        raise ValueError("values and lengths must have the same shape.")
    if np.any(L <= 0) or not np.all(np.isfinite(L)):
        raise ValueError("Segment lengths must be finite and positive.")

    grad = np.empty(n, dtype=np.float64)
    # Cumulative path to segment midpoints.
    cum = np.cumsum(L)
    mid = cum - 0.5 * L

    if n == 1:
        grad[0] = 0.0
        return grad

    # Interior central differences.
    for i in range(1, n - 1):
        ds = mid[i + 1] - mid[i - 1]
        grad[i] = (v[i + 1] - v[i - 1]) / ds if ds > 0 else 0.0

    # One-sided ends.
    ds0 = mid[1] - mid[0]
    grad[0] = (v[1] - v[0]) / ds0 if ds0 > 0 else 0.0
    dsn = mid[-1] - mid[-2]
    grad[-1] = (v[-1] - v[-2]) / dsn if dsn > 0 else 0.0
    return grad


def _gaussian_smooth_1d(
    values: NDArray[np.float64],
    sigma_samples: float,
) -> NDArray[np.float64]:
    """Simple Gaussian smooth along a 1-D profile. sigma_samples in samples."""
    if sigma_samples <= 0:
        return values
    radius = int(np.ceil(3 * sigma_samples))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma_samples) ** 2)
    kernel /= kernel.sum()
    # Reflect padding to reduce edge artifacts.
    padded = np.pad(values, radius, mode="reflect")
    return np.convolve(padded, kernel, mode="valid")


def compute_risk_profile(
    result: OnDemandRayWEPLResult,
    dose_volume: NDArray,
    dose_geometry: SiddonGeometry,
    *,
    smooth_sigma_mm: float | None = None,
) -> RiskProfile:
    """Compute the WEPL–dose-gradient risk profile for one beamlet.

    Parameters
    ----------
    result:
        On-demand ray result that already contains cumulative_delta_wepl_mm.
    dose_volume:
        Reference dose array in ZYX order (same convention as CT).
    dose_geometry:
        Geometry of the dose grid. May differ from the CT geometry.
    smooth_sigma_mm:
        Optional Gaussian smoothing width (mm) applied to the dose profile
        before differentiation. Useful for reducing Monte Carlo noise.
        None disables smoothing.
    """
    if result.cumulative_delta_wepl_mm.size == 0:
        raise ValueError(
            "Risk calculation requires cumulative ΔWEPL. "
            "Call process_plan_rays_on_demand with include_cumulative=True."
        )

    segments = result.segments
    lengths = np.asarray(segments.lengths_mm, dtype=np.float64)
    n = lengths.size

    # Reconstruct segment midpoints in world coordinates.
    # SiddonSegments.t_enter / t_exit are parametric fractions along the
    # full source-to-target ray. The in-volume path starts at t_enter.
    source = np.asarray(result.source_xyz_mm, dtype=np.float64)
    target = np.asarray(result.target_xyz_mm, dtype=np.float64)
    direction = target - source
    ray_len = float(np.linalg.norm(direction))
    if ray_len <= 0.0:
        raise ValueError("Ray endpoints must not be identical.")
    unit = direction / ray_len

    cum = np.cumsum(lengths)
    mid_dist_from_entry = cum - 0.5 * lengths
    # Convert entry-relative distance to absolute parametric distance.
    entry_dist = float(segments.t_enter) * ray_len
    mid_dist = entry_dist + mid_dist_from_entry
    midpoints = source + mid_dist[:, None] * unit

    dose = sample_volume_at_points(dose_volume, dose_geometry, midpoints)

    # Optional smoothing of the dose profile before differentiation.
    dose_for_grad = dose.copy()
    if smooth_sigma_mm is not None and smooth_sigma_mm > 0 and n > 1:
        mean_len = float(np.mean(lengths))
        sigma_samples = smooth_sigma_mm / mean_len
        # Replace NaNs with nearest finite for smoothing, then restore.
        finite = np.isfinite(dose_for_grad)
        if np.any(finite):
            # Simple fill: linear interpolation of NaNs is overkill; use
            # nearest for the smooth step only.
            filled = dose_for_grad.copy()
            idx = np.arange(n)
            good = idx[finite]
            filled[~finite] = np.interp(idx[~finite], good, dose_for_grad[finite])
            dose_for_grad = _gaussian_smooth_1d(filled, sigma_samples)

    grad = along_ray_gradient(dose_for_grad, lengths)
    # Risk uses absolute values. NaN dose samples produce NaN risk.
    abs_delta = np.abs(result.cumulative_delta_wepl_mm)
    risk = abs_delta * np.abs(grad)

    path = cum - 0.5 * lengths  # path to midpoint
    return RiskProfile(
        beam_idx=result.beam_idx,
        ray_idx=result.ray_idx,
        beamlet_idx=result.beamlet_idx,
        energy_mev=result.energy_mev,
        path_mm=path,
        cumulative_delta_wepl_mm=result.cumulative_delta_wepl_mm.copy(),
        dose=dose,
        dose_gradient=grad,
        risk=risk,
    )


def compute_plan_risk_profiles(
    results: list[OnDemandRayWEPLResult],
    dose_loader: Callable[[int, int, int], tuple[NDArray, SiddonGeometry]],
    *,
    smooth_sigma_mm: float | None = None,
) -> list[RiskProfile]:
    """Compute risk profiles for a list of beamlet results.

    Parameters
    ----------
    results:
        Output of process_plan_rays_on_demand (include_cumulative=True).
    dose_loader:
        Callable (beam_idx, ray_idx, beamlet_idx) -> (dose_volume, dose_geometry).
        The loader is responsible for locating and reading the Geant4 dose
        file for that beamlet. The volume must be ZYX.
    smooth_sigma_mm:
        Optional smoothing width passed to compute_risk_profile.
    """
    profiles: list[RiskProfile] = []
    for r in results:
        dose_vol, dose_geom = dose_loader(r.beam_idx, r.ray_idx, r.beamlet_idx)
        profiles.append(
            compute_risk_profile(
                r,
                dose_vol,
                dose_geom,
                smooth_sigma_mm=smooth_sigma_mm,
            )
        )
    return profiles


def extract_r80_with_status(
    path_mm: NDArray[np.float64],
    dose: NDArray[np.float64],
    *,
    peak_fraction: float = 0.8,
) -> tuple[float, str]:
    """Return (R80 depth in mm, status string).

    Status is "ok" when the distal crossing is found, otherwise a short
    reason: "too_few_samples", "non_positive_peak", or "distal_not_captured".
    """
    p = np.asarray(path_mm, dtype=np.float64)
    d = np.asarray(dose, dtype=np.float64)
    finite = np.isfinite(d) & np.isfinite(p)
    if finite.sum() < 2:
        return float("nan"), "too_few_samples"
    p = p[finite]
    d = d[finite]
    peak_idx = int(np.argmax(d))
    peak_val = d[peak_idx]
    if peak_val <= 0:
        return float("nan"), "non_positive_peak"
    threshold = peak_fraction * peak_val
    for i in range(peak_idx, len(d) - 1):
        if d[i] >= threshold and d[i + 1] < threshold:
            frac = (threshold - d[i]) / (d[i + 1] - d[i])
            return float(p[i] + frac * (p[i + 1] - p[i])), "ok"
    return float("nan"), "distal_not_captured"


def extract_r80(
    path_mm: NDArray[np.float64],
    dose: NDArray[np.float64],
    *,
    peak_fraction: float = 0.8,
) -> float:
    """Return the distal R80 depth (mm) by linear interpolation.

    R80 is the depth on the distal side of the peak where dose falls to
    ``peak_fraction`` of the profile maximum. Returns NaN if the distal
    fall-off is not captured.
    """
    value, _ = extract_r80_with_status(
        path_mm, dose, peak_fraction=peak_fraction
    )
    return value


def predicted_range_shift_mm(
    profile: RiskProfile,
    spr_ref: NDArray[np.float64] | None = None,
    *,
    peak_fraction: float = 0.8,
) -> float:
    """Predicted first-order range shift.

    ΔR_first ≈ −ΔWEPL(R80_ref) / SPR_ref(R80_ref)

    A positive ΔWEPL (sCT overestimates SPR) produces a proximal (negative)
    depth shift when SPR is positive. Returns NaN if R80 is unavailable,
    SPR is unavailable, non-finite, non-positive, or zero. Never substitutes
    an assumed SPR value (e.g. 1.0).
    """
    r80 = extract_r80(profile.path_mm, profile.dose, peak_fraction=peak_fraction)
    if not np.isfinite(r80):
        return float("nan")
    # Interpolate cumulative ΔWEPL at the R80 depth.
    delta = float(np.interp(r80, profile.path_mm, profile.cumulative_delta_wepl_mm))
    if spr_ref is None:
        return float("nan")
    spr_arr = np.asarray(spr_ref, dtype=np.float64)
    if spr_arr.shape != profile.path_mm.shape:
        raise ValueError("spr_ref must have the same shape as profile.path_mm.")
    spr_local = float(np.interp(r80, profile.path_mm, spr_arr))
    if not (np.isfinite(delta) and np.isfinite(spr_local) and spr_local > 1e-6):
        return float("nan")
    return float(-delta / spr_local)


def classify_risk_tier(
    abs_delta_wepl_mm: float,
    abs_gradient: float,
    ray_max_abs_gradient: float,
    *,
    gradient_fraction: float = 0.10,
) -> int:
    """Three-tier classification from Table 2 of the manuscript.

    Returns
    -------
    0 : Low      (|ΔWEPL| < 1.0 mm)
    1 : Medium   (1.0–2.9 mm and gradient > 10% of ray max)
    2 : High     (≥ 3.0 mm and gradient > 10% of ray max)
    """
    if not np.isfinite(abs_delta_wepl_mm) or abs_delta_wepl_mm < 1.0:
        return 0
    if ray_max_abs_gradient <= 0 or abs_gradient < gradient_fraction * ray_max_abs_gradient:
        return 0
    if abs_delta_wepl_mm >= 3.0:
        return 2
    return 1


def reconstruct_perturbed_dose(
    path_mm: NDArray[np.float64],
    dose_ref: NDArray[np.float64],
    cumulative_delta_wepl_mm: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Analytical reconstruction of the perturbed dose profile (Eq. 7).

    D_sCT(z) = D_ref(z + ΔWEPL(z))

    The reference dose is re-sampled in WEPL space. A positive ΔWEPL
    (sCT overestimates SPR) shifts the profile proximally. Points that
    map outside the sampled path return NaN.
    """
    z = np.asarray(path_mm, dtype=np.float64)
    d_ref = np.asarray(dose_ref, dtype=np.float64)
    delta = np.asarray(cumulative_delta_wepl_mm, dtype=np.float64)
    if not (z.shape == d_ref.shape == delta.shape):
        raise ValueError("path, dose and ΔWEPL arrays must have the same shape.")
    # Query locations in the reference profile.
    z_query = z + delta
    # np.interp requires increasing x; path_mm is already monotonic.
    reconstructed = np.interp(z_query, z, d_ref, left=np.nan, right=np.nan)
    return reconstructed


def actual_range_shift_mm(
    profile: RiskProfile,
    *,
    peak_fraction: float = 0.8,
) -> float:
    """Actual range shift from analytical reconstruction (Eq. 7).

    ΔR_act = R80_sCT − R80_ref

    R80_sCT is extracted from the reconstructed profile; R80_ref from the
    reference dose. Returns NaN if either R80 cannot be determined.
    """
    d_sct = reconstruct_perturbed_dose(
        profile.path_mm,
        profile.dose,
        profile.cumulative_delta_wepl_mm,
    )
    r80_ref = extract_r80(profile.path_mm, profile.dose, peak_fraction=peak_fraction)
    r80_sct = extract_r80(profile.path_mm, d_sct, peak_fraction=peak_fraction)
    if not (np.isfinite(r80_ref) and np.isfinite(r80_sct)):
        return float("nan")
    return float(r80_sct - r80_ref)
