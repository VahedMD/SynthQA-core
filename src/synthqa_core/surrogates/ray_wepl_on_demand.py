"""Plan-level ray WEPL processing using on-demand SPR calculation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from synthqa_core.calibration.doserad_materials import DoseRADMaterial
from synthqa_core.surrogates.ray_spr import (
    SPRCache,
    _material_lookup,
    prepare_ray_material_samples,
    calculate_spr_from_ray_samples,
)
from synthqa_core.surrogates.ray_wepl import _point_tuple
from synthqa_core.surrogates.siddon import SiddonGeometry, SiddonSegments, siddon_traverse


@dataclass(frozen=True)
class OnDemandRayWEPLResult:
    beam_idx: int
    gantry_angle: float
    ray_idx: int
    beamlet_idx: int
    energy_mev: float
    source_xyz_mm: tuple[float, float, float]
    target_xyz_mm: tuple[float, float, float]
    segments: SiddonSegments
    ct_wepl_mm: float
    sct_wepl_mm: float
    delta_wepl_mm: float
    cumulative_ct_wepl_mm: NDArray[np.float64]
    cumulative_sct_wepl_mm: NDArray[np.float64]
    cumulative_delta_wepl_mm: NDArray[np.float64]
    ct_spr: NDArray[np.float64]
    sct_spr: NDArray[np.float64]

    @property
    def n_segments(self) -> int:
        return self.segments.n_segments


def process_plan_rays_on_demand(
    plan,
    ct_hu: np.ndarray,
    sct_hu: np.ndarray,
    geometry: SiddonGeometry,
    materials: list[DoseRADMaterial],
    *,
    cache: SPRCache | None = None,
    include_cumulative: bool = True,
    include_spr_samples: bool = True,
    beamlet_keys: set[tuple[int, int, int]] | None = None,
) -> list[OnDemandRayWEPLResult]:
    """Calculate ray/beamlet WEPL directly from CT and sCT HU volumes.

    Geometry is traversed once per physical ray. HU sampling and material/
    density processing are limited to intersected voxels. SPR is evaluated
    at each beamlet's specified fixed reference energy.

    Parameters
    ----------
    include_cumulative:
        If True, store cumulative WEPL profiles along each ray. Set False to
        reduce memory when only scalar WEPL / ΔWEPL are required.
    include_spr_samples:
        If True, retain per-segment CT/sCT SPR arrays on each result. Set
        False for a compact storage mode (SPR is still computed for WEPL
        integration, then discarded).
    beamlet_keys:
        Optional set of ``(beam_idx, ray_idx, beamlet_idx)`` identifiers.
        When supplied, only these beamlets receive energy-dependent SPR/WEPL
        calculations; rays without selected beamlets are skipped.
    """
    ct = np.asarray(ct_hu)
    sct = np.asarray(sct_hu)
    if ct.ndim != 3 or sct.ndim != 3:
        raise ValueError("CT and sCT HU inputs must be 3-D ZYX arrays.")
    if ct.shape != sct.shape:
        raise ValueError("CT and sCT HU arrays must have identical shapes.")
    if ct.shape != geometry.shape_zyx:
        raise ValueError(
            f"HU array shape {ct.shape} does not match geometry {geometry.shape_zyx}."
        )
    if not np.issubdtype(ct.dtype, np.number) or not np.issubdtype(sct.dtype, np.number):
        raise TypeError("CT and sCT HU arrays must be numeric.")

    requested_keys = None
    if beamlet_keys is not None:
        requested_keys = {
            (int(b), int(r), int(l)) for b, r, l in beamlet_keys
        }
        if any(min(key) < 0 for key in requested_keys):
            raise ValueError("beamlet_keys must contain non-negative indices.")

    shared_cache = cache if cache is not None else SPRCache()
    # Build material lookup once per patient/QA evaluation.
    material_lookup = _material_lookup(materials)
    results: list[OnDemandRayWEPLResult] = []
    seen: set[tuple[int, int, int]] = set()
    empty_f64 = np.empty(0, dtype=np.float64)

    for beam in plan.beams:
        beam_idx = int(beam.beam_idx)
        gantry = float(beam.gantry_angle)
        for ray in beam.rays:
            ray_idx = int(ray.ray_idx)
            source = _point_tuple(ray.ray_source, "ray_source")
            target = _point_tuple(ray.ray_target, "ray_target")
            segments = siddon_traverse(source, target, geometry)
            if segments.n_segments == 0:
                raise ValueError(
                    f"Ray {(beam_idx, ray_idx)} does not intersect the image volume."
                )

            selected_beamlets = []
            for beamlet in ray.beamlets:
                beamlet_idx = int(beamlet.beamlet_idx)
                key = (beam_idx, ray_idx, beamlet_idx)
                if key in seen:
                    raise ValueError(f"Duplicate beamlet identifier: {key}")
                seen.add(key)
                if requested_keys is None or key in requested_keys:
                    selected_beamlets.append(beamlet)

            if not selected_beamlets:
                continue

            # HU sampling, material assignment and density quantization are
            # energy-independent: perform them once per selected physical ray.
            ct_samples = prepare_ray_material_samples(ct, segments, materials)
            sct_samples = prepare_ray_material_samples(sct, segments, materials)
            # Segment lengths are identical for all beamlets on this ray.
            lengths = np.asarray(segments.lengths_mm, dtype=np.float64)

            for beamlet in selected_beamlets:
                beamlet_idx = int(beamlet.beamlet_idx)
                energy = float(beamlet.energy_mev)

                ct_ray = calculate_spr_from_ray_samples(
                    ct_samples,
                    materials,
                    energy,
                    cache=shared_cache,
                    material_lookup=material_lookup,
                )
                sct_ray = calculate_spr_from_ray_samples(
                    sct_samples,
                    materials,
                    energy,
                    cache=shared_cache,
                    material_lookup=material_lookup,
                )
                ct_contrib = ct_ray.spr * lengths
                sct_contrib = sct_ray.spr * lengths
                delta_contrib = (sct_ray.spr - ct_ray.spr) * lengths

                ct_wepl = float(np.sum(ct_contrib, dtype=np.float64))
                sct_wepl = float(np.sum(sct_contrib, dtype=np.float64))
                delta_wepl = float(np.sum(delta_contrib, dtype=np.float64))

                if include_cumulative:
                    cumulative_ct = np.cumsum(ct_contrib, dtype=np.float64)
                    cumulative_sct = np.cumsum(sct_contrib, dtype=np.float64)
                    cumulative_delta = np.cumsum(delta_contrib, dtype=np.float64)
                else:
                    cumulative_ct = empty_f64
                    cumulative_sct = empty_f64
                    cumulative_delta = empty_f64

                if include_spr_samples:
                    ct_spr = ct_ray.spr
                    sct_spr = sct_ray.spr
                else:
                    ct_spr = empty_f64
                    sct_spr = empty_f64

                results.append(OnDemandRayWEPLResult(
                    beam_idx=beam_idx,
                    gantry_angle=gantry,
                    ray_idx=ray_idx,
                    beamlet_idx=beamlet_idx,
                    energy_mev=energy,
                    source_xyz_mm=source,
                    target_xyz_mm=target,
                    segments=segments,
                    ct_wepl_mm=ct_wepl,
                    sct_wepl_mm=sct_wepl,
                    delta_wepl_mm=delta_wepl,
                    cumulative_ct_wepl_mm=cumulative_ct,
                    cumulative_sct_wepl_mm=cumulative_sct,
                    cumulative_delta_wepl_mm=cumulative_delta,
                    ct_spr=ct_spr,
                    sct_spr=sct_spr,
                ))
    if requested_keys is not None:
        missing = requested_keys - seen
        if missing:
            raise ValueError(
                f"Requested beamlet keys are absent from the plan: {sorted(missing)[:8]}"
            )
    if not results:
        raise ValueError("The plan contains no selected beamlets.")
    return results
