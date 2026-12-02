
"""Ray-level CT/sCT WEPL processing for DoseRAD plans."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from synthqa_core.surrogates.siddon import (
    SiddonGeometry,
    SiddonSegments,
    siddon_traverse,
)
from synthqa_core.surrogates.wepl import (
    calculate_wepl,
    calculate_delta_wepl,
    calculate_cumulative_wepl,
    calculate_cumulative_delta_wepl,
)


FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class BeamletReference:
    beamlet_idx: int
    energy_mev: float


@dataclass(frozen=True)
class RayWEPLResult:
    beam_idx: int
    gantry_angle: float
    ray_idx: int
    source_xyz_mm: tuple[float, float, float]
    target_xyz_mm: tuple[float, float, float]

    beamlets: tuple[BeamletReference, ...]

    segments: SiddonSegments

    ct_wepl_mm: float
    sct_wepl_mm: float
    delta_wepl_mm: float

    cumulative_ct_wepl_mm: FloatArray
    cumulative_sct_wepl_mm: FloatArray
    cumulative_delta_wepl_mm: FloatArray

    @property
    def n_segments(self) -> int:
        return self.segments.n_segments

    @property
    def n_beamlets(self) -> int:
        return len(self.beamlets)


def _point_tuple(point, name: str) -> tuple[float, float, float]:
    """Validate and normalize a physical XYZ point."""
    values = np.asarray(point, dtype=np.float64)

    if values.shape != (3,):
        raise ValueError(f"{name} must contain exactly three coordinates.")

    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} contains non-finite coordinates.")

    return tuple(float(v) for v in values)


def _extract_beamlets(ray) -> tuple[BeamletReference, ...]:
    """Extract beamlet identifiers and energies from a parsed plan ray."""
    references = []

    for beamlet in ray.beamlets:
        energy = float(beamlet.energy_mev)

        if not np.isfinite(energy) or energy <= 0:
            raise ValueError(
                f"Invalid energy for beamlet {beamlet.beamlet_idx}: {energy}"
            )

        references.append(
            BeamletReference(
                beamlet_idx=int(beamlet.beamlet_idx),
                energy_mev=energy,
            )
        )

    if not references:
        raise ValueError(
            f"Ray {ray.ray_idx} has no associated beamlets."
        )

    return tuple(references)


def process_plan_rays(
    plan,
    ct_spr: np.ndarray,
    sct_spr: np.ndarray,
    geometry: SiddonGeometry,
    *,
    include_cumulative: bool = True,
) -> list[RayWEPLResult]:
    """Calculate CT/sCT WEPL for every ray in a parsed DoseRAD plan.

    Traversal is performed once per ray. The same Siddon segments are used
    for CT and sCT, and the result is associated with all beamlets on that ray.

    The plan is expected to expose:
        plan.beams
        beam.beam_idx
        beam.gantry_angle
        beam.rays
        ray.ray_idx
        ray.ray_source
        ray.ray_target
        ray.beamlets
        beamlet.beamlet_idx
        beamlet.energy_mev

    Parameters
    ----------
    plan:
        Parsed DoseRADPlan.
    ct_spr, sct_spr:
        Three-dimensional SPR arrays in NumPy ZYX order.
    geometry:
        Shared physical image geometry.
    include_cumulative:
        Whether to retain cumulative WEPL arrays in each result.

    Returns
    -------
    list[RayWEPLResult]
        One result per physical ray, not one result per beamlet.
    """
    ct = np.asarray(ct_spr, dtype=np.float64)
    sct = np.asarray(sct_spr, dtype=np.float64)

    if ct.ndim != 3 or sct.ndim != 3:
        raise ValueError("CT and sCT SPR inputs must be 3-D arrays.")

    if ct.shape != sct.shape:
        raise ValueError("CT and sCT SPR arrays must have identical shapes.")

    if ct.shape != geometry.shape_zyx:
        raise ValueError(
            f"SPR array shape {ct.shape} does not match geometry "
            f"shape {geometry.shape_zyx}."
        )

    if not np.all(np.isfinite(ct)) or not np.all(np.isfinite(sct)):
        raise ValueError("SPR arrays contain non-finite values.")

    results: list[RayWEPLResult] = []

    seen_ray_ids: set[tuple[int, int]] = set()

    for beam in plan.beams:
        beam_idx = int(beam.beam_idx)
        gantry_angle = float(beam.gantry_angle)

        for ray in beam.rays:
            ray_idx = int(ray.ray_idx)
            ray_key = (beam_idx, ray_idx)

            if ray_key in seen_ray_ids:
                raise ValueError(f"Duplicate ray identifier: {ray_key}")

            seen_ray_ids.add(ray_key)

            source = _point_tuple(ray.ray_source, "ray_source")
            target = _point_tuple(ray.ray_target, "ray_target")

            beamlets = _extract_beamlets(ray)

            segments = siddon_traverse(
                source,
                target,
                geometry,
            )

            if segments.n_segments == 0:
                raise ValueError(
                    f"Ray {ray_key} does not intersect the image volume."
                )

            ct_wepl = calculate_wepl(ct, segments)
            sct_wepl = calculate_wepl(sct, segments)
            delta_wepl = calculate_delta_wepl(ct, sct, segments)

            if include_cumulative:
                cumulative_ct = calculate_cumulative_wepl(ct, segments)
                cumulative_sct = calculate_cumulative_wepl(sct, segments)
                cumulative_delta = calculate_cumulative_delta_wepl(
                    ct, sct, segments
                )
            else:
                cumulative_ct = np.empty(0, dtype=np.float64)
                cumulative_sct = np.empty(0, dtype=np.float64)
                cumulative_delta = np.empty(0, dtype=np.float64)

            results.append(
                RayWEPLResult(
                    beam_idx=beam_idx,
                    gantry_angle=gantry_angle,
                    ray_idx=ray_idx,
                    source_xyz_mm=source,
                    target_xyz_mm=target,
                    beamlets=beamlets,
                    segments=segments,
                    ct_wepl_mm=ct_wepl,
                    sct_wepl_mm=sct_wepl,
                    delta_wepl_mm=delta_wepl,
                    cumulative_ct_wepl_mm=cumulative_ct,
                    cumulative_sct_wepl_mm=cumulative_sct,
                    cumulative_delta_wepl_mm=cumulative_delta,
                )
            )

    if not results:
        raise ValueError("The plan contains no rays.")

    return results
