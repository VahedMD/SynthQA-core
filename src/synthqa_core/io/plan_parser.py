
"""Parser for DoseRAD2026 proton treatment-plan JSON files."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class Beamlet:
    beamlet_idx: int
    energy_mev: float


@dataclass(frozen=True)
class Ray:
    ray_idx: int
    ray_source: tuple[float, float, float]
    ray_target: tuple[float, float, float]
    beamlets: tuple[Beamlet, ...]


@dataclass(frozen=True)
class Beam:
    beam_idx: int
    gantry_angle: float
    rays: tuple[Ray, ...]


@dataclass(frozen=True)
class DoseRADPlan:
    iso_center: tuple[float, float, float]
    beams: tuple[Beam, ...]

    def iter_beamlets(self):
        """Yield (beam, ray, beamlet) while preserving hierarchy."""
        for beam in self.beams:
            for ray in beam.rays:
                for beamlet in ray.beamlets:
                    yield beam, ray, beamlet

    def get_beamlet(
        self,
        beam_idx: int,
        ray_idx: int,
        beamlet_idx: int,
    ) -> Beamlet:
        for beam, ray, beamlet in self.iter_beamlets():
            if (
                beam.beam_idx == beam_idx
                and ray.ray_idx == ray_idx
                and beamlet.beamlet_idx == beamlet_idx
            ):
                return beamlet

        raise KeyError(
            f"Beamlet not found: B{beam_idx}_R{ray_idx}_L{beamlet_idx}"
        )

    @staticmethod
    def dose_filename(
        beam_idx: int,
        ray_idx: int,
        beamlet_idx: int,
    ) -> str:
        return f"Dose_B{beam_idx}_R{ray_idx}_L{beamlet_idx}.mha"


def _vector3(value: Any, field: str) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{field} must contain exactly 3 coordinates.")

    result = tuple(float(v) for v in value)

    if not all(math.isfinite(v) for v in result):
        raise ValueError(f"{field} contains non-finite coordinates.")

    return result


def _nonnegative_index(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer.")
    return value


def parse_doserad_plan(
    source: str | Path | Mapping[str, Any],
) -> DoseRADPlan:
    """
    Parse a DoseRAD2026 proton plan.

    Parameters
    ----------
    source:
        JSON file path or an already-loaded mapping.

    Returns
    -------
    DoseRADPlan
        Immutable plan hierarchy.
    """
    if isinstance(source, Mapping):
        data = source
    else:
        with Path(source).open("r", encoding="utf-8") as f:
            data = json.load(f)

    if not isinstance(data, Mapping):
        raise ValueError("Plan root must be a JSON object.")

    iso_center = _vector3(data.get("iso_center"), "iso_center")
    raw_beams = data.get("beams")

    if not isinstance(raw_beams, list) or not raw_beams:
        raise ValueError("'beams' must be a non-empty list.")

    beams = []
    seen_beams = set()

    for bi, raw_beam in enumerate(raw_beams):
        if not isinstance(raw_beam, Mapping):
            raise ValueError(f"beams[{bi}] must be an object.")

        beam_idx = _nonnegative_index(
            raw_beam.get("beam_idx"), f"beams[{bi}].beam_idx"
        )

        if beam_idx in seen_beams:
            raise ValueError(f"Duplicate beam_idx: {beam_idx}")
        seen_beams.add(beam_idx)

        gantry_angle = float(raw_beam["gantry_angle"])
        if not math.isfinite(gantry_angle):
            raise ValueError(f"Invalid gantry angle for beam {beam_idx}.")

        raw_rays = raw_beam.get("rays")
        if not isinstance(raw_rays, list) or not raw_rays:
            raise ValueError(f"Beam {beam_idx} has no rays.")

        rays = []
        seen_rays = set()

        for ri, raw_ray in enumerate(raw_rays):
            if not isinstance(raw_ray, Mapping):
                raise ValueError(
                    f"beams[{bi}].rays[{ri}] must be an object."
                )

            ray_idx = _nonnegative_index(
                raw_ray.get("ray_idx"),
                f"beam {beam_idx}, ray index",
            )

            if ray_idx in seen_rays:
                raise ValueError(
                    f"Duplicate ray_idx {ray_idx} in beam {beam_idx}."
                )
            seen_rays.add(ray_idx)

            ray_source = _vector3(
                raw_ray.get("ray_source"),
                f"beam {beam_idx}, ray {ray_idx}, ray_source",
            )
            ray_target = _vector3(
                raw_ray.get("ray_target"),
                f"beam {beam_idx}, ray {ray_idx}, ray_target",
            )

            raw_beamlets = raw_ray.get("beamlets")
            if not isinstance(raw_beamlets, list) or not raw_beamlets:
                raise ValueError(
                    f"Beam {beam_idx}, ray {ray_idx} has no beamlets."
                )

            beamlets = []
            seen_beamlets = set()

            for li, raw_beamlet in enumerate(raw_beamlets):
                beamlet_idx = _nonnegative_index(
                    raw_beamlet.get("beamlet_idx"),
                    f"beam {beam_idx}, ray {ray_idx}, beamlet index",
                )

                if beamlet_idx in seen_beamlets:
                    raise ValueError(
                        f"Duplicate beamlet_idx {beamlet_idx} "
                        f"in beam {beam_idx}, ray {ray_idx}."
                    )
                seen_beamlets.add(beamlet_idx)

                energy = float(raw_beamlet["energy"])
                if not math.isfinite(energy) or energy <= 0:
                    raise ValueError(
                        f"Invalid energy for B{beam_idx}_R{ray_idx}_L{beamlet_idx}."
                    )

                beamlets.append(
                    Beamlet(
                        beamlet_idx=beamlet_idx,
                        energy_mev=energy,
                    )
                )

            rays.append(
                Ray(
                    ray_idx=ray_idx,
                    ray_source=ray_source,
                    ray_target=ray_target,
                    beamlets=tuple(beamlets),
                )
            )

        beams.append(
            Beam(
                beam_idx=beam_idx,
                gantry_angle=gantry_angle,
                rays=tuple(rays),
            )
        )

    return DoseRADPlan(
        iso_center=iso_center,
        beams=tuple(beams),
    )


def validate_doserad_layout(
    plan: DoseRADPlan,
    expected_beams: int = 36,
    expected_rays_per_beam: int = 15,
    expected_beamlets_per_ray: int = 2,
) -> None:
    """Validate the layout observed in 1ABB006.json."""
    if len(plan.beams) != expected_beams:
        raise ValueError(
            f"Expected {expected_beams} beams; found {len(plan.beams)}."
        )

    for beam in plan.beams:
        if len(beam.rays) != expected_rays_per_beam:
            raise ValueError(
                f"Beam {beam.beam_idx}: expected "
                f"{expected_rays_per_beam} rays; found {len(beam.rays)}."
            )

        for ray in beam.rays:
            if len(ray.beamlets) != expected_beamlets_per_ray:
                raise ValueError(
                    f"B{beam.beam_idx}_R{ray.ray_idx}: expected "
                    f"{expected_beamlets_per_ray} beamlets; "
                    f"found {len(ray.beamlets)}."
                )
