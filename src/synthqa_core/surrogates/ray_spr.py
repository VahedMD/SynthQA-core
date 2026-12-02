"""On-demand HU-to-SPR calculations for Siddon ray segments.

Only voxels intersected by the supplied ray are sampled. No full-volume
material, density, or SPR arrays are constructed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
from numpy.typing import NDArray

from synthqa_core.calibration.doserad_materials import (
    DoseRADMaterial,
    assign_material_ids,
    calculate_voxel_densities,
    quantize_doserad_density,
)
from synthqa_core.calibration.stopping_power import calculate_spr
from synthqa_core.surrogates.siddon import SiddonSegments


@dataclass(frozen=True)
class SPRCacheStats:
    hits: int
    misses: int
    entries: int


class SPRCache:
    """In-memory cache for SPR values keyed by material, density bin and energy.

    The cache is intended to be shared across rays and beamlets for one
    patient/QA run. Material definitions and correction settings are assumed
    fixed for the lifetime of the cache.
    """

    def __init__(
        self,
        *,
        density_bin_width_g_cm3: float = 0.001,
        water_mean_excitation_energy_ev: float = 78.0,
        water_density_g_cm3: float = 1.0,
        density_effect_correction: float = 0.0,
        water_density_effect_correction: float = 0.0,
    ) -> None:
        if not np.isfinite(density_bin_width_g_cm3) or density_bin_width_g_cm3 <= 0:
            raise ValueError("Density bin width must be finite and positive.")
        settings = {
            "water_mean_excitation_energy_ev": water_mean_excitation_energy_ev,
            "water_density_g_cm3": water_density_g_cm3,
            "density_effect_correction": density_effect_correction,
            "water_density_effect_correction": water_density_effect_correction,
        }
        for name, value in settings.items():
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if water_mean_excitation_energy_ev <= 0 or water_density_g_cm3 <= 0:
            raise ValueError("Water I-value and density must be positive.")
        if density_effect_correction < 0 or water_density_effect_correction < 0:
            raise ValueError("Density-effect corrections must be non-negative.")
        self.density_bin_width_g_cm3 = float(density_bin_width_g_cm3)
        self.water_mean_excitation_energy_ev = float(water_mean_excitation_energy_ev)
        self.water_density_g_cm3 = float(water_density_g_cm3)
        self.density_effect_correction = float(density_effect_correction)
        self.water_density_effect_correction = float(water_density_effect_correction)
        self._values: dict[tuple[int, int, float], float] = {}
        self.hits = 0
        self.misses = 0

    def get(
        self,
        material: DoseRADMaterial,
        density_g_cm3: float,
        kinetic_energy_mev: float,
    ) -> float:
        density = float(density_g_cm3)
        energy = float(kinetic_energy_mev)
        if not np.isfinite(density) or density <= 0:
            raise ValueError("Density must be finite and positive.")
        if not np.isfinite(energy) or energy <= 0:
            raise ValueError("Kinetic energy must be finite and positive.")

        # Quantized densities are bin midpoints. Integer bin index avoids
        # fragile floating-point equality in dictionary keys.
        density_bin = int(np.floor(density / self.density_bin_width_g_cm3))
        key = (int(material.material_id), density_bin, energy)
        if key in self._values:
            self.hits += 1
            return self._values[key]

        self.misses += 1
        spr = calculate_spr(
            material=material,
            density_g_cm3=density,
            kinetic_energy_mev=energy,
            water_mean_excitation_energy_ev=self.water_mean_excitation_energy_ev,
            water_density_g_cm3=self.water_density_g_cm3,
            density_effect_correction=self.density_effect_correction,
            water_density_effect_correction=self.water_density_effect_correction,
        )
        self._values[key] = float(spr)
        return float(spr)

    @property
    def stats(self) -> SPRCacheStats:
        return SPRCacheStats(
            hits=self.hits,
            misses=self.misses,
            entries=len(self._values),
        )

    def clear(self) -> None:
        self._values.clear()
        self.hits = 0
        self.misses = 0


@dataclass(frozen=True)
class RayMaterialSamples:
    """Energy-independent material/density samples for one ray."""

    hu_values: NDArray[np.float64]
    material_ids: NDArray[np.uint16]
    raw_density_g_cm3: NDArray[np.float64]
    density_g_cm3: NDArray[np.float64]


@dataclass(frozen=True)
class RaySPRResult:
    """SPR-related values sampled only at voxels traversed by one ray."""

    hu_values: NDArray[np.float64]
    material_ids: NDArray[np.uint16]
    raw_density_g_cm3: NDArray[np.float64]
    density_g_cm3: NDArray[np.float64]
    spr: NDArray[np.float64]
    kinetic_energy_mev: float

    @property
    def n_segments(self) -> int:
        return int(self.spr.size)


def _material_lookup(
    materials: list[DoseRADMaterial],
) -> dict[int, DoseRADMaterial]:
    lookup = {int(m.material_id): m for m in materials}
    if len(lookup) != len(materials):
        raise ValueError("Duplicate material IDs found.")
    if not lookup:
        raise ValueError("No DoseRAD material definitions provided.")
    return lookup


def prepare_ray_material_samples(
    hu_volume: NDArray,
    segments: SiddonSegments,
    materials: list[DoseRADMaterial],
) -> RayMaterialSamples:
    """Sample HU and calculate material/density once for a physical ray."""
    hu = np.asarray(hu_volume)
    if hu.ndim != 3:
        raise ValueError("HU input must be a 3-D ZYX volume.")
    if not np.issubdtype(hu.dtype, np.number):
        raise TypeError("HU input must be numeric.")
    if segments.indices_zyx.ndim != 2 or segments.indices_zyx.shape[1] != 3:
        raise ValueError("Segment indices must have shape (N, 3) in ZYX order.")
    if segments.lengths_mm.ndim != 1 or len(segments.lengths_mm) != len(segments.indices_zyx):
        raise ValueError("Segment indices and lengths must have matching dimensions.")
    if segments.n_segments and (
        not np.all(np.isfinite(segments.lengths_mm))
        or np.any(segments.lengths_mm <= 0)
    ):
        raise ValueError("Segment lengths must be finite and positive.")
    if segments.n_segments == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.uint16)
        return RayMaterialSamples(empty_f, empty_i, empty_f, empty_f)

    indices = segments.indices_zyx
    if np.any(indices < 0) or np.any(indices >= np.asarray(hu.shape)):
        raise IndexError("At least one ray segment index lies outside the HU volume.")

    sampled_hu = np.asarray(hu[indices[:, 0], indices[:, 1], indices[:, 2]], dtype=np.float64)
    if not np.all(np.isfinite(sampled_hu)):
        raise ValueError("HU values along the ray contain non-finite values.")

    compact_hu = sampled_hu.reshape(1, 1, -1)
    raw_density = calculate_voxel_densities(compact_hu).reshape(-1).astype(np.float64)
    ids = assign_material_ids(compact_hu, materials).reshape(-1)
    density = quantize_doserad_density(
        raw_density.reshape(1, 1, -1)
    ).reshape(-1).astype(np.float64)

    return RayMaterialSamples(
        hu_values=sampled_hu,
        material_ids=ids.astype(np.uint16, copy=False),
        raw_density_g_cm3=raw_density,
        density_g_cm3=density,
    )


def calculate_spr_from_ray_samples(
    samples: RayMaterialSamples,
    materials: list[DoseRADMaterial],
    kinetic_energy_mev: float,
    *,
    cache: SPRCache | None = None,
    material_lookup: Mapping[int, DoseRADMaterial] | None = None,
) -> RaySPRResult:
    """Evaluate energy-dependent SPR from previously prepared ray samples.

    Parameters
    ----------
    material_lookup:
        Optional pre-built ``{material_id: DoseRADMaterial}`` mapping. When
        supplied (recommended for plan-level processing), avoids rebuilding the
        dictionary on every beamlet call.
    """
    lookup = (
        dict(material_lookup)
        if material_lookup is not None
        else _material_lookup(materials)
    )
    spr_cache = cache if cache is not None else SPRCache()
    energy = float(kinetic_energy_mev)
    if not np.isfinite(energy) or energy <= 0:
        raise ValueError("Kinetic energy must be finite and positive.")

    ids = samples.material_ids
    density = samples.density_g_cm3
    n = len(ids)
    spr_values = np.empty(n, dtype=np.float64)

    if n == 0:
        return RaySPRResult(
            hu_values=samples.hu_values,
            material_ids=samples.material_ids,
            raw_density_g_cm3=samples.raw_density_g_cm3,
            density_g_cm3=samples.density_g_cm3,
            spr=spr_values,
            kinetic_energy_mev=energy,
        )

    # Group segments by (material_id, density) with a single lexsort + run
    # length scan instead of nested np.unique / flatnonzero calls.
    order = np.lexsort((density, ids))
    ids_sorted = ids[order]
    dens_sorted = density[order]

    # Boundaries of unique (material_id, density) runs
    if n == 1:
        change = np.array([True], dtype=bool)
    else:
        change = np.empty(n, dtype=bool)
        change[0] = True
        change[1:] = (ids_sorted[1:] != ids_sorted[:-1]) | (
            dens_sorted[1:] != dens_sorted[:-1]
        )
    run_starts = np.flatnonzero(change)
    run_ends = np.empty_like(run_starts)
    run_ends[:-1] = run_starts[1:]
    run_ends[-1] = n

    for start, end in zip(run_starts, run_ends):
        material_id = int(ids_sorted[start])
        density_value = float(dens_sorted[start])
        material = lookup.get(material_id)
        if material is None:
            raise ValueError(f"Missing material definition for ID {material_id}.")
        spr = spr_cache.get(material, density_value, energy)
        spr_values[order[start:end]] = spr

    if not np.all(np.isfinite(spr_values)) or np.any(spr_values <= 0):
        raise ValueError("Calculated ray SPR contains non-finite or non-positive values.")

    return RaySPRResult(
        hu_values=samples.hu_values,
        material_ids=samples.material_ids,
        raw_density_g_cm3=samples.raw_density_g_cm3,
        density_g_cm3=samples.density_g_cm3,
        spr=spr_values,
        kinetic_energy_mev=energy,
    )


def calculate_ray_spr(
    hu_volume: NDArray,
    segments: SiddonSegments,
    materials: list[DoseRADMaterial],
    kinetic_energy_mev: float,
    *,
    cache: SPRCache | None = None,
    material_lookup: Mapping[int, DoseRADMaterial] | None = None,
) -> RaySPRResult:
    """Calculate SPR only for voxels intersected by ``segments``."""
    samples = prepare_ray_material_samples(hu_volume, segments, materials)
    return calculate_spr_from_ray_samples(
        samples,
        materials,
        kinetic_energy_mev,
        cache=cache,
        material_lookup=material_lookup,
    )
