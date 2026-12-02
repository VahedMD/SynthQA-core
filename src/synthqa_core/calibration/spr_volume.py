
from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from synthqa_core.calibration.doserad_materials import (
    DoseRADMaterial,
    MaterialVolume,
)
from synthqa_core.calibration.spr import SPRVolume
from synthqa_core.calibration.stopping_power import calculate_spr


def build_calculated_spr_volume(
    material_volume: MaterialVolume,
    materials: Iterable[DoseRADMaterial],
    *,
    kinetic_energy_mev: float = 150.0,
    water_mean_excitation_energy_ev: float = 78.0,
    water_density_g_cm3: float = 1.0,
    density_effect_correction: float = 0.0,
    water_density_effect_correction: float = 0.0,
) -> SPRVolume:
    """
    Build a voxel-wise SPR volume using the Python Bethe-Bloch model.

    Stopping power is evaluated once per unique material-density pair.
    The resulting SPR is then assigned to every voxel in that pair.

    Density-effect corrections are scalar model inputs in this version.
    They are not inferred from HU or density.
    """

    material_ids = np.asarray(material_volume.material_ids)
    densities = np.asarray(material_volume.density_g_cm3)

    if material_ids.ndim != 3 or densities.ndim != 3:
        raise ValueError("Material and density volumes must be 3D arrays.")

    if material_ids.shape != densities.shape:
        raise ValueError(
            "Material ID and density arrays must have identical shapes."
        )

    if material_ids.size == 0:
        raise ValueError("Cannot build an SPR volume from empty arrays.")

    if not np.issubdtype(material_ids.dtype, np.integer):
        raise TypeError("Material IDs must have an integer data type.")

    if not np.all(np.isfinite(densities)):
        raise ValueError("Density volume contains non-finite values.")

    if np.any(densities <= 0):
        raise ValueError("Density volume contains non-positive values.")

    unassigned_count = int(
        material_volume.metadata.get("unassigned_voxel_count", 0)
    )
    if unassigned_count:
        raise ValueError(
            f"Material volume contains {unassigned_count} unassigned voxels."
        )

    material_lookup: dict[int, DoseRADMaterial] = {}

    for material in materials:
        material_id = int(material.material_id)

        if material_id in material_lookup:
            raise ValueError(
                f"Duplicate material definition for ID {material_id}."
            )

        material_lookup[material_id] = material

    unique_ids = np.unique(material_ids)

    missing_ids = [
        int(material_id)
        for material_id in unique_ids
        if int(material_id) not in material_lookup
    ]

    if missing_ids:
        raise ValueError(
            f"Missing material definitions for IDs: {missing_ids[:20]}"
        )

    # Use float64 for pair extraction and lookup calculations.
    pairs = np.column_stack(
        (
            material_ids.ravel().astype(np.int64),
            densities.ravel().astype(np.float64),
        )
    )
    unique_pairs = np.unique(pairs, axis=0)

    spr_lookup: dict[tuple[int, float], float] = {}

    for material_id_value, density_value in unique_pairs:
        material_id = int(material_id_value)
        density = float(density_value)
        material = material_lookup[material_id]

        spr = calculate_spr(
            material=material,
            density_g_cm3=density,
            kinetic_energy_mev=kinetic_energy_mev,
            water_mean_excitation_energy_ev=(
                water_mean_excitation_energy_ev
            ),
            water_density_g_cm3=water_density_g_cm3,
            density_effect_correction=density_effect_correction,
            water_density_effect_correction=(
                water_density_effect_correction
            ),
        )

        spr_lookup[(material_id, density)] = float(spr)

    output = np.empty(material_ids.shape, dtype=np.float32)

    flat_ids = material_ids.ravel()
    flat_densities = densities.ravel()
    flat_output = output.ravel()

    for (material_id, density), spr in spr_lookup.items():
        mask = (
            (flat_ids == material_id)
            & np.isclose(
                flat_densities,
                density,
                rtol=0.0,
                atol=1e-12,
            )
        )
        flat_output[mask] = spr

    if not np.all(np.isfinite(output)):
        raise RuntimeError("Calculated SPR volume contains non-finite values.")

    if np.any(output <= 0):
        raise RuntimeError("Calculated SPR volume contains non-positive values.")

    metadata: dict[str, Any] = {
        "calculation_model": "Bethe-Bloch_electronic_collision",
        "calculation_status": "uncalibrated_physics_baseline",
        "reference_energy_mev": float(kinetic_energy_mev),
        "reference_particle": "proton",
        "reference_material": "liquid_water",
        "water_mean_excitation_energy_ev": float(
            water_mean_excitation_energy_ev
        ),
        "water_density_g_cm3": float(water_density_g_cm3),
        "density_effect_correction": float(density_effect_correction),
        "water_density_effect_correction": float(
            water_density_effect_correction
        ),
        "shell_correction_included": False,
        "nuclear_stopping_included": False,
        "density_effect_model": (
            "explicit_scalar_input; zero by default"
        ),
        "n_unique_material_density_pairs": int(len(unique_pairs)),
        "n_materials_present": int(len(unique_ids)),
        "spr_min": float(np.min(output)),
        "spr_max": float(np.max(output)),
        "spr_mean": float(np.mean(output)),
        "spr_std": float(np.std(output)),
        "voxel_count": int(output.size),
    }

    return SPRVolume(
        array=output,
        metadata=metadata,
    )
