
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from synthqa_core.calibration.doserad_materials import MaterialVolume


FloatArray = NDArray[np.float32]


@dataclass(frozen=True)
class SPRReferenceEntry:
    material_id: int
    material_name: str
    density_g_cm3: float
    dedx_mev_per_mm: float
    spr: float


@dataclass(frozen=True)
class SPRReference:
    schema_version: int
    reference_energy_mev: float
    reference_particle: str
    reference_material: str
    water_dedx_mev_per_mm: float
    geant4_version: str
    physics_configuration: str
    entries: tuple[SPRReferenceEntry, ...]


@dataclass(frozen=True)
class SPRVolume:
    array: FloatArray
    metadata: dict[str, Any]


def load_spr_reference(
    reference_path: str | Path,
    *,
    expected_energy_mev: float = 150.0,
) -> SPRReference:
    """Load and validate a Geant4-generated SPR reference table."""

    path = Path(reference_path)

    if not path.is_file():
        raise FileNotFoundError(f"SPR reference file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as stream:
            data = json.load(stream)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid SPR reference JSON: {path}") from exc

    required_fields = {
        "schema_version",
        "reference_energy_mev",
        "reference_particle",
        "reference_material",
        "water_dedx_mev_per_mm",
        "geant4_version",
        "physics_configuration",
        "entries",
    }

    missing = required_fields.difference(data)
    if missing:
        raise ValueError(
            f"SPR reference is missing required fields: {sorted(missing)}"
        )

    if data["schema_version"] != 1:
        raise ValueError(
            f"Unsupported SPR schema version: {data['schema_version']}"
        )

    energy = float(data["reference_energy_mev"])
    if not math.isclose(
        energy,
        expected_energy_mev,
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        raise ValueError(
            f"SPR reference energy is {energy} MeV; "
            f"expected {expected_energy_mev} MeV."
        )

    if data["reference_particle"].lower() != "proton":
        raise ValueError("SPR reference particle must be 'proton'.")

    if data["reference_material"] != "G4_WATER":
        raise ValueError("SPR reference material must be 'G4_WATER'.")

    water_dedx = float(data["water_dedx_mev_per_mm"])
    if not math.isfinite(water_dedx) or water_dedx <= 0:
        raise ValueError("Water stopping power must be finite and positive.")

    raw_entries = data["entries"]
    if not isinstance(raw_entries, list) or not raw_entries:
        raise ValueError("SPR reference must contain a non-empty entries list.")

    entries: list[SPRReferenceEntry] = []
    seen_keys: set[tuple[int, float]] = set()

    for index, item in enumerate(raw_entries):
        try:
            entry = SPRReferenceEntry(
                material_id=int(item["material_id"]),
                material_name=str(item["material_name"]),
                density_g_cm3=float(item["density_g_cm3"]),
                dedx_mev_per_mm=float(item["dedx_mev_per_mm"]),
                spr=float(item["spr"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid SPR entry at index {index}."
            ) from exc

        values = (
            entry.density_g_cm3,
            entry.dedx_mev_per_mm,
            entry.spr,
        )
        if not all(math.isfinite(value) for value in values):
            raise ValueError(
                f"Non-finite value in SPR entry at index {index}."
            )

        if entry.material_id < 0:
            raise ValueError("Material IDs must be non-negative.")

        if entry.density_g_cm3 <= 0:
            raise ValueError("Material density must be positive.")

        if entry.dedx_mev_per_mm <= 0 or entry.spr <= 0:
            raise ValueError("Stopping power and SPR must be positive.")

        expected_spr = entry.dedx_mev_per_mm / water_dedx
        if not math.isclose(
            entry.spr,
            expected_spr,
            rel_tol=1e-5,
            abs_tol=1e-7,
        ):
            raise ValueError(
                f"Inconsistent SPR for material ID {entry.material_id}, "
                f"density {entry.density_g_cm3}: "
                f"stored={entry.spr}, calculated={expected_spr}."
            )

        # Density is rounded only for duplicate detection. Actual matching
        # against voxel densities uses the explicit tolerance below.
        key = (entry.material_id, round(entry.density_g_cm3, 8))
        if key in seen_keys:
            raise ValueError(
                f"Duplicate material-density entry: {key}"
            )
        seen_keys.add(key)
        entries.append(entry)

    return SPRReference(
        schema_version=1,
        reference_energy_mev=energy,
        reference_particle=str(data["reference_particle"]),
        reference_material=str(data["reference_material"]),
        water_dedx_mev_per_mm=water_dedx,
        geant4_version=str(data["geant4_version"]),
        physics_configuration=str(data["physics_configuration"]),
        entries=tuple(entries),
    )


def build_spr_volume(
    material_volume: MaterialVolume,
    reference: SPRReference,
    *,
    density_tolerance_g_cm3: float = 1e-6,
) -> SPRVolume:
    """
    Construct a voxel-wise SPR volume using material ID and density.

    Every distinct material-density combination in the input volume must
    have exactly one matching reference entry within the specified
    absolute density tolerance.
    """

    if density_tolerance_g_cm3 < 0:
        raise ValueError("Density tolerance cannot be negative.")

    material_ids = np.asarray(material_volume.material_ids)
    densities = np.asarray(material_volume.density_g_cm3)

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

    # Reduce lookup work from one operation per voxel to one per unique pair.
    pairs = np.column_stack(
        (
            material_ids.ravel().astype(np.int64),
            densities.ravel().astype(np.float64),
        )
    )
    unique_pairs = np.unique(pairs, axis=0)

    entries_by_material: dict[int, list[SPRReferenceEntry]] = {}
    for entry in reference.entries:
        entries_by_material.setdefault(entry.material_id, []).append(entry)

    lookup: dict[tuple[int, float], float] = {}
    missing: list[tuple[int, float]] = []

    for material_id_value, density_value in unique_pairs:
        material_id = int(material_id_value)
        density = float(density_value)

        candidates = entries_by_material.get(material_id, [])
        matches = [
            entry
            for entry in candidates
            if abs(entry.density_g_cm3 - density)
            <= density_tolerance_g_cm3
        ]

        if len(matches) == 0:
            missing.append((material_id, density))
            continue

        if len(matches) > 1:
            raise ValueError(
                "Ambiguous SPR reference lookup for "
                f"material ID {material_id}, density {density:.9g} g/cm3."
            )

        lookup[(material_id, density)] = matches[0].spr

    if missing:
        preview = ", ".join(
            f"(ID={material_id}, density={density:.6g})"
            for material_id, density in missing[:10]
        )
        suffix = " ..." if len(missing) > 10 else ""
        raise ValueError(
            f"Missing {len(missing)} material-density SPR reference "
            f"combination(s): {preview}{suffix}"
        )

    output = np.empty(material_ids.shape, dtype=np.float32)

    flat_ids = material_ids.ravel()
    flat_densities = densities.ravel()
    flat_output = output.ravel()

    for material_id_value, density_value in unique_pairs:
        material_id = int(material_id_value)
        density = float(density_value)
        spr = lookup[(material_id, density)]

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

    if not np.all(np.isfinite(output)) or np.any(output <= 0):
        raise RuntimeError("Generated SPR volume contains invalid values.")

    metadata = {
        "reference_energy_mev": reference.reference_energy_mev,
        "reference_particle": reference.reference_particle,
        "reference_material": reference.reference_material,
        "water_dedx_mev_per_mm": reference.water_dedx_mev_per_mm,
        "geant4_version": reference.geant4_version,
        "physics_configuration": reference.physics_configuration,
        "density_tolerance_g_cm3": density_tolerance_g_cm3,
        "n_unique_material_density_pairs": int(len(unique_pairs)),
        "spr_min": float(np.min(output)),
        "spr_max": float(np.max(output)),
        "spr_mean": float(np.mean(output)),
    }

    return SPRVolume(array=output, metadata=metadata)
