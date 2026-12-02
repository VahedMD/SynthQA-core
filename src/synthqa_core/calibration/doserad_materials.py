from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import json

import numpy as np
from numpy.typing import NDArray

from synthqa_core.calibration.hu_to_density import hu_to_density


# DoseRAD2026 density quantization interval.
DOSERAD_DENSITY_BIN_WIDTH_G_CM3 = 0.001

# HU range supported by the DoseRAD2026 density calibration.
DOSERAD_HU_MIN = -1024.0
DOSERAD_HU_MAX = 4000.0

# Above this threshold, retain the cortical-bone composition and I-value
# represented by the HU1600to1620 material.
HIGH_HU_THRESHOLD = 1620.0
HIGH_HU_MAX = 4000.0
HIGH_HU_TEMPLATE_NAME = "HU1600to1620"
HIGH_HU_REFERENCE_NAME = "HU4000to4000"

# Reserved material ID used only when incomplete coverage is explicitly
# permitted. It must not collide with a valid material ID.
UNASSIGNED_MATERIAL_ID = np.iinfo(np.uint16).max

# Tolerances for validating the source elemental composition and the
# equivalence of the high-HU template/reference compositions.
FRACTION_SUM_MATCH_ATOL = 1e-8
FRACTION_SUM_NORMALIZATION_ATOL = 1e-3
HIGH_HU_FRACTION_ATOL = 1e-8
HIGH_HU_I_VALUE_ATOL_EV = 1e-4


@dataclass(frozen=True)
class DoseRADMaterial:
    """Material definition extracted from the DoseRAD2026 reference."""

    material_id: int
    name: str
    hu_min: float
    hu_max: float
    nominal_density_g_cm3: float
    elemental_mass_fractions: dict[str, float]
    mean_excitation_energy_eV: float
    source_variable: str


@dataclass(frozen=True)
class MaterialVolume:
    """Voxel-wise material assignment and density information.

    Arrays use NumPy ZYX ordering.

    Attributes
    ----------
    material_ids:
        Material ID assigned to each voxel.
    density_g_cm3:
        DoseRAD-quantized density in g/cm3.
    metadata:
        Information about material assignment and density calculation.
    raw_density_g_cm3:
        Unquantized density calculated from the HU calibration curve.
    """

    material_ids: NDArray[np.uint16]
    density_g_cm3: NDArray[np.float32]
    metadata: dict[str, Any]
    raw_density_g_cm3: NDArray[np.float32] | None = None


def _validate_material(
    item: dict[str, Any],
    index: int,
) -> DoseRADMaterial:
    """Validate and construct one DoseRAD material definition."""

    required_fields = {
        "material_id",
        "name",
        "hu_min",
        "hu_max",
        "nominal_density_g_cm3",
        "declared_element_count",
        "elemental_mass_fractions",
        "fraction_sum",
        "mean_excitation_energy_eV",
        "source_variable",
    }

    missing = required_fields.difference(item)
    if missing:
        raise ValueError(
            f"Material at index {index} is missing fields: "
            f"{sorted(missing)}"
        )

    name = str(item["name"])
    material_id = int(item["material_id"])

    if material_id < 0 or material_id >= UNASSIGNED_MATERIAL_ID:
        raise ValueError(f"Invalid material ID for {name}: {material_id}")

    hu_min = float(item["hu_min"])
    hu_max = float(item["hu_max"])

    if not np.isfinite(hu_min) or not np.isfinite(hu_max):
        raise ValueError(f"Invalid HU interval for {name}.")
    if hu_min > hu_max:
        raise ValueError(
            f"Invalid HU interval for {name}: "
            f"hu_min={hu_min}, hu_max={hu_max}"
        )

    nominal_density = float(item["nominal_density_g_cm3"])
    if not np.isfinite(nominal_density) or nominal_density <= 0.0:
        raise ValueError(f"Invalid nominal density for {name}.")

    mean_excitation_energy = float(item["mean_excitation_energy_eV"])
    if (
        not np.isfinite(mean_excitation_energy)
        or mean_excitation_energy <= 0.0
    ):
        raise ValueError(f"Invalid mean excitation energy for {name}.")

    raw_fractions = item["elemental_mass_fractions"]
    if not isinstance(raw_fractions, dict) or not raw_fractions:
        raise ValueError(f"Missing elemental mass fractions for {name}.")

    fractions: dict[str, float] = {}
    for element, value in raw_fractions.items():
        element = str(element)
        fraction = float(value)

        if not element:
            raise ValueError(f"Invalid element symbol for {name}.")
        if not np.isfinite(fraction) or fraction < 0.0:
            raise ValueError(
                f"Invalid elemental mass fraction for {name}: "
                f"{element}={fraction}"
            )

        fractions[element] = fraction

    declared_element_count = int(item["declared_element_count"])
    if declared_element_count != len(fractions):
        raise ValueError(
            f"Element count mismatch for {name}: "
            f"declared={declared_element_count}, "
            f"actual={len(fractions)}"
        )

    calculated_fraction_sum = float(sum(fractions.values()))
    declared_fraction_sum = float(item["fraction_sum"])

    if (
        not np.isfinite(declared_fraction_sum)
        or declared_fraction_sum <= 0.0
    ):
        raise ValueError(f"Invalid declared fraction_sum for {name}.")

    if not np.isclose(
        calculated_fraction_sum,
        declared_fraction_sum,
        rtol=0.0,
        atol=FRACTION_SUM_MATCH_ATOL,
    ):
        raise ValueError(
            f"Elemental fraction sum mismatch for {name}: "
            f"calculated={calculated_fraction_sum:.12f}, "
            f"declared={declared_fraction_sum:.12f}"
        )

    # Preserve source fractions exactly; do not renormalize them.
    if not np.isclose(
        declared_fraction_sum,
        1.0,
        rtol=0.0,
        atol=FRACTION_SUM_NORMALIZATION_ATOL,
    ):
        raise ValueError(
            f"Elemental fraction sum mismatch for {name}: "
            f"mass fractions must sum to 1.0, but the declared and "
            f"calculated fraction_sum is {declared_fraction_sum:.12f}."
        )

    return DoseRADMaterial(
        material_id=material_id,
        name=name,
        hu_min=hu_min,
        hu_max=hu_max,
        nominal_density_g_cm3=nominal_density,
        elemental_mass_fractions=fractions,
        mean_excitation_energy_eV=mean_excitation_energy,
        source_variable=str(item["source_variable"]),
    )


def load_doserad_materials(
    reference_path: str | Path,
) -> list[DoseRADMaterial]:
    """Load and validate DoseRAD2026 material definitions.

    Elemental mass fractions are preserved exactly as supplied in the
    JSON. They are not normalized or otherwise modified.
    """

    reference_path = Path(reference_path)
    if not reference_path.is_file():
        raise FileNotFoundError(
            f"DoseRAD material reference not found: {reference_path}"
        )

    with reference_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            "Invalid DoseRAD material reference: expected a JSON object."
        )
    if "materials" not in data:
        raise ValueError(
            "Invalid DoseRAD material reference: missing 'materials' field."
        )

    raw_materials = data["materials"]
    if not isinstance(raw_materials, list) or not raw_materials:
        raise ValueError(
            "Invalid DoseRAD material reference: "
            "'materials' must be a non-empty list."
        )

    materials = [
        _validate_material(item, index)
        for index, item in enumerate(raw_materials)
    ]

    material_ids = [material.material_id for material in materials]
    if len(material_ids) != len(set(material_ids)):
        raise ValueError("Duplicate material IDs found in DoseRAD reference.")

    material_names = [material.name for material in materials]
    if len(material_names) != len(set(material_names)):
        raise ValueError("Duplicate material names found in DoseRAD reference.")

    materials.sort(
        key=lambda material: (
            material.hu_min,
            material.hu_max,
            material.material_id,
        )
    )
    return materials


def _get_high_hu_template(
    materials: list[DoseRADMaterial],
) -> DoseRADMaterial:
    """Return and validate the cortical-bone template for HU > 1620.

    The HU4000to4000 singleton in the source JSON is used as a reference
    check only. Its composition and I-value must match HU1600to1620.
    """

    templates = [
        material
        for material in materials
        if material.name == HIGH_HU_TEMPLATE_NAME
    ]
    references = [
        material
        for material in materials
        if material.name == HIGH_HU_REFERENCE_NAME
    ]

    if len(templates) != 1:
        raise ValueError(
            f"Expected exactly one {HIGH_HU_TEMPLATE_NAME} material; "
            f"found {len(templates)}."
        )
    if len(references) != 1:
        raise ValueError(
            f"Expected exactly one {HIGH_HU_REFERENCE_NAME} material; "
            f"found {len(references)}."
        )

    template = templates[0]
    reference = references[0]

    if not np.isclose(template.hu_min, 1600.0) or not np.isclose(
        template.hu_max, HIGH_HU_THRESHOLD
    ):
        raise ValueError(
            f"{HIGH_HU_TEMPLATE_NAME} must cover [1600, 1620); "
            f"received [{template.hu_min}, {template.hu_max}]."
        )

    if (
        not np.isclose(reference.hu_min, HIGH_HU_MAX)
        or not np.isclose(reference.hu_max, HIGH_HU_MAX)
    ):
        raise ValueError(
            f"{HIGH_HU_REFERENCE_NAME} must be the HU=4000 singleton."
        )

    template_fractions = template.elemental_mass_fractions
    reference_fractions = reference.elemental_mass_fractions

    if set(template_fractions) != set(reference_fractions):
        raise ValueError(
            "High-HU template/reference elemental sets do not match."
        )

    for element in template_fractions:
        if not np.isclose(
            template_fractions[element],
            reference_fractions[element],
            rtol=0.0,
            atol=HIGH_HU_FRACTION_ATOL,
        ):
            raise ValueError(
                "High-HU template/reference elemental composition "
                f"mismatch for {element}."
            )

    if not np.isclose(
        template.mean_excitation_energy_eV,
        reference.mean_excitation_energy_eV,
        rtol=0.0,
        atol=HIGH_HU_I_VALUE_ATOL_EV,
    ):
        raise ValueError(
            "High-HU template/reference mean excitation energies do not match."
        )

    return template



def _build_sorted_intervals(
    materials: list[DoseRADMaterial],
    high_hu_template: DoseRADMaterial,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.uint16]]:
    """Build sorted half-open intervals for fast lookup.

    Ordinary materials use [hu_min, hu_max).
    The high-HU cortical-bone template is represented as
    [HIGH_HU_THRESHOLD, HIGH_HU_MAX + epsilon) so that the inclusive
    endpoint HU=4000 is covered by the same binary-search path.

    Raises ValueError if ordinary intervals overlap.
    """
    intervals: list[tuple[float, float, int, str]] = []
    for material in materials:
        if material.name == HIGH_HU_REFERENCE_NAME:
            continue
        intervals.append(
            (
                float(material.hu_min),
                float(material.hu_max),
                int(material.material_id),
                material.name,
            )
        )
    # Check ordinary intervals for overlaps before adding the high-HU policy.
    intervals.sort(key=lambda t: (t[0], t[1]))
    for i in range(len(intervals) - 1):
        a_min, a_max, _, a_name = intervals[i]
        b_min, b_max, _, b_name = intervals[i + 1]
        if b_min < a_max:
            raise ValueError(
                f"Overlapping material HU intervals detected for "
                f"{b_name}: overlaps {a_name}."
            )
    # Inclusive endpoint for HU=4000 is covered by extending the right edge.
    intervals.append(
        (HIGH_HU_THRESHOLD, HIGH_HU_MAX + 1.0e-9, int(high_hu_template.material_id), high_hu_template.name)
    )
    intervals.sort(key=lambda t: (t[0], t[1]))
    lefts = np.asarray([iv[0] for iv in intervals], dtype=np.float64)
    rights = np.asarray([iv[1] for iv in intervals], dtype=np.float64)
    ids = np.asarray([iv[2] for iv in intervals], dtype=np.uint16)
    return lefts, rights, ids


# Cache of sorted interval structures keyed by id(materials list).
_INTERVAL_LOOKUP_CACHE: dict[
    int, tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.uint16]]
] = {}


def _get_interval_lookup(
    materials: list[DoseRADMaterial],
    high_hu_template: DoseRADMaterial,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.uint16]]:
    key = id(materials)
    cached = _INTERVAL_LOOKUP_CACHE.get(key)
    if cached is not None:
        return cached
    lookup = _build_sorted_intervals(materials, high_hu_template)
    _INTERVAL_LOOKUP_CACHE[key] = lookup
    return lookup


def assign_material_ids(
    hu_volume: NDArray,
    materials: list[DoseRADMaterial],
    *,
    require_complete_coverage: bool = True,
) -> NDArray[np.uint16]:
    """Assign DoseRAD material IDs to a voxel-wise HU volume.

    Standard material intervals use the half-open convention:

        hu_min <= HU < hu_max

    Thus, a shared boundary belongs to the interval that starts at that
    HU value, not the interval that ends there.

    High-HU policy:
      * HU=1620 is assigned to the HU1600to1620 cortical-bone template.
      * 1620 < HU <= 4000 uses the same cortical-bone template.
      * HU4000to4000 is retained as a reference definition and is not
        independently assigned to voxels.

    If complete coverage is disabled, unassigned voxels receive
    UNASSIGNED_MATERIAL_ID.
    """

    hu_volume = np.asarray(hu_volume)

    if hu_volume.ndim != 3:
        raise ValueError(
            f"Expected a 3D HU volume; received shape {hu_volume.shape}."
        )
    if hu_volume.size == 0:
        raise ValueError("HU volume is empty.")
    if not np.all(np.isfinite(hu_volume)):
        raise ValueError("HU volume contains non-finite values.")
    # Clamp undershoot from noise (Model C) to the calibration floor.
    hu_volume = np.maximum(hu_volume, DOSERAD_HU_MIN)
    if not materials:
        raise ValueError("No DoseRAD material definitions provided.")

    valid_ids = {material.material_id for material in materials}
    if len(valid_ids) != len(materials):
        raise ValueError("Duplicate material IDs found.")

    # Validate the special high-HU template/reference definitions.
    high_hu_template = _get_high_hu_template(materials)

    # Fast path for compact ray samples (and other small volumes).
    # Avoids constructing full boolean masks for every material.
    if hu_volume.size <= 8192:
        lefts, rights, ids = _get_interval_lookup(materials, high_hu_template)
        flat = np.asarray(hu_volume).ravel()
        # Last interval whose left edge is <= HU.
        idx = np.searchsorted(lefts, flat, side="right") - 1
        result = np.full(flat.shape, UNASSIGNED_MATERIAL_ID, dtype=np.uint16)
        valid = idx >= 0
        if np.any(valid):
            cand_idx = idx[valid]
            cand_hu = flat[valid]
            in_interval = (cand_hu >= lefts[cand_idx]) & (cand_hu < rights[cand_idx])
            accept_pos = np.flatnonzero(valid)[in_interval]
            result[accept_pos] = ids[cand_idx[in_interval]]
        # Explicit high-HU policy (inclusive endpoint), matching the slow path.
        # This overrides any ordinary interval and covers HU=4000 exactly.
        high_hu_mask = (flat >= HIGH_HU_THRESHOLD) & (flat <= HIGH_HU_MAX)
        result[high_hu_mask] = np.uint16(high_hu_template.material_id)
        material_ids = result.reshape(hu_volume.shape)
        if require_complete_coverage:
            unassigned = material_ids == UNASSIGNED_MATERIAL_ID
            if np.any(unassigned):
                unassigned_hu = hu_volume[unassigned]
                raise ValueError(
                    f"{int(np.count_nonzero(unassigned))} voxels have no matching DoseRAD "
                    f"material definition. Unsupported HU range: "
                    f"{np.min(unassigned_hu):.3f} to "
                    f"{np.max(unassigned_hu):.3f}."
                )
        return material_ids

    material_ids = np.full(
        hu_volume.shape,
        UNASSIGNED_MATERIAL_ID,
        dtype=np.uint16,
    )
    assigned = np.zeros(hu_volume.shape, dtype=bool)

    # Assign all ordinary material intervals using [min, max).
    # The HU4000 singleton is a reference only, handled by the
    # high-HU extrapolation policy below.
    for material in materials:
        if material.name == HIGH_HU_REFERENCE_NAME:
            continue

        mask = (
            (hu_volume >= material.hu_min)
            & (hu_volume < material.hu_max)
        )

        overlap = mask & assigned
        if np.any(overlap):
            overlap_count = int(np.count_nonzero(overlap))
            raise ValueError(
                f"Overlapping material HU intervals detected for "
                f"{material.name}: {overlap_count} voxels match "
                f"multiple materials."
            )

        material_ids[mask] = material.material_id
        assigned |= mask

    # The upper endpoint of the cortical-bone interval is included
    # explicitly, as is the extrapolated interval through HU=4000.
    high_hu_mask = (
        (hu_volume >= HIGH_HU_THRESHOLD)
        & (hu_volume <= HIGH_HU_MAX)
    )

    # This assignment intentionally overrides no ordinary material:
    # HU=1620 is excluded by the standard half-open template interval.
    # Values above 1620 are outside all standard source intervals.
    material_ids[high_hu_mask] = high_hu_template.material_id
    assigned[high_hu_mask] = True

    unassigned_count = int(np.count_nonzero(~assigned))
    if require_complete_coverage and unassigned_count > 0:
        unassigned_hu = hu_volume[~assigned]
        raise ValueError(
            f"{unassigned_count} voxels have no matching DoseRAD "
            f"material definition. Unsupported HU range: "
            f"{np.min(unassigned_hu):.3f} to "
            f"{np.max(unassigned_hu):.3f}."
        )

    return material_ids


def calculate_voxel_densities(
    hu_volume: NDArray,
) -> NDArray[np.float32]:
    """Calculate raw voxel densities from the DoseRAD HU calibration.

    No additional HU clipping is applied. HU values outside the
    calibrated DoseRAD range are rejected.
    """

    hu_volume = np.asarray(hu_volume)

    if hu_volume.ndim != 3:
        raise ValueError(
            f"Expected a 3D HU volume; received shape {hu_volume.shape}."
        )
    if hu_volume.size == 0:
        raise ValueError("HU volume is empty.")
    if not np.all(np.isfinite(hu_volume)):
        raise ValueError("HU volume contains non-finite values.")

    # Clamp HU below the calibration floor (noise can undershoot -1024).
    hu_volume = np.maximum(hu_volume, DOSERAD_HU_MIN)
    hu_max = float(np.max(hu_volume))
    if hu_max > DOSERAD_HU_MAX:
        raise ValueError(
            "HU values exceed the DoseRAD calibration upper bound "
            f"{DOSERAD_HU_MAX:g}: observed {hu_max:.3f}."
        )

    density = np.asarray(hu_to_density(hu_volume), dtype=np.float64)

    if density.shape != hu_volume.shape:
        raise ValueError(
            "HU-to-density calibration returned an unexpected shape: "
            f"expected {hu_volume.shape}, received {density.shape}."
        )
    if not np.all(np.isfinite(density)):
        raise ValueError(
            "Calculated density volume contains NaN or infinite values."
        )
    if np.any(density <= 0.0):
        raise ValueError(
            "Calculated density volume contains non-positive values."
        )

    return density.astype(np.float32)


def quantize_doserad_density(
    density_g_cm3: NDArray,
    *,
    bin_width_g_cm3: float = DOSERAD_DENSITY_BIN_WIDTH_G_CM3,
) -> NDArray[np.float32]:
    """Quantize density to the midpoint of its DoseRAD density bin.

    rho_quantized = (floor(rho_raw / bin_width) + 0.5) * bin_width

    The input array is not modified.
    """

    density = np.asarray(density_g_cm3, dtype=np.float64)

    if density.ndim != 3:
        raise ValueError(
            f"Expected a 3D density volume; received shape {density.shape}."
        )
    if density.size == 0:
        raise ValueError("Density volume is empty.")
    if not np.all(np.isfinite(density)):
        raise ValueError("Density volume contains non-finite values.")
    if np.any(density <= 0.0):
        raise ValueError("Density volume contains non-positive values.")
    if (
        not np.isfinite(bin_width_g_cm3)
        or bin_width_g_cm3 <= 0.0
    ):
        raise ValueError("Density bin width must be finite and positive.")

    quantized = (
        np.floor(density / bin_width_g_cm3) + 0.5
    ) * bin_width_g_cm3

    return quantized.astype(np.float32)


def build_material_volume(
    hu_volume: NDArray,
    materials: list[DoseRADMaterial],
    *,
    require_complete_coverage: bool = True,
) -> MaterialVolume:
    """Build voxel-wise material ID and density volumes.

    The HU volume is used independently for:
      1. Material interval assignment.
      2. Raw density calculation.

    Density quantization is then applied using the DoseRAD density-bin
    midpoint convention.
    """

    hu_volume = np.asarray(hu_volume)

    if hu_volume.ndim != 3:
        raise ValueError(
            f"Expected a 3D HU volume; received shape {hu_volume.shape}."
        )
    if hu_volume.size == 0:
        raise ValueError("HU volume is empty.")
    if not np.all(np.isfinite(hu_volume)):
        raise ValueError("HU volume contains non-finite values.")
    if not materials:
        raise ValueError("No DoseRAD material definitions provided.")

    material_ids = assign_material_ids(
        hu_volume,
        materials,
        require_complete_coverage=require_complete_coverage,
    )

    raw_density = calculate_voxel_densities(hu_volume)
    density = quantize_doserad_density(raw_density)

    assigned_mask = material_ids != UNASSIGNED_MATERIAL_ID
    assigned_count = int(np.count_nonzero(assigned_mask))
    unassigned_count = int(material_ids.size - assigned_count)

    material_counts = {
        material.name: int(
            np.count_nonzero(material_ids == material.material_id)
        )
        for material in materials
    }

    high_hu_template = _get_high_hu_template(materials)
    high_hu_voxel_count = int(
        np.count_nonzero(
            (hu_volume >= HIGH_HU_THRESHOLD)
            & (hu_volume <= HIGH_HU_MAX)
        )
    )

    metadata: dict[str, Any] = {
        "shape_zyx": list(hu_volume.shape),
        "voxel_count": int(hu_volume.size),

        # Keep both original metadata keys and explicit aliases for
        # compatibility with existing scripts.
        "assigned_voxels": assigned_count,
        "unassigned_voxels": unassigned_count,
        "assigned_voxel_count": assigned_count,
        "unassigned_voxel_count": unassigned_count,

        "material_count": len(materials),
        "material_voxel_counts": material_counts,
        "hu_range": [
            float(np.min(hu_volume)),
            float(np.max(hu_volume)),
        ],
        "raw_density_range_g_cm3": [
            float(np.min(raw_density)),
            float(np.max(raw_density)),
        ],
        "quantized_density_range_g_cm3": [
            float(np.min(density)),
            float(np.max(density)),
        ],
        "density_quantization": {
            "applied": True,
            "method": "bin_midpoint",
            "bin_width_g_cm3": DOSERAD_DENSITY_BIN_WIDTH_G_CM3,
        },
        "hu_clipping_applied": False,
        "material_assignment": {
            "interval_convention": "left_closed_right_open",
            "high_hu_threshold_inclusive": True,
            "high_hu_upper_endpoint_inclusive": True,
            "high_hu_template": high_hu_template.name,
            "high_hu_reference": HIGH_HU_REFERENCE_NAME,
            "require_complete_coverage": require_complete_coverage,
            "unassigned_material_id": int(UNASSIGNED_MATERIAL_ID),
        },
        "high_hu_extrapolation": {
            "applied": True,
            "threshold_hu": HIGH_HU_THRESHOLD,
            "maximum_hu": HIGH_HU_MAX,
            "voxel_count": high_hu_voxel_count,
            "material_id": int(high_hu_template.material_id),
            "material_name": high_hu_template.name,
            "composition_source": high_hu_template.name,
            "mean_excitation_energy_eV": float(
                high_hu_template.mean_excitation_energy_eV
            ),
        },
    }

    return MaterialVolume(
        material_ids=material_ids,
        density_g_cm3=density,
        metadata=metadata,
        raw_density_g_cm3=raw_density,
    )
