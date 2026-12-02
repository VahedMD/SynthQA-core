
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk

from synthqa_core.calibration.doserad_materials import (
    UNASSIGNED_MATERIAL_ID,
    build_material_volume,
    load_doserad_materials,
)
from synthqa_core.calibration.spr_volume import (
    build_calculated_spr_volume,
)
from synthqa_core.io.image_loader import load_image


LOGGER = logging.getLogger("calculate_patient_spr")

DEFAULT_PATIENT_ID = "1ABB006"
DEFAULT_ENERGY_MEV = 150.0


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[1]

    parser = argparse.ArgumentParser(
        description=(
            "Generate DoseRAD2026 material, density, and "
            "150 MeV SPR volumes for one patient."
        )
    )

    parser.add_argument(
        "--patient-id",
        default=DEFAULT_PATIENT_ID,
        help="DoseRAD2026 patient identifier.",
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=project_root,
        help="SynthQA-Core project root.",
    )

    parser.add_argument(
        "--ct-path",
        type=Path,
        default=None,
        help="Optional explicit CT image path.",
    )

    parser.add_argument(
        "--materials-json",
        type=Path,
        default=None,
        help="Optional explicit DoseRAD material JSON path.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory.",
    )

    parser.add_argument(
        "--energy-mev",
        type=float,
        default=DEFAULT_ENERGY_MEV,
        help="Proton kinetic energy used for SPR calculation.",
    )

    parser.add_argument(
        "--water-i-value-ev",
        type=float,
        default=78.0,
        help="Liquid-water mean excitation energy in eV.",
    )

    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
    )


def resolve_paths(
    args: argparse.Namespace,
) -> tuple[Path, Path, Path]:
    project_root = args.project_root.resolve()

    patient_dir = (
        project_root
        / "data"
        / "cache"
        / "huggingface"
        / "proton"
        / "training"
        / args.patient_id
    )

    ct_path = (
        args.ct_path.resolve()
        if args.ct_path is not None
        else patient_dir / "image" / "ct.mha"
    )

    materials_path = (
        args.materials_json.resolve()
        if args.materials_json is not None
        else (
            project_root
            / "data"
            / "reference"
            / "doserad2026_geant4_materials.json"
        )
    )

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else (
            project_root
            / "data"
            / "processed"
            / args.patient_id
        )
    )

    return ct_path, materials_path, output_dir


def validate_image_metadata(
    image_data: dict[str, Any],
) -> None:
    required = {
        "array",
        "spacing_xyz",
        "origin_xyz",
        "direction",
        "shape_zyx",
        "size_xyz",
    }

    missing = required.difference(image_data)

    if missing:
        raise ValueError(
            f"Image metadata is missing fields: {sorted(missing)}"
        )

    array = np.asarray(image_data["array"])

    if array.ndim != 3:
        raise ValueError(
            f"Expected a 3D CT image; received {array.shape}."
        )

    if list(array.shape) != list(image_data["shape_zyx"]):
        raise ValueError(
            "CT array shape does not match image metadata."
        )

    if len(image_data["spacing_xyz"]) != 3:
        raise ValueError("Invalid CT spacing.")

    if len(image_data["origin_xyz"]) != 3:
        raise ValueError("Invalid CT origin.")

    if len(image_data["direction"]) != 9:
        raise ValueError("Invalid CT direction matrix.")

    if not np.all(np.isfinite(array)):
        raise ValueError("CT contains non-finite voxel values.")


def save_volume(
    array: np.ndarray,
    reference: dict[str, Any],
    output_path: Path,
    *,
    pixel_id: int | None = None,
) -> None:
    """Save a ZYX volume using the original CT geometry."""

    array = np.asarray(array)

    if array.shape != tuple(reference["shape_zyx"]):
        raise ValueError(
            f"Output geometry mismatch for {output_path.name}: "
            f"expected {reference['shape_zyx']}, "
            f"received {array.shape}."
        )

    image = sitk.GetImageFromArray(array)

    image.SetSpacing(
        tuple(float(v) for v in reference["spacing_xyz"])
    )
    image.SetOrigin(
        tuple(float(v) for v in reference["origin_xyz"])
    )
    image.SetDirection(
        tuple(float(v) for v in reference["direction"])
    )

    if pixel_id is not None:
        image = sitk.Cast(image, pixel_id)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(output_path), useCompression=True)

    LOGGER.info("Saved %s", output_path)


def verify_saved_geometry(
    output_path: Path,
    reference: dict[str, Any],
) -> None:
    image = sitk.ReadImage(str(output_path))

    if tuple(reversed(image.GetSize())) != tuple(
        reference["shape_zyx"]
    ):
        raise RuntimeError(
            f"Saved image shape mismatch: {output_path}"
        )

    if not np.allclose(
        image.GetSpacing(),
        reference["spacing_xyz"],
        atol=1e-8,
        rtol=0.0,
    ):
        raise RuntimeError(
            f"Saved spacing mismatch: {output_path}"
        )

    if not np.allclose(
        image.GetOrigin(),
        reference["origin_xyz"],
        atol=1e-8,
        rtol=0.0,
    ):
        raise RuntimeError(
            f"Saved origin mismatch: {output_path}"
        )

    if not np.allclose(
        image.GetDirection(),
        reference["direction"],
        atol=1e-8,
        rtol=0.0,
    ):
        raise RuntimeError(
            f"Saved direction mismatch: {output_path}"
        )


def calculate_unique_material_density_pairs(
    material_ids: np.ndarray,
    density: np.ndarray,
) -> dict[str, Any]:
    """Count unique material-density combinations without stacking
    the entire volume into a potentially large temporary array.
    """

    pair_counts: dict[str, int] = {}
    total_pairs = 0

    for material_id in np.unique(material_ids):
        if material_id == UNASSIGNED_MATERIAL_ID:
            continue

        mask = material_ids == material_id
        values, counts = np.unique(
            density[mask],
            return_counts=True,
        )

        for density_value, count in zip(values, counts):
            key = f"{int(material_id)}:{float(density_value):.6f}"
            pair_counts[key] = int(count)
            total_pairs += 1

    return {
        "unique_pair_count": total_pairs,
        "pairs": pair_counts,
    }


def build_processing_report(
    *,
    patient_id: str,
    ct_data: dict[str, Any],
    material_volume: Any,
    spr_volume: Any,
    materials: list[Any],
    energy_mev: float,
    water_i_value_ev: float,
) -> dict[str, Any]:
    material_ids = material_volume.material_ids
    density = material_volume.density_g_cm3
    raw_density = material_volume.raw_density_g_cm3
    spr = spr_volume.array

    if raw_density is None:
        raise RuntimeError(
            "MaterialVolume does not contain raw density."
        )

    if spr.shape != material_ids.shape:
        raise RuntimeError(
            "SPR and material volume shapes do not match."
        )

    high_hu = material_volume.metadata.get(
        "high_hu_extrapolation",
        {},
    )

    pair_report = calculate_unique_material_density_pairs(
        material_ids,
        density,
    )

    material_by_id = {
        material.material_id: material.name
        for material in materials
    }

    material_counts = {
        str(material_id): {
            "name": material_by_id.get(
                int(material_id),
                "UNKNOWN",
            ),
            "voxel_count": int(
                np.count_nonzero(material_ids == material_id)
            ),
        }
        for material_id in np.unique(material_ids)
    }

    high_hu_mask = (
        np.asarray(ct_data["array"]) > 1620.0
    ) & (
        np.asarray(ct_data["array"]) <= 4000.0
    )

    high_hu_raw_density = raw_density[high_hu_mask]
    high_hu_quantized_density = density[high_hu_mask]

    report = {
        "patient_id": patient_id,
        "processing_status": "completed",
        "image_geometry": {
            "shape_zyx": list(ct_data["shape_zyx"]),
            "size_xyz": list(ct_data["size_xyz"]),
            "spacing_xyz_mm": list(ct_data["spacing_xyz"]),
            "origin_xyz_mm": list(ct_data["origin_xyz"]),
            "direction": list(ct_data["direction"]),
        },
        "material_assignment": material_volume.metadata,
        "high_hu_summary": {
            "voxel_count": int(np.count_nonzero(high_hu_mask)),
            "raw_density_range_g_cm3": (
                [
                    float(np.min(high_hu_raw_density)),
                    float(np.max(high_hu_raw_density)),
                ]
                if high_hu_raw_density.size
                else None
            ),
            "quantized_density_range_g_cm3": (
                [
                    float(np.min(high_hu_quantized_density)),
                    float(np.max(high_hu_quantized_density)),
                ]
                if high_hu_quantized_density.size
                else None
            ),
            "assignment_policy": high_hu,
        },
        "material_counts": material_counts,
        "density": {
            "raw_range_g_cm3": [
                float(np.min(raw_density)),
                float(np.max(raw_density)),
            ],
            "quantized_range_g_cm3": [
                float(np.min(density)),
                float(np.max(density)),
            ],
            "unique_quantized_values": int(
                np.unique(density).size
            ),
        },
        "spr": {
            "calculation_model": (
                "Bethe-Bloch electronic collision stopping power"
            ),
            "calculation_status": (
                "uncalibrated_physics_baseline"
            ),
            "reference_energy_mev": energy_mev,
            "water_mean_excitation_energy_ev": water_i_value_ev,
            "voxel_count": int(spr.size),
            "minimum": float(np.min(spr)),
            "maximum": float(np.max(spr)),
            "mean": float(np.mean(spr, dtype=np.float64)),
            "median": float(np.median(spr)),
            "standard_deviation": float(
                np.std(spr, dtype=np.float64)
            ),
            "unique_values": int(np.unique(spr).size),
            "metadata": spr_volume.metadata,
        },
        "material_density_pairs": pair_report,
        "physics_limitations": [
            "SPR is calculated using the Python Bethe-Bloch "
            "electronic collision model.",
            "The calculation is not calibrated against Geant4 "
            "stopping-power output.",
            "Shell corrections and nuclear stopping are not included.",
            "Density-effect corrections are scalar inputs and "
            "default to zero unless explicitly configured.",
        ],
    }

    return report


def main() -> None:
    configure_logging()
    args = parse_args()

    if not np.isfinite(args.energy_mev) or args.energy_mev <= 0:
        raise ValueError("Energy must be finite and positive.")

    ct_path, materials_path, output_dir = resolve_paths(args)

    LOGGER.info("Patient: %s", args.patient_id)
    LOGGER.info("CT: %s", ct_path)
    LOGGER.info("Materials: %s", materials_path)
    LOGGER.info("Output: %s", output_dir)

    if not ct_path.is_file():
        raise FileNotFoundError(f"CT image not found: {ct_path}")

    if not materials_path.is_file():
        raise FileNotFoundError(
            f"DoseRAD material reference not found: {materials_path}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 1. Load CT
    # ---------------------------------------------------------
    LOGGER.info("Loading CT image...")

    ct_data = load_image(ct_path)
    validate_image_metadata(ct_data)

    hu_volume = np.asarray(
        ct_data["array"],
        dtype=np.float32,
    )

    LOGGER.info("CT shape ZYX: %s", hu_volume.shape)
    LOGGER.info(
        "CT HU range: %.3f to %.3f",
        float(np.min(hu_volume)),
        float(np.max(hu_volume)),
    )

    # ---------------------------------------------------------
    # 2. Load material definitions
    # ---------------------------------------------------------
    LOGGER.info("Loading DoseRAD material definitions...")

    materials = load_doserad_materials(materials_path)

    LOGGER.info(
        "Loaded %d material definitions.",
        len(materials),
    )

    # ---------------------------------------------------------
    # 3. Build material and density volumes
    # ---------------------------------------------------------
    LOGGER.info("Assigning materials and calculating densities...")

    material_volume = build_material_volume(
        hu_volume,
        materials,
        require_complete_coverage=True,
    )

    if material_volume.metadata["unassigned_voxels"] != 0:
        raise RuntimeError(
            "Material assignment contains unassigned voxels."
        )

    if material_volume.raw_density_g_cm3 is None:
        raise RuntimeError("Raw density volume was not generated.")

    LOGGER.info(
        "Assigned voxels: %d",
        material_volume.metadata["assigned_voxels"],
    )

    LOGGER.info(
        "High-HU voxels: %d",
        material_volume.metadata[
            "high_hu_extrapolation"
        ]["voxel_count"],
    )

    LOGGER.info(
        "Raw density range: %.6f to %.6f g/cm3",
        float(np.min(material_volume.raw_density_g_cm3)),
        float(np.max(material_volume.raw_density_g_cm3)),
    )

    LOGGER.info(
        "Quantized density range: %.6f to %.6f g/cm3",
        float(np.min(material_volume.density_g_cm3)),
        float(np.max(material_volume.density_g_cm3)),
    )

    # ---------------------------------------------------------
    # 4. Calculate SPR
    # ---------------------------------------------------------
    LOGGER.info(
        "Calculating SPR at %.3f MeV...",
        args.energy_mev,
    )

    spr_volume = build_calculated_spr_volume(
        material_volume,
        materials,
        kinetic_energy_mev=args.energy_mev,
        water_mean_excitation_energy_ev=args.water_i_value_ev,
    )

    spr_array = np.asarray(
        spr_volume.array,
        dtype=np.float32,
    )

    if spr_array.shape != hu_volume.shape:
        raise RuntimeError(
            "Calculated SPR volume does not match CT geometry."
        )

    if not np.all(np.isfinite(spr_array)):
        raise RuntimeError(
            "SPR volume contains non-finite values."
        )

    if np.any(spr_array <= 0.0):
        raise RuntimeError(
            "SPR volume contains non-positive values."
        )

    LOGGER.info(
        "SPR range: %.6f to %.6f",
        float(np.min(spr_array)),
        float(np.max(spr_array)),
    )

    LOGGER.info(
        "Unique SPR values: %d",
        int(np.unique(spr_array).size),
    )

    # ---------------------------------------------------------
    # 5. Save image volumes
    # ---------------------------------------------------------
    LOGGER.info("Saving generated volumes...")

    outputs = {
        "material_ids.mha": material_volume.material_ids,
        "raw_density.mha": material_volume.raw_density_g_cm3,
        "density.mha": material_volume.density_g_cm3,
        f"spr_{args.energy_mev:g}MeV.mha": spr_array,
    }

    for filename, array in outputs.items():
        if array is None:
            raise RuntimeError(
                f"Missing output array for {filename}."
            )

        output_path = output_dir / filename

        save_volume(
            array,
            ct_data,
            output_path,
        )

        verify_saved_geometry(
            output_path,
            ct_data,
        )

    # ---------------------------------------------------------
    # 6. Save processing report
    # ---------------------------------------------------------
    LOGGER.info("Building processing report...")

    report = build_processing_report(
        patient_id=args.patient_id,
        ct_data=ct_data,
        material_volume=material_volume,
        spr_volume=spr_volume,
        materials=materials,
        energy_mev=args.energy_mev,
        water_i_value_ev=args.water_i_value_ev,
    )

    report_path = output_dir / "spr_metadata.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    LOGGER.info("Saved report: %s", report_path)

    LOGGER.info("=" * 65)
    LOGGER.info("PATIENT SPR GENERATION COMPLETED")
    LOGGER.info("=" * 65)
    LOGGER.info("Patient: %s", args.patient_id)
    LOGGER.info("Output directory: %s", output_dir)
    LOGGER.info("All generated images passed geometry verification.")


if __name__ == "__main__":
    main()
