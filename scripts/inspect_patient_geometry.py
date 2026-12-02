
from pathlib import Path
import json
import sys

import numpy as np

from synthqa_core.io.image_loader import load_image
from synthqa_core.io.plan_parser import parse_doserad_plan


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PATIENT_ID = "1ABB006"
PATIENT_DIR = (
    PROJECT_ROOT
    / "data"
    / "cache"
    / "huggingface"
    / "proton"
    / "training"
    / PATIENT_ID
)

CT_PATH = PATIENT_DIR / "image" / "ct.mha"
PLAN_PATH = PATIENT_DIR / f"{PATIENT_ID}.json"
DOSE_PATH = (
    PATIENT_DIR
    / "dose"
    / "Dose_B0_R0_L0.mha"
)


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def print_image_info(name: str, image: dict) -> None:
    print(f"\n{'=' * 65}")
    print(f"{name} METADATA")
    print("=" * 65)

    print(f"Source:       {image['source']}")
    print(f"Shape (ZYX):  {image['shape_zyx']}")
    print(f"Size (XYZ):   {image['size_xyz']}")
    print(f"Spacing:      {image['spacing_xyz']} mm")
    print(f"Origin:       {image['origin_xyz']} mm")
    print(f"Direction:    {image['direction']}")
    print(f"Data type:    {image['dtype']}")

    array = image["array"]

    print("\nVoxel statistics:")
    print(f"  Minimum:    {np.min(array):.6f}")
    print(f"  Maximum:    {np.max(array):.6f}")
    print(f"  Mean:       {np.mean(array):.6f}")
    print(f"  Median:     {np.median(array):.6f}")
    print(f"  Std:        {np.std(array):.6f}")
    print(f"  NaN count:  {np.count_nonzero(~np.isfinite(array))}")


def image_geometry_equal(
    image_a: dict,
    image_b: dict,
    atol: float = 1e-5,
) -> bool:
    """Check whether two images have matching physical geometry."""

    return (
        image_a["size_xyz"] == image_b["size_xyz"]
        and np.allclose(
            image_a["spacing_xyz"],
            image_b["spacing_xyz"],
            atol=atol,
        )
        and np.allclose(
            image_a["origin_xyz"],
            image_b["origin_xyz"],
            atol=atol,
        )
        and np.allclose(
            image_a["direction"],
            image_b["direction"],
            atol=atol,
        )
    )


def index_to_physical(
    index_xyz,
    origin_xyz,
    spacing_xyz,
    direction,
):
    """Convert a continuous voxel index (XYZ) to physical coordinates."""

    index_xyz = np.asarray(index_xyz, dtype=float)
    origin_xyz = np.asarray(origin_xyz, dtype=float)
    spacing_xyz = np.asarray(spacing_xyz, dtype=float)
    direction = np.asarray(direction, dtype=float).reshape(3, 3)

    return origin_xyz + direction @ (index_xyz * spacing_xyz)


def physical_to_continuous_index(
    point_xyz,
    origin_xyz,
    spacing_xyz,
    direction,
):
    """Convert physical coordinates to continuous voxel index (XYZ)."""

    point_xyz = np.asarray(point_xyz, dtype=float)
    origin_xyz = np.asarray(origin_xyz, dtype=float)
    spacing_xyz = np.asarray(spacing_xyz, dtype=float)
    direction = np.asarray(direction, dtype=float).reshape(3, 3)

    return np.linalg.solve(
        direction,
        point_xyz - origin_xyz,
    ) / spacing_xyz


def print_point_location(name: str, point_xyz, image: dict) -> None:
    index_xyz = physical_to_continuous_index(
        point_xyz,
        image["origin_xyz"],
        image["spacing_xyz"],
        image["direction"],
    )

    size_xyz = np.asarray(image["size_xyz"])

    inside = np.all(index_xyz >= 0) and np.all(
        index_xyz <= size_xyz - 1
    )

    print(f"\n{name}:")
    print(f"  Physical XYZ: {np.asarray(point_xyz)} mm")
    print(f"  Continuous index XYZ: {index_xyz}")
    print(f"  Inside image voxel-center bounds: {inside}")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():

    for path in (CT_PATH, PLAN_PATH, DOSE_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required file not found: {path}")

    print("\nLoading CT...")
    ct = load_image(CT_PATH)

    print("Loading beamlet dose...")
    dose = load_image(DOSE_PATH)

    print_image_info("CT", ct)
    print_image_info("DOSE B0_R0_L0", dose)

    # -----------------------------------------------------
    # Geometry comparison
    # -----------------------------------------------------

    print(f"\n{'=' * 65}")
    print("CT / DOSE GEOMETRY COMPARISON")
    print("=" * 65)

    print(
        "Identical geometry:",
        image_geometry_equal(ct, dose),
    )

    print(
        "Same array shape:",
        ct["shape_zyx"] == dose["shape_zyx"],
    )

    # -----------------------------------------------------
    # Plan inspection
    # -----------------------------------------------------

    plan = parse_doserad_plan(PLAN_PATH)

    beam = plan.beams[0]
    ray = beam.rays[0]
    beamlet = ray.beamlets[0]

    print(f"\n{'=' * 65}")
    print("PLAN GEOMETRY")
    print("=" * 65)

    print(f"Iso-center XYZ: {plan.iso_center} mm")
    print(f"Number of beams: {len(plan.beams)}")
    print(f"Number of rays in first beam: {len(beam.rays)}")
    print(f"Beam index: {beam.beam_idx}")
    print(f"Gantry angle: {beam.gantry_angle} degrees")
    print(f"Ray index: {ray.ray_idx}")
    print(f"Ray source XYZ: {ray.ray_source} mm")
    print(f"Ray target XYZ: {ray.ray_target} mm")
    print(f"Beamlet index: {beamlet.beamlet_idx}")
    print(f"Beamlet energy: {beamlet.energy_mev} MeV")

    # -----------------------------------------------------
    # Plan coordinates relative to image geometry
    # -----------------------------------------------------

    print(f"\n{'=' * 65}")
    print("PLAN COORDINATES IN CT INDEX SPACE")
    print("=" * 65)

    print_point_location(
        "Iso-center",
        plan.iso_center,
        ct,
    )

    print_point_location(
        "Ray source",
        ray.ray_source,
        ct,
    )

    print_point_location(
        "Ray target",
        ray.ray_target,
        ct,
    )

    # -----------------------------------------------------
    # Physical ray length
    # -----------------------------------------------------

    source = np.asarray(ray.ray_source)
    target = np.asarray(ray.ray_target)

    ray_length = np.linalg.norm(target - source)

    print(f"\nRay physical length: {ray_length:.4f} mm")

    print("\nGeometry inspection completed.")


if __name__ == "__main__":
    main()
