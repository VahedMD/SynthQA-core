from pathlib import Path
import sys

import numpy as np

# Ensure the src-layout package is importable when running this script directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from synthqa_core.io.image_loader import load_image
from synthqa_core.io.plan_parser import parse_doserad_plan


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
DOSE_PATH = PATIENT_DIR / "dose" / "Dose_B0_R0_L0.mha"
PLAN_PATH = PATIENT_DIR / f"{PATIENT_ID}.json"


def physical_to_continuous_index(point, origin, spacing, direction):
    """Convert physical XYZ coordinates to continuous XYZ voxel indices."""
    point = np.asarray(point, dtype=float)
    origin = np.asarray(origin, dtype=float)
    spacing = np.asarray(spacing, dtype=float)
    direction = np.asarray(direction, dtype=float).reshape(3, 3)

    return np.linalg.solve(direction, point - origin) / spacing


def ray_image_intersection(source_idx, target_idx, size_xyz):
    """
    Clip a ray segment against the image volume in continuous index space.

    Image boundaries are at -0.5 and size - 0.5 along each axis.
    Returns entry and exit parameters t in [0, 1], or None.
    """
    source_idx = np.asarray(source_idx, dtype=float)
    target_idx = np.asarray(target_idx, dtype=float)
    direction_idx = target_idx - source_idx

    t_enter = 0.0
    t_exit = 1.0

    lower = np.full(3, -0.5)
    upper = np.asarray(size_xyz, dtype=float) - 0.5

    for axis in range(3):
        if abs(direction_idx[axis]) < 1e-12:
            if (
                source_idx[axis] < lower[axis]
                or source_idx[axis] > upper[axis]
            ):
                return None
            continue

        t1 = (lower[axis] - source_idx[axis]) / direction_idx[axis]
        t2 = (upper[axis] - source_idx[axis]) / direction_idx[axis]

        t_axis_enter = min(t1, t2)
        t_axis_exit = max(t1, t2)

        t_enter = max(t_enter, t_axis_enter)
        t_exit = min(t_exit, t_axis_exit)

        if t_enter >= t_exit:
            return None

    return t_enter, t_exit


def siddon_traversal(source, target, ct, dose):
    """
    Traverse all voxels crossed by a physical ray segment.

    Returns one record per traversed voxel:
    (x, y, z, segment_length_mm, HU, dose).
    """
    origin = ct["origin_xyz"]
    spacing = ct["spacing_xyz"]
    direction = np.asarray(ct["direction"]).reshape(3, 3)
    size_xyz = ct["size_xyz"]

    source_idx = physical_to_continuous_index(
        source, origin, spacing, direction
    )
    target_idx = physical_to_continuous_index(
        target, origin, spacing, direction
    )

    intersection = ray_image_intersection(
        source_idx, target_idx, size_xyz
    )

    if intersection is None:
        return None

    t_enter, t_exit = intersection
    delta_idx = target_idx - source_idx

    # Collect entry/exit and all internal voxel-plane crossings.
    t_values = [t_enter, t_exit]

    for axis in range(3):
        if abs(delta_idx[axis]) < 1e-12:
            continue

        # Internal voxel boundaries: 0.5, 1.5, 2.5, ...
        boundaries = np.arange(size_xyz[axis] - 1) + 0.5

        crossings = (
            boundaries - source_idx[axis]
        ) / delta_idx[axis]

        valid = crossings[
            (crossings > t_enter + 1e-12)
            & (crossings < t_exit - 1e-12)
        ]

        t_values.extend(valid.tolist())

    t_values = np.array(sorted(t_values), dtype=float)
    records = []

    physical_ray_length = np.linalg.norm(
        np.asarray(target, dtype=float) - np.asarray(source, dtype=float)
    )

    ct_array = ct["array"]
    dose_array = dose["array"]

    for t0, t1 in zip(t_values[:-1], t_values[1:]):
        if t1 - t0 < 1e-12:
            continue

        midpoint_t = 0.5 * (t0 + t1)
        midpoint_idx = source_idx + midpoint_t * delta_idx

        voxel_xyz = np.floor(midpoint_idx + 0.5).astype(int)

        x, y, z = voxel_xyz

        # Guard against floating-point boundary effects.
        x = int(np.clip(x, 0, size_xyz[0] - 1))
        y = int(np.clip(y, 0, size_xyz[1] - 1))
        z = int(np.clip(z, 0, size_xyz[2] - 1))

        segment_length = physical_ray_length * (t1 - t0)

        records.append(
            (
                x,
                y,
                z,
                segment_length,
                float(ct_array[z, y, x]),
                float(dose_array[z, y, x]),
            )
        )

    return {
        "t_enter": t_enter,
        "t_exit": t_exit,
        "records": records,
        "total_length_mm": sum(r[3] for r in records),
        "geometric_length_mm": physical_ray_length * (t_exit - t_enter),
    }


def inside_image_volume(index_xyz, size_xyz):
    index_xyz = np.asarray(index_xyz, dtype=float)
    size_xyz = np.asarray(size_xyz, dtype=float)

    return bool(
        np.all(index_xyz >= -0.5)
        and np.all(index_xyz <= size_xyz - 0.5)
    )


def main():
    print("Loading CT...")
    ct = load_image(CT_PATH)

    print("Loading beamlet dose...")
    dose = load_image(DOSE_PATH)

    print("Loading plan...")
    plan = parse_doserad_plan(PLAN_PATH)

    # Confirm the CT and dose geometries before voxel-wise sampling.
    geometry_matches = (
        ct["size_xyz"] == dose["size_xyz"]
        and np.allclose(ct["spacing_xyz"], dose["spacing_xyz"])
        and np.allclose(ct["origin_xyz"], dose["origin_xyz"])
        and np.allclose(ct["direction"], dose["direction"])
    )

    if not geometry_matches:
        raise RuntimeError(
            "CT and dose geometries differ. Do not sample them "
            "voxel-by-voxel until the geometry discrepancy is resolved."
        )

    size_xyz = ct["size_xyz"]
    origin = ct["origin_xyz"]
    spacing = ct["spacing_xyz"]
    direction = np.asarray(ct["direction"]).reshape(3, 3)

    print("\n" + "=" * 65)
    print("ALL-PLAN RAY GEOMETRY AUDIT")
    print("=" * 65)

    total_rays = 0
    intersecting_rays = 0
    targets_inside = 0
    source_inside = 0
    ray_lengths = []
    direction_vectors = []

    for beam in plan.beams:
        beam_intersections = 0

        for ray in beam.rays:
            total_rays += 1

            source = np.asarray(ray.ray_source, dtype=float)
            target = np.asarray(ray.ray_target, dtype=float)

            source_idx = physical_to_continuous_index(
                source, origin, spacing, direction
            )
            target_idx = physical_to_continuous_index(
                target, origin, spacing, direction
            )

            source_is_inside = inside_image_volume(source_idx, size_xyz)
            target_is_inside = inside_image_volume(target_idx, size_xyz)

            source_inside += int(source_is_inside)
            targets_inside += int(target_is_inside)

            intersection = ray_image_intersection(
                source_idx, target_idx, size_xyz
            )

            if intersection is not None:
                intersecting_rays += 1
                beam_intersections += 1

            vector = target - source
            length = np.linalg.norm(vector)

            if length > 0:
                ray_lengths.append(length)
                direction_vectors.append(vector / length)

        print(
            f"Beam {beam.beam_idx:2d} | "
            f"angle={beam.gantry_angle:6.1f} deg | "
            f"rays={len(beam.rays):2d} | "
            f"intersecting={beam_intersections:2d}"
        )

    print("\nOverall summary:")
    print(f"  Total rays:                 {total_rays}")
    print(f"  Rays intersecting CT:       {intersecting_rays}")
    print(f"  Sources inside CT:          {source_inside}")
    print(f"  Targets inside CT:          {targets_inside}")

    if ray_lengths:
        print(
            f"  Ray length range:           "
            f"{min(ray_lengths):.4f}–{max(ray_lengths):.4f} mm"
        )
        print(
            f"  Mean ray length:            "
            f"{np.mean(ray_lengths):.4f} mm"
        )

    if direction_vectors:
        directions = np.asarray(direction_vectors)
        print(
            f"  Direction component ranges:\n"
            f"    X: {directions[:, 0].min(): .5f} to "
            f"{directions[:, 0].max(): .5f}\n"
            f"    Y: {directions[:, 1].min(): .5f} to "
            f"{directions[:, 1].max(): .5f}\n"
            f"    Z: {directions[:, 2].min(): .5f} to "
            f"{directions[:, 2].max(): .5f}"
        )

    # Detailed Siddon traversal for the first ray.
    first_beam = plan.beams[0]
    first_ray = first_beam.rays[0]

    print("\n" + "=" * 65)
    print("FIRST-RAY SIDDON TRAVERSAL")
    print("=" * 65)

    traversal = siddon_traversal(
        first_ray.ray_source,
        first_ray.ray_target,
        ct,
        dose,
    )

    if traversal is None:
        print("The first ray does not intersect the CT image.")
        return

    records = traversal["records"]

    print(f"Traversed voxels:             {len(records)}")
    print(
        f"Clipped ray length:           "
        f"{traversal['geometric_length_mm']:.6f} mm"
    )
    print(
        f"Sum of voxel segment lengths: "
        f"{traversal['total_length_mm']:.6f} mm"
    )
    print(
        f"Length agreement:             "
        f"{abs(traversal['total_length_mm'] - traversal['geometric_length_mm']):.3e} mm"
    )

    hu_values = np.array([r[4] for r in records])
    dose_values = np.array([r[5] for r in records])
    segment_lengths = np.array([r[3] for r in records])

    nonzero_dose = dose_values > 0

    print("\nCT values along the ray:")
    print(f"  Minimum HU:                  {hu_values.min():.3f}")
    print(f"  Maximum HU:                  {hu_values.max():.3f}")
    print(f"  Mean HU (voxel samples):     {hu_values.mean():.3f}")

    print("\nDose values along the ray:")
    print(f"  Maximum dose:                {dose_values.max():.8e}")
    print(
        f"  Nonzero-dose voxels:         "
        f"{np.count_nonzero(nonzero_dose)} / {len(records)}"
    )

    if np.any(nonzero_dose):
        print(
            f"  Nonzero-dose path fraction: "
            f"{np.sum(segment_lengths[nonzero_dose]) / np.sum(segment_lengths):.4f}"
        )

    max_dose_index = int(np.argmax(dose_values))
    max_record = records[max_dose_index]

    print("\nMaximum-dose voxel along this ray:")
    print(f"  Voxel XYZ:                   {max_record[:3]}")
    print(f"  Segment length:              {max_record[3]:.6f} mm")
    print(f"  CT HU:                       {max_record[4]:.3f}")
    print(f"  Dose:                        {max_record[5]:.8e}")

    print("\nFirst 5 traversed voxels:")
    print("  X      Y      Z       Length(mm)       HU          Dose")

    for record in records[:5]:
        x, y, z, length, hu, voxel_dose = record
        print(
            f"  {x:3d}    {y:3d}    {z:3d}    "
            f"{length:10.6f}    {hu:9.3f}    {voxel_dose:.8e}"
        )

    print("\nLast 5 traversed voxels:")
    print("  X      Y      Z       Length(mm)       HU          Dose")

    for record in records[-5:]:
        x, y, z, length, hu, voxel_dose = record
        print(
            f"  {x:3d}    {y:3d}    {z:3d}    "
            f"{length:10.6f}    {hu:9.3f}    {voxel_dose:.8e}"
        )

    print("\nAudit completed.")


if __name__ == "__main__":
    main()