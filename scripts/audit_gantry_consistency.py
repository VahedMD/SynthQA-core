from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from synthqa_core.io.plan_parser import parse_doserad_plan


PATIENT_ID = "1ABB006"
PLAN_PATH = (
    PROJECT_ROOT
    / "data"
    / "cache"
    / "huggingface"
    / "proton"
    / "training"
    / PATIENT_ID
    / f"{PATIENT_ID}.json"
)


def unit_vector(vector):
    vector = np.asarray(vector, dtype=float)
    norm = np.linalg.norm(vector)

    if norm < 1e-12:
        raise ValueError("Zero-length ray encountered.")

    return vector / norm


def circular_difference_deg(a, b):
    """Signed angular difference a-b, in [-180, 180)."""
    return (a - b + 180.0) % 360.0 - 180.0


def circular_mean_deg(angles):
    angles_rad = np.deg2rad(angles)
    mean_sin = np.mean(np.sin(angles_rad))
    mean_cos = np.mean(np.cos(angles_rad))
    return np.rad2deg(np.arctan2(mean_sin, mean_cos)) % 360.0


def analyze_beam(beam):
    directions = []
    lengths = []
    sources = []
    targets = []

    for ray in beam.rays:
        source = np.asarray(ray.ray_source, dtype=float)
        target = np.asarray(ray.ray_target, dtype=float)

        vector = target - source

        sources.append(source)
        targets.append(target)
        lengths.append(np.linalg.norm(vector))
        directions.append(unit_vector(vector))

    directions = np.asarray(directions)
    sources = np.asarray(sources)
    targets = np.asarray(targets)
    lengths = np.asarray(lengths)

    # Circular mean of the ray directions in the XY plane.
    direction_angles = (
        np.rad2deg(
            np.arctan2(directions[:, 1], directions[:, 0])
        ) % 360.0
    )

    mean_angle = circular_mean_deg(direction_angles)

    angular_deviations = np.array([
        circular_difference_deg(a, mean_angle)
        for a in direction_angles
    ])

    # Directional variation within the beam.
    max_direction_deviation = np.max(np.abs(angular_deviations))

    # Project target positions onto the transverse direction.
    # This measures spacing between adjacent rays, independent
    # of their position along the beam direction.
    mean_direction = unit_vector(
        np.mean(directions, axis=0)
    )

    transverse = np.array([
        -mean_direction[1],
        mean_direction[0],
        0.0,
    ])

    transverse = unit_vector(transverse)

    target_positions = targets @ transverse
    target_spacing = np.diff(target_positions)

    # Sort by ray index before evaluating spacing.
    ray_indices = np.array([ray.ray_idx for ray in beam.rays])
    order = np.argsort(ray_indices)
    target_spacing = np.diff(target_positions[order])

    return {
        "beam_idx": beam.beam_idx,
        "gantry_angle": beam.gantry_angle,
        "mean_direction_angle": mean_angle,
        "angle_offset": circular_difference_deg(
            mean_angle, beam.gantry_angle
        ),
        "max_direction_deviation": max_direction_deviation,
        "length_min": lengths.min(),
        "length_max": lengths.max(),
        "target_z_min": targets[:, 2].min(),
        "target_z_max": targets[:, 2].max(),
        "source_z_min": sources[:, 2].min(),
        "source_z_max": sources[:, 2].max(),
        "target_spacing_min": (
            target_spacing.min() if len(target_spacing) else np.nan
        ),
        "target_spacing_max": (
            target_spacing.max() if len(target_spacing) else np.nan
        ),
        "target_spacing_mean": (
            target_spacing.mean() if len(target_spacing) else np.nan
        ),
    }


def main():
    plan = parse_doserad_plan(PLAN_PATH)

    results = [analyze_beam(beam) for beam in plan.beams]

    print("\n" + "=" * 110)
    print("GANTRY-ANGLE AND RAY-CONSISTENCY AUDIT")
    print("=" * 110)

    print(
        "\n"
        f"{'Beam':>4} {'Gantry':>8} {'Ray angle':>10} "
        f"{'Offset':>9} {'Max dev.':>10} "
        f"{'Length range (mm)':>22} "
        f"{'Target Z range (mm)':>23} "
        f"{'Target spacing (mm)':>22}"
    )

    for r in results:
        print(
            f"{r['beam_idx']:4d} "
            f"{r['gantry_angle']:8.1f} "
            f"{r['mean_direction_angle']:10.3f} "
            f"{r['angle_offset']:9.3f} "
            f"{r['max_direction_deviation']:10.6f} "
            f"{r['length_min']:9.3f}–{r['length_max']:9.3f} "
            f"{r['target_z_min']:9.3f}–{r['target_z_max']:9.3f} "
            f"{r['target_spacing_min']:7.3f}–"
            f"{r['target_spacing_max']:7.3f} "
        )

    offsets = np.array([r["angle_offset"] for r in results])
    offsets_mean = circular_mean_deg(offsets)
    offset_deviations = np.array([
        circular_difference_deg(x, offsets_mean)
        for x in offsets
    ])

    max_parallelism_error = max(
        r["max_direction_deviation"] for r in results
    )

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(f"Number of beams: {len(results)}")
    print(
        f"Mean direction-to-gantry offset: "
        f"{offsets_mean:.4f} degrees"
    )
    print(
        f"Maximum offset deviation: "
        f"{np.max(np.abs(offset_deviations)):.6f} degrees"
    )
    print(
        f"Maximum within-beam direction deviation: "
        f"{max_parallelism_error:.6f} degrees"
    )

    print(
        f"Global ray length range: "
        f"{min(r['length_min'] for r in results):.4f}–"
        f"{max(r['length_max'] for r in results):.4f} mm"
    )

    print(
        f"Global target Z range: "
        f"{min(r['target_z_min'] for r in results):.4f}–"
        f"{max(r['target_z_max'] for r in results):.4f} mm"
    )

    print("\nAudit completed.")


if __name__ == "__main__":
    main()