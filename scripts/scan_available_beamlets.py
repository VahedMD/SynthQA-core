#!/usr/bin/env python3
"""List locally available dose files and report bone path length for each.

Helps select beamlets for Model B (cortical-bone underestimation) testing.
Only dose files that exist on disk are examined.

Example:
  PYTHONPATH=src python scripts/scan_available_beamlets.py \\
      --patient-dir /path/to/1ABB006 \\
      --dose-dir /path/to/1ABB006/dose
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

from synthqa_core.io.image_loader import load_image
from synthqa_core.io.plan_parser import parse_doserad_plan
from synthqa_core.surrogates.siddon import SiddonGeometry, siddon_traverse


DOSE_RE = re.compile(r"Dose_B(\d+)_R(\d+)_L(\d+)\.mha$", re.IGNORECASE)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient-dir", type=Path, required=True)
    parser.add_argument("--patient-id", default="1ABB006")
    parser.add_argument("--dose-dir", type=Path, required=True)
    parser.add_argument("--bone-threshold", type=float, default=300.0)
    args = parser.parse_args()

    patient_dir = args.patient_dir.resolve()
    dose_dir = args.dose_dir.resolve()
    ct_path = patient_dir / "image" / "ct.mha"
    plan_path = patient_dir / f"{args.patient_id}.json"

    for path, label in ((ct_path, "CT"), (plan_path, "Plan"), (dose_dir, "Dose dir")):
        if not path.exists():
            print(f"ERROR: {label} not found: {path}", file=sys.stderr)
            return 1

    ct_image = load_image(ct_path)
    ct_hu = ct_image["array"]
    geometry = SiddonGeometry.from_metadata(ct_image)
    plan = parse_doserad_plan(plan_path)

    # Index plan rays for fast lookup.
    ray_lookup = {}
    for beam in plan.beams:
        for ray in beam.rays:
            ray_lookup[(beam.beam_idx, ray.ray_idx)] = (beam, ray)

    available = sorted(dose_dir.glob("Dose_B*_R*_L*.mha"))
    if not available:
        print("No dose files found.", file=sys.stderr)
        return 1

    print(f"Found {len(available)} dose file(s) in {dose_dir}")
    print(f"{'file':<28} {'E(MeV)':>8} {'HU max':>8} {'bone mm':>8}")
    print("-" * 56)

    bone_rays = []
    for path in available:
        m = DOSE_RE.search(path.name)
        if not m:
            continue
        b_idx, r_idx, l_idx = int(m.group(1)), int(m.group(2)), int(m.group(3))
        key = (b_idx, r_idx)
        if key not in ray_lookup:
            print(f"{path.name:<28}  (ray not in plan)")
            continue
        beam, ray = ray_lookup[key]
        # Find the matching beamlet energy.
        energy = None
        for bl in ray.beamlets:
            if bl.beamlet_idx == l_idx:
                energy = bl.energy_mev
                break
        segments = siddon_traverse(ray.ray_source, ray.ray_target, geometry)
        if segments.n_segments == 0:
            print(f"{path.name:<28}  (no intersection)")
            continue
        idx = segments.indices_zyx
        ray_hu = ct_hu[idx[:, 0], idx[:, 1], idx[:, 2]]
        bone_mm = float(np.sum(segments.lengths_mm[ray_hu > args.bone_threshold]))
        e_str = f"{energy:.2f}" if energy is not None else "?"
        print(f"{path.name:<28} {e_str:>8} {ray_hu.max():8.0f} {bone_mm:8.1f}")
        if bone_mm > 0:
            bone_rays.append((path.name, bone_mm))

    print()
    if bone_rays:
        print(f"{len(bone_rays)} file(s) with bone path > 0:")
        for name, mm in bone_rays:
            print(f"  {name}  ({mm:.1f} mm)")
    else:
        print("No available dose file traverses HU > "
              f"{args.bone_threshold:.0f}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
