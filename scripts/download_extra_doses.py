#!/usr/bin/env python3
"""Download a broader sample of dose files for one patient.

Uses the existing DoseRADManager. By default downloads one beamlet from
every 4th beam and every 3rd ray (approximately 90 files) so that more
gantry angles and ray positions are represented. Already-cached files
are skipped by huggingface_hub.

Example:
  PYTHONPATH=src python scripts/download_extra_doses.py --patient-id 1ABB006
  PYTHONPATH=src python scripts/download_extra_doses.py --patient-id 1ABB006 --max-files 200
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from synthqa_core.io.huggingface_manager import DoseRADManager
from synthqa_core.io.plan_parser import parse_doserad_plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient-id", default="1ABB006")
    parser.add_argument("--modality", default="proton")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--max-files", type=int, default=120,
                        help="Maximum number of dose files to request")
    parser.add_argument("--beam-stride", type=int, default=3)
    parser.add_argument("--ray-stride", type=int, default=2)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cache_dir = args.cache_dir or (root / "data" / "cache" / "huggingface")
    manager = DoseRADManager(cache_dir=cache_dir)

    # Discover available dose filenames for this patient.
    prefix = f"{args.modality}/training/{args.patient_id}/dose/"
    all_files = manager.get_patient_files(args.patient_id, args.modality)
    dose_names = sorted(
        p[len(prefix):] for p in all_files if p.startswith(prefix) and p.endswith(".mha")
    )
    if not dose_names:
        print("No dose files found in the repository for this patient.", file=sys.stderr)
        return 1
    print(f"Repository contains {len(dose_names)} dose files for {args.patient_id}")

    # Load the plan so we can stride over beams and rays.
    plan_path = cache_dir / args.modality / "training" / args.patient_id / f"{args.patient_id}.json"
    if not plan_path.is_file():
        print(f"Plan not found at {plan_path}; downloading imaging first...")
        manager.download_patient_imaging(args.patient_id, args.modality)
    plan = parse_doserad_plan(plan_path)

    selected = []
    for beam in plan.beams:
        if beam.beam_idx % args.beam_stride != 0:
            continue
        for ray in beam.rays:
            if ray.ray_idx % args.ray_stride != 0:
                continue
            for bl in ray.beamlets:
                name = f"Dose_B{beam.beam_idx}_R{ray.ray_idx}_L{bl.beamlet_idx}.mha"
                if name in dose_names:
                    selected.append(name)
                if len(selected) >= args.max_files:
                    break
            if len(selected) >= args.max_files:
                break
        if len(selected) >= args.max_files:
            break

    if not selected:
        print("No files matched the stride criteria.", file=sys.stderr)
        return 1

    print(f"Requesting {len(selected)} dose file(s)...")
    results = manager.download_selected_doses(
        patient_id=args.patient_id,
        dose_files=selected,
        modality=args.modality,
    )
    print(f"Downloaded / cached {len(results)} file(s).")
    print("Re-run scan_available_beamlets.py to see bone-path coverage.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
