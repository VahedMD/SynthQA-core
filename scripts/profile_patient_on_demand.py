#!/usr/bin/env python3
"""Lightweight cProfile run of the on-demand ray WEPL pathway.

Uses the same patient layout and CT==sCT consistency setup as
benchmark_patient_on_demand.py. Prints the top cumulative callers after
processing the full plan.

Example:
  PYTHONPATH=src python scripts/profile_patient_on_demand.py
  PYTHONPATH=src python scripts/profile_patient_on_demand.py --patient-dir /path/to/1ABB006
"""
from __future__ import annotations

import argparse
import cProfile
import pstats
import sys
from pathlib import Path

import numpy as np

from synthqa_core.calibration.doserad_materials import load_doserad_materials
from synthqa_core.io.image_loader import load_image
from synthqa_core.io.plan_parser import parse_doserad_plan
from synthqa_core.surrogates.ray_spr import SPRCache
from synthqa_core.surrogates.ray_wepl_on_demand import process_plan_rays_on_demand
from synthqa_core.surrogates.siddon import SiddonGeometry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient-dir", type=Path, default=None)
    parser.add_argument("--patient-id", default="1ABB006")
    parser.add_argument("--materials", type=Path, default=None)
    parser.add_argument("--no-cumulative", action="store_true")
    parser.add_argument("--no-spr-samples", action="store_true")
    parser.add_argument("--top", type=int, default=40, help="Number of lines to print")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    patient_id = args.patient_id
    if args.patient_dir is not None:
        patient_dir = args.patient_dir.resolve()
    else:
        patient_dir = (
            root / "data" / "cache" / "huggingface" / "proton" / "training" / patient_id
        )

    ct_path = patient_dir / "image" / "ct.mha"
    plan_path = patient_dir / f"{patient_id}.json"
    materials_path = (
        args.materials
        if args.materials is not None
        else root / "data" / "reference" / "doserad2026_geant4_materials.json"
    )

    for path, label in (
        (ct_path, "CT"),
        (plan_path, "Plan"),
        (materials_path, "Materials"),
    ):
        if not path.exists():
            print(f"ERROR: {label} not found: {path}", file=sys.stderr)
            return 1

    print(f"Profiling patient {patient_id}")
    print(f"  CT:  {ct_path}")
    print(f"  Plan: {plan_path}")

    ct_image = load_image(ct_path)
    ct_hu = ct_image["array"]
    sct_hu = np.array(ct_hu, copy=True)
    plan = parse_doserad_plan(plan_path)
    materials = load_doserad_materials(materials_path)
    geometry = SiddonGeometry.from_metadata(ct_image)
    cache = SPRCache()

    def run() -> None:
        process_plan_rays_on_demand(
            plan,
            ct_hu,
            sct_hu,
            geometry,
            materials,
            cache=cache,
            include_cumulative=not args.no_cumulative,
            include_spr_samples=not args.no_spr_samples,
        )

    profiler = cProfile.Profile()
    profiler.enable()
    run()
    profiler.disable()

    stats = pstats.Stats(profiler)
    stats.sort_stats("cumulative")
    print()
    print(f"Top {args.top} cumulative callers")
    print("-" * 72)
    stats.print_stats(args.top)

    print()
    print("Cache after profiled run")
    print(f"  hits:    {cache.stats.hits}")
    print(f"  misses:  {cache.stats.misses}")
    print(f"  entries: {cache.stats.entries}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
