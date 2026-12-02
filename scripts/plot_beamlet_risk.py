#!/usr/bin/env python3
"""Plot the risk profile for one beamlet and save a PNG.

Example:
  PYTHONPATH=src python scripts/plot_beamlet_risk.py \\
      --patient-dir /path/to/1ABB006 \\
      --dose-dir /path/to/1ABB006/dose \\
      --beam 18 --ray 0 --beamlet 0 \\
      --model B \\
      --output risk_B18_R0_L0.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from synthqa_core.calibration.doserad_materials import load_doserad_materials
from synthqa_core.io.image_loader import load_image
from synthqa_core.io.plan_parser import DoseRADPlan, parse_doserad_plan
from synthqa_core.risk.wepl_dose_gradient import compute_risk_profile
from synthqa_core.surrogates.perturbation import apply_model_a, apply_model_b
from synthqa_core.surrogates.ray_spr import SPRCache
from synthqa_core.surrogates.ray_wepl_on_demand import process_plan_rays_on_demand
from synthqa_core.surrogates.siddon import SiddonGeometry
from synthqa_core.visualization.risk_profile import plot_risk_profile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient-dir", type=Path, required=True)
    parser.add_argument("--patient-id", default="1ABB006")
    parser.add_argument("--dose-dir", type=Path, required=True)
    parser.add_argument("--beam", type=int, required=True)
    parser.add_argument("--ray", type=int, required=True)
    parser.add_argument("--beamlet", type=int, required=True)
    parser.add_argument("--model", choices=["A", "B"], default=None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--materials", type=Path, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    patient_dir = args.patient_dir.resolve()
    dose_dir = args.dose_dir.resolve()
    ct_path = patient_dir / "image" / "ct.mha"
    plan_path = patient_dir / f"{args.patient_id}.json"
    materials_path = (
        args.materials
        if args.materials is not None
        else root / "data" / "reference" / "doserad2026_geant4_materials.json"
    )

    for path, label in (
        (ct_path, "CT"),
        (plan_path, "Plan"),
        (materials_path, "Materials"),
        (dose_dir, "Dose directory"),
    ):
        if not path.exists():
            print(f"ERROR: {label} not found: {path}", file=sys.stderr)
            return 1

    ct_image = load_image(ct_path)
    ct_hu = ct_image["array"]
    if args.model == "A":
        sct_hu = apply_model_a(ct_hu)
    elif args.model == "B":
        sct_hu = apply_model_b(ct_hu)
    else:
        sct_hu = np.array(ct_hu, copy=True)

    plan = parse_doserad_plan(plan_path)
    materials = load_doserad_materials(materials_path)
    geometry = SiddonGeometry.from_metadata(ct_image)
    cache = SPRCache()

    results = process_plan_rays_on_demand(
        plan, ct_hu, sct_hu, geometry, materials,
        cache=cache, include_cumulative=True, include_spr_samples=False,
    )
    match = [
        r for r in results
        if r.beam_idx == args.beam
        and r.ray_idx == args.ray
        and r.beamlet_idx == args.beamlet
    ]
    if not match:
        print("Beamlet not found in plan.", file=sys.stderr)
        return 1
    result = match[0]

    fname = DoseRADPlan.dose_filename(args.beam, args.ray, args.beamlet)
    dose_path = dose_dir / fname
    if not dose_path.is_file():
        print(f"Dose file not found: {dose_path}", file=sys.stderr)
        return 1

    dose_image = load_image(dose_path)
    dose_geom = SiddonGeometry.from_metadata(dose_image)
    profile = compute_risk_profile(result, dose_image["array"], dose_geom)

    title = (
        f"B{args.beam}_R{args.ray}_L{args.beamlet}  "
        f"E={result.energy_mev:.1f} MeV  model={args.model or 'CT'}"
    )
    plot_risk_profile(profile, output=args.output, title=title)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
