#!/usr/bin/env python3
"""Batch WEPL-risk evaluation over all locally available dose files.

Applies Model A or Model B (or a custom HU offset) to the CT, runs the
on-demand ray pathway once, then computes risk, R80 shifts and tier for
every dose file present in --dose-dir. Results are written to CSV.

Example:
  PYTHONPATH=src python scripts/batch_beamlet_risk.py \\
      --patient-dir /path/to/1ABB006 \\
      --dose-dir /path/to/1ABB006/dose \\
      --model A \\
      --output results_model_A.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import numpy as np

from synthqa_core.calibration.doserad_materials import load_doserad_materials
from synthqa_core.io.image_loader import load_image
from synthqa_core.io.plan_parser import parse_doserad_plan
from synthqa_core.risk.wepl_dose_gradient import (
    actual_range_shift_mm,
    classify_risk_tier,
    compute_risk_profile,
    extract_r80_with_status,
    predicted_range_shift_mm,
)
from synthqa_core.surrogates.perturbation import apply_model_a, apply_model_b
from synthqa_core.surrogates.ray_spr import SPRCache
from synthqa_core.surrogates.ray_wepl_on_demand import process_plan_rays_on_demand
from synthqa_core.surrogates.siddon import SiddonGeometry


DOSE_RE = re.compile(r"Dose_B(\d+)_R(\d+)_L(\d+)\.mha$", re.IGNORECASE)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient-dir", type=Path, required=True)
    parser.add_argument("--patient-id", default="1ABB006")
    parser.add_argument("--dose-dir", type=Path, required=True)
    parser.add_argument("--model", choices=["A", "B"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--materials", type=Path, default=None)
    parser.add_argument("--smooth-sigma-mm", type=float, default=None)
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

    print(f"Patient: {args.patient_id}")
    print(f"Model:   {args.model}")
    print(f"Dose dir: {dose_dir}")

    ct_image = load_image(ct_path)
    ct_hu = ct_image["array"]
    if args.model == "A":
        sct_hu = apply_model_a(ct_hu)
    else:
        sct_hu = apply_model_b(ct_hu)

    plan = parse_doserad_plan(plan_path)
    materials = load_doserad_materials(materials_path)
    geometry = SiddonGeometry.from_metadata(ct_image)
    cache = SPRCache()

    print("Running on-demand WEPL for the full plan...")
    results = process_plan_rays_on_demand(
        plan,
        ct_hu,
        sct_hu,
        geometry,
        materials,
        cache=cache,
        include_cumulative=True,
        include_spr_samples=False,
    )
    # Index results by (beam, ray, beamlet).
    result_index = {
        (r.beam_idx, r.ray_idx, r.beamlet_idx): r for r in results
    }

    available = sorted(dose_dir.glob("Dose_B*_R*_L*.mha"))
    if not available:
        print("No dose files found.", file=sys.stderr)
        return 1
    print(f"Found {len(available)} dose file(s)")

    fieldnames = [
        "file",
        "beam",
        "ray",
        "beamlet",
        "energy_mev",
        "n_segments",
        "hu_max",
        "bone_path_mm",
        "delta_wepl_max_mm",
        "delta_r_pred_mm",
        "r80_status",
        "delta_r_act_mm",
        "pred_minus_act_mm",
        "risk_max",
        "risk_argmax_path_mm",
        "highest_tier",
    ]

    rows = []
    for path in available:
        m = DOSE_RE.search(path.name)
        if not m:
            continue
        b, r, l = int(m.group(1)), int(m.group(2)), int(m.group(3))
        key = (b, r, l)
        if key not in result_index:
            print(f"  SKIP {path.name} (not in plan results)")
            continue
        result = result_index[key]

        # Bone-path diagnostic from the CT.
        idx = result.segments.indices_zyx
        if idx.size:
            ray_hu = ct_hu[idx[:, 0], idx[:, 1], idx[:, 2]]
            hu_max = float(ray_hu.max())
            bone_mm = float(np.sum(result.segments.lengths_mm[ray_hu > 300]))
        else:
            hu_max = float("nan")
            bone_mm = 0.0

        dose_image = load_image(path)
        dose_geom = SiddonGeometry.from_metadata(dose_image)
        profile = compute_risk_profile(
            result,
            dose_image["array"],
            dose_geom,
            smooth_sigma_mm=args.smooth_sigma_mm,
        )

        _, r80_status = extract_r80_with_status(profile.path_mm, profile.dose)
        dr_pred = predicted_range_shift_mm(profile)
        dr_act = actual_range_shift_mm(profile)
        diff = (
            dr_pred - dr_act
            if np.isfinite(dr_pred) and np.isfinite(dr_act)
            else float("nan")
        )

        max_abs_grad = (
            float(np.nanmax(np.abs(profile.dose_gradient)))
            if profile.dose_gradient.size
            else 0.0
        )
        tiers = [
            classify_risk_tier(
                abs(float(profile.cumulative_delta_wepl_mm[i])),
                abs(float(profile.dose_gradient[i])),
                max_abs_grad,
            )
            for i in range(profile.n_samples)
            if np.isfinite(profile.dose_gradient[i])
        ]
        highest = max(tiers) if tiers else 0

        rows.append({
            "file": path.name,
            "beam": b,
            "ray": r,
            "beamlet": l,
            "energy_mev": f"{result.energy_mev:.2f}",
            "n_segments": profile.n_samples,
            "hu_max": f"{hu_max:.0f}",
            "bone_path_mm": f"{bone_mm:.1f}",
            "delta_wepl_max_mm": f"{np.max(np.abs(profile.cumulative_delta_wepl_mm)):.4f}",
            "delta_r_pred_mm": f"{dr_pred:.3f}" if np.isfinite(dr_pred) else "",
            "r80_status": r80_status,
            "delta_r_act_mm": f"{dr_act:.3f}" if np.isfinite(dr_act) else "",
            "pred_minus_act_mm": f"{diff:.3f}" if np.isfinite(diff) else "",
            "risk_max": f"{profile.max_risk:.6e}",
            "risk_argmax_path_mm": f"{profile.argmax_path_mm:.2f}",
            "highest_tier": highest,
        })
        print(f"  {path.name}  ΔR_pred={dr_pred:+.2f}  tier={highest}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print()
    print(f"Wrote {len(rows)} rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
