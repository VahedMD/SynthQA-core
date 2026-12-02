#!/usr/bin/env python3
"""Compute the WEPL–dose-gradient risk profile for one or more beamlets.

Uses the on-demand ray pathway (CT and an optional sCT) and the reference
Geant4 dose for the selected beamlet(s).

Example (identical CT/sCT, first beamlet of the plan):
  PYTHONPATH=src python scripts/compute_beamlet_risk.py \\
      --patient-dir /path/to/1ABB006 \\
      --dose-dir /path/to/1ABB006/dose

Select a specific beamlet:
  PYTHONPATH=src python scripts/compute_beamlet_risk.py \\
      --patient-dir /path/to/1ABB006 \\
      --dose-dir /path/to/1ABB006/dose \\
      --beam 0 --ray 0 --beamlet 0

Limit the number of beamlets processed:
  PYTHONPATH=src python scripts/compute_beamlet_risk.py \\
      --patient-dir /path/to/1ABB006 \\
      --dose-dir /path/to/1ABB006/dose \\
      --max-beamlets 5
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from synthqa_core.calibration.doserad_materials import load_doserad_materials
from synthqa_core.io.image_loader import load_image
from synthqa_core.io.plan_parser import DoseRADPlan, parse_doserad_plan
from synthqa_core.risk.wepl_dose_gradient import (
    compute_risk_profile,
    predicted_range_shift_mm,
    actual_range_shift_mm,
    classify_risk_tier,
)
from synthqa_core.surrogates.perturbation import (
    apply_global_hu_offset,
    apply_slab_hu_offset,
    apply_model_a,
    apply_model_b,
)
from synthqa_core.surrogates.ray_spr import SPRCache
from synthqa_core.surrogates.ray_wepl_on_demand import process_plan_rays_on_demand
from synthqa_core.surrogates.siddon import SiddonGeometry


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient-dir", type=Path, required=True)
    parser.add_argument("--patient-id", default="1ABB006")
    parser.add_argument("--dose-dir", type=Path, required=True,
                        help="Directory containing Dose_B*_R*_L*.mha files")
    parser.add_argument("--sct", type=Path, default=None,
                        help="sCT MHA (default: use CT as sCT)")
    parser.add_argument("--perturb-hu", type=float, default=None,
                        help="Global HU offset applied to CT to form sCT")
    parser.add_argument("--perturb-slab", nargs=4, metavar=("AXIS", "START", "STOP", "DELTA"),
                        help="Slab perturbation: axis (0=Z,1=Y,2=X) start stop delta_hu")
    parser.add_argument("--model", choices=["A", "B"], default=None,
                        help="Manuscript error model: A = +50 HU global; B = -200 HU where HU>300")
    parser.add_argument("--materials", type=Path, default=None)
    parser.add_argument("--beam", type=int, default=None)
    parser.add_argument("--ray", type=int, default=None)
    parser.add_argument("--beamlet", type=int, default=None)
    parser.add_argument("--max-beamlets", type=int, default=1,
                        help="Maximum number of beamlets to process")
    parser.add_argument("--smooth-sigma-mm", type=float, default=None,
                        help="Optional Gaussian smoothing width before differentiation")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    patient_dir = args.patient_dir.resolve()
    patient_id = args.patient_id
    dose_dir = args.dose_dir.resolve()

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
        (dose_dir, "Dose directory"),
    ):
        if not path.exists():
            print(f"ERROR: {label} not found: {path}", file=sys.stderr)
            return 1

    ct_image = load_image(ct_path)
    ct_hu = ct_image["array"]
    n_flags = sum([
        args.sct is not None,
        args.perturb_hu is not None,
        args.perturb_slab is not None,
        args.model is not None,
    ])
    if n_flags > 1:
        print("ERROR: specify at most one of --sct, --perturb-hu, --perturb-slab, --model",
              file=sys.stderr)
        return 1
    if args.sct is not None:
        sct_image = load_image(args.sct)
        sct_hu = sct_image["array"]
        if sct_hu.shape != ct_hu.shape:
            print("ERROR: sCT shape does not match CT", file=sys.stderr)
            return 1
        print("sCT source: external file")
    elif args.model == "A":
        sct_hu = apply_model_a(ct_hu)
        print("sCT source: Model A (+50 HU global)")
    elif args.model == "B":
        sct_hu = apply_model_b(ct_hu)
        print("sCT source: Model B (-200 HU where HU > 300)")
    elif args.perturb_hu is not None:
        sct_hu = apply_global_hu_offset(ct_hu, args.perturb_hu)
        print(f"sCT source: global HU offset {args.perturb_hu:+.1f}")
    elif args.perturb_slab is not None:
        axis, start, stop, delta = args.perturb_slab
        sct_hu = apply_slab_hu_offset(
            ct_hu, float(delta), int(axis), int(start), int(stop)
        )
        print(f"sCT source: slab axis={axis} [{start}:{stop}) ΔHU={delta}")
    else:
        sct_hu = np.array(ct_hu, copy=True)
        print("sCT source: identical to CT")

    plan = parse_doserad_plan(plan_path)
    materials = load_doserad_materials(materials_path)
    geometry = SiddonGeometry.from_metadata(ct_image)
    cache = SPRCache()

    # Restrict the plan to the requested beamlet(s) if filters are given.
    # We still call the full on-demand pathway so the cache and ray logic
    # are exercised exactly as in production; filtering happens on the results.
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

    selected = results
    if args.beam is not None:
        selected = [r for r in selected if r.beam_idx == args.beam]
    if args.ray is not None:
        selected = [r for r in selected if r.ray_idx == args.ray]
    if args.beamlet is not None:
        selected = [r for r in selected if r.beamlet_idx == args.beamlet]
    selected = selected[: max(args.max_beamlets, 1)]

    if not selected:
        print("No beamlets matched the selection.", file=sys.stderr)
        return 1

    print(f"Processing {len(selected)} beamlet(s)")
    print(f"Dose directory: {dose_dir}")
    print()

    for r in selected:
        fname = DoseRADPlan.dose_filename(r.beam_idx, r.ray_idx, r.beamlet_idx)
        dose_path = dose_dir / fname
        if not dose_path.is_file():
            print(f"  SKIP {fname} (not found)")
            continue

        dose_image = load_image(dose_path)
        dose_geom = SiddonGeometry.from_metadata(dose_image)
        profile = compute_risk_profile(
            r,
            dose_image["array"],
            dose_geom,
            smooth_sigma_mm=args.smooth_sigma_mm,
        )

        finite_risk = profile.risk[np.isfinite(profile.risk)]
        finite_grad = profile.dose_gradient[np.isfinite(profile.dose_gradient)]
        print(f"Beamlet B{r.beam_idx}_R{r.ray_idx}_L{r.beamlet_idx}  "
              f"E={r.energy_mev:.2f} MeV")
        # Diagnostic: HU statistics along the ray (helps interpret Model B).
        idx = r.segments.indices_zyx
        if idx.size:
            ray_hu = ct_hu[idx[:, 0], idx[:, 1], idx[:, 2]]
            bone_mm = float(np.sum(r.segments.lengths_mm[ray_hu > 300]))
            print(f"  ray HU min/max:    {ray_hu.min():.0f} / {ray_hu.max():.0f}")
            print(f"  bone path (>300 HU): {bone_mm:.1f} mm")
        print(f"  segments:          {profile.n_samples}")
        print(f"  ΔWEPL max |Δ|:     {np.max(np.abs(profile.cumulative_delta_wepl_mm)):.4e} mm")
        if finite_grad.size:
            print(f"  |dose gradient| max: {np.max(np.abs(finite_grad)):.4e}")
        if finite_risk.size:
            print(f"  risk max:          {np.max(finite_risk):.4e}")
            print(f"  risk argmax path:  {profile.argmax_path_mm:.2f} mm")
        else:
            print("  risk:              no finite samples")

        # R80 range-shift prediction (Eq. 6) and highest risk tier (Table 2).
        dr = predicted_range_shift_mm(profile)
        if np.isfinite(dr):
            print(f"  ΔR_pred (R80):     {dr:+.3f} mm")
        else:
            print("  ΔR_pred (R80):     unavailable")
        dr_act = actual_range_shift_mm(profile)
        if np.isfinite(dr_act):
            print(f"  ΔR_act  (R80):     {dr_act:+.3f} mm")
            if np.isfinite(dr):
                print(f"  pred − act:        {dr - dr_act:+.3f} mm")
        else:
            print("  ΔR_act  (R80):     unavailable")
        max_abs_grad = float(np.nanmax(np.abs(profile.dose_gradient))) if profile.dose_gradient.size else 0.0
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
        print(f"  highest risk tier: {highest}")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
