#!/usr/bin/env python3
"""Generate case-level estimator results for the frozen 30-patient expansion cohort.

For each patient the script:
1. Loads CT and plan from the local cache (or Hugging Face via DoseRADManager).
2. Applies Model A, Model B, or Model C.
3. Runs the on-demand ray pathway.
4. Uses the frozen balanced 120-beamlet selection by default (or all planned
   beamlets when explicitly requested), resolving only those exact dose files
   from the local cache or Hugging Face.
5. Computes first-order and finite WEPL-mapping estimators plus SPR diagnostics.
5. Writes one row per beamlet to the case-level CSV and optional profile NPZ.

Patients with missing data are retained in the output with a status flag;
they are not silently dropped or replaced.

Example:
  PYTHONPATH=src python scripts/run_expansion_cohort.py \\
      --cache-dir data/cache/huggingface \\
      --model B \\
      --sampling balanced120 \\
      --cohort-manifest outputs/reproducibility/expansion_cohort_manifest_v2.csv \\
      --output outputs/reproducibility/expansion_case_level_B.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

from synthqa_core.calibration.doserad_materials import load_doserad_materials
from synthqa_core.cohorts.expansion import KNOWN_METAL
from synthqa_core.cohorts.stratified import stratified_patient_ids
from synthqa_core.io.image_loader import load_image
from synthqa_core.io.huggingface_manager import DoseRADManager
from synthqa_core.io.plan_parser import parse_doserad_plan
from synthqa_core.risk.sampling import select_balanced_120
from synthqa_core.risk.estimators import compute_estimators
from synthqa_core.risk.wepl_dose_gradient import compute_risk_profile
from synthqa_core.risk.validity import modified_voxel_intersection_to_depth
from synthqa_core.surrogates.perturbation import apply_model_a, apply_model_b, apply_model_c
from synthqa_core.surrogates.ray_spr import SPRCache
from synthqa_core.surrogates.ray_wepl_on_demand import process_plan_rays_on_demand
from synthqa_core.surrogates.siddon import SiddonGeometry


def _patient_dir(cache: Path, patient_id: str) -> Path:
    return cache / "proton" / "training" / patient_id


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path,
                        default=Path("data/cache/huggingface"))
    parser.add_argument("--model", choices=["A", "B", "C"], default="B")
    parser.add_argument("--cohort-manifest", type=Path,
                        default=Path("outputs/reproducibility/expansion_cohort_manifest_v2.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/reproducibility/expansion_case_level_B.csv"))
    parser.add_argument("--materials", type=Path, default=None)
    parser.add_argument("--sampling", choices=["balanced120", "all"],
                        default="balanced120",
                        help="Use the frozen balanced 120-beamlet design (default), or all planned beamlets")
    parser.add_argument("--offline", action="store_true",
                        help="Do not download missing requested dose files")
    parser.add_argument("--max-beamlets", type=int, default=None,
                        help="Optional smoke-test truncation; do not use for manuscript results")
    args = parser.parse_args()

    if not args.cohort_manifest.is_file():
        print(f"ERROR: expansion cohort manifest not found: {args.cohort_manifest}", file=sys.stderr)
        return 1
    with args.cohort_manifest.open(newline="", encoding="utf-8") as mf:
        manifest_rows = list(csv.DictReader(mf))
    cohort_records = [
        {
            "patient_id": r["patient_id"],
            "anatomical_region": r.get("anatomical_region", ""),
            "metal_status": r.get("metal_status", ""),
            "stratum": "expansion",
        }
        for r in manifest_rows
        if str(r.get("selected", "")).strip().lower() in {"true", "1", "yes"}
    ]
    patient_ids = [r["patient_id"] for r in cohort_records]
    if len(patient_ids) != 30 or len(set(patient_ids)) != 30:
        print(f"ERROR: expected 30 unique selected patients; found {len(patient_ids)}", file=sys.stderr)
        return 1

    if set(patient_ids) & set(stratified_patient_ids()):
        print("ERROR: expansion manifest overlaps the frozen stratified cohort", file=sys.stderr)
        return 1
    if set(patient_ids) & set(KNOWN_METAL):
        print("ERROR: expansion manifest contains a known metal-artifact patient", file=sys.stderr)
        return 1
    if any(str(r.get("metal_status", "")).strip().lower() == "metal" for r in cohort_records):
        print("ERROR: expansion manifest contains a metal-artifact patient", file=sys.stderr)
        return 1

    root = Path(__file__).resolve().parents[1]
    materials_path = (
        args.materials
        if args.materials is not None
        else root / "data" / "reference" / "doserad2026_geant4_materials.json"
    )
    if not materials_path.is_file():
        print(f"ERROR: materials not found: {materials_path}", file=sys.stderr)
        return 1

    materials = load_doserad_materials(materials_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "patient_id", "anatomical_region", "metal_status", "stratum",
        "model", "sampling", "n_plan_beamlets", "n_selected_beamlets",
        "n_dose_cached", "n_dose_downloaded",
        "beam", "ray", "beamlet", "energy_mev",
        "status", "status_reason",
        "FirstOrder_mm", "FiniteMap_mm", "RemappedProfile_mm",
        "InverseVsProfile_mm", "Linearization_Error_mm",
        "Linearization_Relative_Error",
        "R80_ref_mm", "R80_finite_map_mm", "DeltaWEPL_R80_mm",
        "SPR_ref_R80", "SPR_sct_R80", "SPR_ref_min_path",
        "Low_SPR_path_flag", "SPR_validity_regime",
        "ModelB_modified_voxel_intersection_to_R80",
        "ModelB_modified_segment_count_to_R80", "ModelB_exposure_class",
        "Effective_SPR_interval",
        "Effective_to_Local_SPR_Ratio",
        "Effective_SPR_interval_length_mm",
        "SPR_interval_mean", "SPR_interval_min", "SPR_interval_max",
        "SPR_interval_std", "SPR_interval_CV",
        "Time_ms", "r80_status",
    ]

    rows: list[dict] = []
    patient_summaries: list[dict] = []
    dose_manager: DoseRADManager | None = None
    for rec in cohort_records:
        pid = rec["patient_id"]
        pdir = _patient_dir(args.cache_dir, pid)
        ct_path = pdir / "image" / "ct.mha"
        plan_path = pdir / f"{pid}.json"
        dose_dir = pdir / "dose"

        base = {
            "patient_id": pid,
            "anatomical_region": rec["anatomical_region"],
            "metal_status": rec["metal_status"],
            "stratum": rec["stratum"],
            "model": args.model,
            "sampling": args.sampling,
        }

        if not ct_path.is_file() or not plan_path.is_file():
            rows.append({**base, "status": "incomplete",
                         "status_reason": "missing_ct_or_plan",
                         **{f: "" for f in fields if f not in base and f not in ("status", "status_reason")}})
            patient_summaries.append({
                "patient_id": pid, "model": args.model, "sampling": args.sampling,
                "patient_status": "incomplete", "status_reason": "missing_ct_or_plan",
                "n_plan_beamlets": 0, "n_selected_beamlets": 0,
                "n_dose_cached": 0, "n_dose_downloaded": 0, "n_processed": 0,
                "elapsed_patient_ms": 0.0,
            })
            print(f"{pid}: missing CT or plan — retained as incomplete")
            continue

        t0 = time.perf_counter()
        ct_image = load_image(ct_path)
        ct_hu = ct_image["array"]
        if args.model == "A":
            sct_hu = apply_model_a(ct_hu)
        elif args.model == "B":
            sct_hu = apply_model_b(ct_hu)
        else:
            sct_hu = apply_model_c(ct_hu, seed=42)
        # Model B modifies exactly the reference-CT voxels with HU > 300.
        model_b_modified_mask = (np.asarray(ct_hu) > 300) if args.model == "B" else None
        plan = parse_doserad_plan(plan_path)
        geometry = SiddonGeometry.from_metadata(ct_image)
        plan_keys = {
            (int(beam.beam_idx), int(ray.ray_idx), int(beamlet.beamlet_idx))
            for beam, ray, beamlet in plan.iter_beamlets()
        }
        selected_keys = (
            select_balanced_120(plan_keys) if args.sampling == "balanced120"
            else set(plan_keys)
        )
        if args.max_beamlets is not None:
            if args.max_beamlets < 1:
                raise ValueError("--max-beamlets must be positive")
            selected_keys = set(sorted(selected_keys)[:args.max_beamlets])
        cache = SPRCache()
        results = process_plan_rays_on_demand(
            plan, ct_hu, sct_hu, geometry, materials,
            cache=cache, include_cumulative=True, include_spr_samples=True,
            beamlet_keys=selected_keys,
        )
        # Match the established cohort-runner convention: Time_ms records
        # the ray/WEPL calculation stage, while elapsed_patient_ms below
        # records the complete patient workflow including dose resolution
        # and dose-profile processing.
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        result_index = {(r.beam_idx, r.ray_idx, r.beamlet_idx): r for r in results}

        # Resolve only the selected beamlet dose files. The directory contents
        # never determine the sampling design: each exact requested filename
        # is checked locally and only cache misses are downloaded.
        dose_dir.mkdir(parents=True, exist_ok=True)
        requested_filenames = {
            key: f"Dose_B{key[0]}_R{key[1]}_L{key[2]}.mha"
            for key in selected_keys
        }
        missing_filenames = [
            name for name in requested_filenames.values()
            if not (dose_dir / name).is_file()
        ]
        if missing_filenames and args.offline:
            raise FileNotFoundError(
                f"{pid}: {len(missing_filenames)} selected dose files are missing "
                f"in offline mode; examples: {sorted(missing_filenames)[:10]}"
            )
        n_dose_downloaded = len(missing_filenames)
        if missing_filenames:
            if dose_manager is None:
                dose_manager = DoseRADManager(cache_dir=args.cache_dir)
            resolved = dose_manager.ensure_selected_doses(
                patient_id=pid,
                dose_files=requested_filenames.values(),
                modality="proton",
            )
        else:
            resolved = {
                name: dose_dir / name for name in requested_filenames.values()
            }
        dose_paths = {
            key: Path(resolved[name]) for key, name in requested_filenames.items()
        }
        unresolved = [str(path) for path in dose_paths.values() if not path.is_file()]
        if unresolved:
            raise FileNotFoundError(
                f"{pid}: selected dose files remain unavailable: {unresolved[:8]}"
            )
        n_dose_cached = len(dose_paths) - n_dose_downloaded

        n_ok = 0
        for (b, r, l), df in sorted(dose_paths.items()):
            wr = result_index.get((b, r, l))
            if wr is None:
                continue
            dose_image = load_image(df)
            dose_geom = SiddonGeometry.from_metadata(dose_image)
            profile = compute_risk_profile(wr, dose_image["array"], dose_geom)
            # SPR samples if present on the result.
            spr_ref = getattr(wr, "ct_spr", None)
            spr_sct = getattr(wr, "sct_spr", None)
            est = compute_estimators(profile, spr_ref, spr_sct)
            if args.model == "B":
                if np.isfinite(est.r80_ref_mm):
                    bone_hit, bone_segment_count = modified_voxel_intersection_to_depth(
                        wr.segments.indices_zyx, wr.segments.lengths_mm,
                        model_b_modified_mask, est.r80_ref_mm,
                    )
                    model_b_exposure = (
                        "bone_affected" if bone_hit else "negative_control"
                    )
                else:
                    bone_hit, bone_segment_count = None, 0
                    model_b_exposure = "unclassifiable"
            else:
                bone_hit, bone_segment_count = None, ""
                model_b_exposure = "not_applicable"
            rows.append({
                **base,
                "n_plan_beamlets": len(plan_keys),
                "n_selected_beamlets": len(selected_keys),
                "n_dose_cached": n_dose_cached,
                "n_dose_downloaded": n_dose_downloaded,
                "beam": b, "ray": r, "beamlet": l,
                "energy_mev": f"{wr.energy_mev:.2f}",
                "status": "ok",
                "status_reason": "",
                "FirstOrder_mm": f"{est.first_order_mm:.4f}" if np.isfinite(est.first_order_mm) else "",
                "FiniteMap_mm": f"{est.finite_map_mm:.4f}" if np.isfinite(est.finite_map_mm) else "",
                "RemappedProfile_mm": f"{est.remapped_profile_mm:.4f}" if np.isfinite(est.remapped_profile_mm) else "",
                "InverseVsProfile_mm": f"{est.inverse_vs_profile_mm:.4f}" if np.isfinite(est.inverse_vs_profile_mm) else "",
                "Linearization_Error_mm": f"{est.linearization_error_mm:.4f}" if np.isfinite(est.linearization_error_mm) else "",
                "Linearization_Relative_Error": f"{est.linearization_relative_error:.4f}" if np.isfinite(est.linearization_relative_error) else "",
                "R80_ref_mm": f"{est.r80_ref_mm:.3f}" if np.isfinite(est.r80_ref_mm) else "",
                "R80_finite_map_mm": f"{est.r80_finite_map_mm:.3f}" if np.isfinite(est.r80_finite_map_mm) else "",
                "DeltaWEPL_R80_mm": f"{est.delta_wepl_r80_mm:.4f}" if np.isfinite(est.delta_wepl_r80_mm) else "",
                "SPR_ref_R80": f"{est.spr_ref_r80:.4f}" if np.isfinite(est.spr_ref_r80) else "",
                "SPR_sct_R80": f"{est.spr_sct_r80:.4f}" if np.isfinite(est.spr_sct_r80) else "",
                "SPR_ref_min_path": f"{est.spr_ref_min_path:.4f}" if np.isfinite(est.spr_ref_min_path) else "",
                "Low_SPR_path_flag": "" if est.low_spr_path_flag is None else str(est.low_spr_path_flag).lower(),
                "SPR_validity_regime": est.spr_validity_regime,
                "ModelB_modified_voxel_intersection_to_R80": "" if bone_hit is None else str(bone_hit).lower(),
                "ModelB_modified_segment_count_to_R80": bone_segment_count,
                "ModelB_exposure_class": model_b_exposure,
                "Effective_SPR_interval": f"{est.effective_spr_interval:.4f}" if np.isfinite(est.effective_spr_interval) else "",
                "Effective_to_Local_SPR_Ratio": f"{est.effective_to_local_spr_ratio:.4f}" if np.isfinite(est.effective_to_local_spr_ratio) else "",
                "Effective_SPR_interval_length_mm": f"{est.interval_length_mm:.3f}" if np.isfinite(est.interval_length_mm) else "",
                "SPR_interval_mean": f"{est.spr_interval_mean:.4f}" if np.isfinite(est.spr_interval_mean) else "",
                "SPR_interval_min": f"{est.spr_interval_min:.4f}" if np.isfinite(est.spr_interval_min) else "",
                "SPR_interval_max": f"{est.spr_interval_max:.4f}" if np.isfinite(est.spr_interval_max) else "",
                "SPR_interval_std": f"{est.spr_interval_std:.4f}" if np.isfinite(est.spr_interval_std) else "",
                "SPR_interval_CV": f"{est.spr_interval_cv:.4f}" if np.isfinite(est.spr_interval_cv) else "",
                "Time_ms": f"{elapsed_ms:.1f}",
                "r80_status": est.r80_status,
            })
            n_ok += 1
        patient_summaries.append({
            "patient_id": pid, "model": args.model, "sampling": args.sampling,
            "patient_status": "ok" if n_ok == len(selected_keys) else "partial",
            "status_reason": "" if n_ok == len(selected_keys) else "selected_beamlet_processing_mismatch",
            "n_plan_beamlets": len(plan_keys), "n_selected_beamlets": len(selected_keys),
            "n_dose_cached": n_dose_cached, "n_dose_downloaded": n_dose_downloaded,
            "n_processed": n_ok, "elapsed_patient_ms": (time.perf_counter() - t0) * 1000.0,
        })
        print(
            f"{pid}: {n_ok}/{len(selected_keys)} selected beamlets processed "
            f"({n_dose_cached} cached, {n_dose_downloaded} downloaded)"
        )

    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    n_patients = len({r["patient_id"] for r in rows})
    n_ok_rows = sum(1 for r in rows if r.get("status") == "ok")
    print()
    patient_output = args.output.with_name(args.output.stem + "_patient_summary.csv")
    if patient_summaries:
        with patient_output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(patient_summaries[0]))
            writer.writeheader()
            writer.writerows(patient_summaries)

    print(f"Wrote {len(rows)} rows ({n_ok_rows} ok) for {n_patients} patients")
    print(f"  {args.output}")
    print(f"  {patient_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
