#!/usr/bin/env python3
"""Build sampled-beamlet risk profiles and sparse CT-grid risk maps.

For each selected expansion patient and one perturbation model, this script
computes R(s)=|cumulative ΔWEPL(s)|*|dD_ref/ds| along every available
DoseRAD beamlet ray. Segment contributions are mapped directly to their
Siddon CT voxels and aggregated into sparse max/mean maps.

The maps are sampled-beamlet risk representations. They are not full
treatment-plan dose/risk maps: no fluence or monitor-unit weighting is
available/applied, and the score is not a calibrated absolute dose-error
prediction.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from synthqa_core.calibration.doserad_materials import load_doserad_materials
from synthqa_core.cohorts.expansion import KNOWN_METAL
from synthqa_core.cohorts.stratified import stratified_patient_ids
from synthqa_core.io.image_loader import load_image
from synthqa_core.io.plan_parser import parse_doserad_plan
from synthqa_core.risk.spatial_map import aggregate_segment_risks
from synthqa_core.risk.wepl_dose_gradient import (
    actual_range_shift_mm,
    compute_risk_profile,
    extract_r80_with_status,
    predicted_range_shift_mm,
)
from synthqa_core.surrogates.perturbation import apply_model_a, apply_model_b, apply_model_c
from synthqa_core.surrogates.ray_spr import SPRCache
from synthqa_core.surrogates.ray_wepl_on_demand import process_plan_rays_on_demand
from synthqa_core.surrogates.siddon import SiddonGeometry


DOSE_RE = re.compile(r"Dose_B(\d+)_R(\d+)_L(\d+)\.mha$", re.IGNORECASE)
CSV_FIELDS = [
    "patient_id", "anatomical_region", "model", "beam", "ray", "beamlet",
    "energy_mev", "risk_status", "n_segments", "n_finite_risk_samples",
    "max_abs_delta_wepl_mm", "max_abs_dose_gradient", "risk_max",
    "risk_argmax_path_mm", "delta_wepl_at_risk_max_mm",
    "dose_gradient_at_risk_max", "r80_ref_mm", "r80_status",
    "delta_r_pred_mm", "delta_r_finite_map_mm", "elapsed_patient_ms",
]


def _selected_patients(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    selected = [
        r for r in rows
        if str(r.get("selected", "")).strip().lower() in {"true", "1", "yes"}
    ]
    ids = [r.get("patient_id", "") for r in selected]
    if len(ids) != 30 or len(set(ids)) != 30:
        raise ValueError(f"Expected 30 unique selected patients; found {len(ids)}")
    if set(ids) & set(stratified_patient_ids()):
        raise ValueError("Expansion manifest overlaps the frozen stratified cohort")
    if set(ids) & set(KNOWN_METAL):
        raise ValueError("Expansion manifest contains a known metal-artifact patient")
    if any(str(r.get("metal_status", "")).strip().lower() == "metal" for r in selected):
        raise ValueError("Expansion manifest contains a metal-artifact patient")
    return selected


def _apply_model(ct_hu: np.ndarray, model: str) -> np.ndarray:
    if model == "A":
        return apply_model_a(ct_hu)
    if model == "B":
        return apply_model_b(ct_hu)
    return apply_model_c(ct_hu, seed=42)


def _finite_max_abs(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.abs(arr[np.isfinite(arr)])
    return float(np.max(finite)) if finite.size else float("nan")


def _save_sparse_map(
    path: Path,
    sparse_map,
    *,
    patient_id: str,
    model: str,
    ct_image: dict,
    smooth_sigma_mm: float | None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        shape_zyx=np.asarray(sparse_map.shape_zyx, dtype=np.int32),
        flat_indices=sparse_map.flat_indices,
        risk_max=sparse_map.risk_max,
        risk_mean=sparse_map.risk_mean,
        n_contributors=sparse_map.n_contributors,
        origin_xyz=np.asarray(ct_image["origin_xyz"], dtype=np.float64),
        spacing_xyz=np.asarray(ct_image["spacing_xyz"], dtype=np.float64),
        direction=np.asarray(ct_image["direction"], dtype=np.float64),
        patient_id=np.asarray(patient_id),
        model=np.asarray(model),
        smooth_sigma_mm=np.asarray(
            np.nan if smooth_sigma_mm is None else smooth_sigma_mm,
            dtype=np.float64,
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/huggingface"))
    parser.add_argument("--cohort-manifest", type=Path,
                        default=Path("outputs/reproducibility/expansion_cohort_manifest_v2.csv"))
    parser.add_argument("--model", choices=["A", "B", "C"], required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/risk_maps"))
    parser.add_argument("--materials", type=Path, default=None)
    parser.add_argument("--smooth-sigma-mm", type=float, default=None,
                        help="Optional dose-profile smoothing before differentiation")
    parser.add_argument("--max-patients", type=int, default=None,
                        help="Optional smoke-test limit; omit for all 30 patients")
    args = parser.parse_args()

    if args.smooth_sigma_mm is not None and args.smooth_sigma_mm < 0:
        parser.error("--smooth-sigma-mm must be non-negative")
    if not args.cohort_manifest.is_file():
        print(f"ERROR: cohort manifest not found: {args.cohort_manifest}", file=sys.stderr)
        return 1

    root = Path(__file__).resolve().parents[1]
    materials_path = args.materials or (
        root / "data" / "reference" / "doserad2026_geant4_materials.json"
    )
    if not materials_path.is_file():
        print(f"ERROR: materials not found: {materials_path}", file=sys.stderr)
        return 1

    try:
        patients = _selected_patients(args.cohort_manifest)
    except (ValueError, KeyError) as exc:
        print(f"ERROR: invalid expansion manifest: {exc}", file=sys.stderr)
        return 1
    if args.max_patients is not None:
        if args.max_patients < 1:
            parser.error("--max-patients must be positive")
        patients = patients[:args.max_patients]

    materials = load_doserad_materials(materials_path)
    model_dir = args.output_dir / f"model_{args.model}"
    model_dir.mkdir(parents=True, exist_ok=True)
    ray_rows: list[dict] = []
    patient_rows: list[dict] = []

    for rec in patients:
        patient_id = rec["patient_id"]
        patient_dir = args.cache_dir / "proton" / "training" / patient_id
        ct_path = patient_dir / "image" / "ct.mha"
        plan_path = patient_dir / f"{patient_id}.json"
        dose_dir = patient_dir / "dose"
        t0 = time.perf_counter()

        if not ct_path.is_file() or not plan_path.is_file() or not dose_dir.is_dir():
            reason = (
                "missing_ct" if not ct_path.is_file()
                else "missing_plan" if not plan_path.is_file()
                else "missing_dose_dir"
            )
            patient_rows.append({
                "patient_id": patient_id, "model": args.model,
                "patient_status": "incomplete", "status_reason": reason,
                "n_plan_beamlets": 0, "n_dose_files": 0,
                "n_matched_beamlets": 0, "n_map_voxels": 0,
                "elapsed_patient_ms": (time.perf_counter() - t0) * 1000.0,
            })
            continue

        ct_image = load_image(ct_path)
        ct_hu = ct_image["array"]
        sct_hu = _apply_model(ct_hu, args.model)
        plan = parse_doserad_plan(plan_path)
        geometry = SiddonGeometry.from_metadata(ct_image)
        cache = SPRCache()
        ray_results = process_plan_rays_on_demand(
            plan, ct_hu, sct_hu, geometry, materials,
            cache=cache, include_cumulative=True, include_spr_samples=True,
        )
        result_index = {
            (r.beam_idx, r.ray_idx, r.beamlet_idx): r for r in ray_results
        }

        dose_paths = sorted(dose_dir.glob("Dose_B*_R*_L*.mha"))
        contributions: list[tuple[np.ndarray, np.ndarray]] = []
        matched = 0
        patient_ray_rows: list[dict] = []

        for dose_path in dose_paths:
            match = DOSE_RE.search(dose_path.name)
            if match is None:
                continue
            beam, ray, beamlet = (int(match.group(i)) for i in (1, 2, 3))
            result = result_index.get((beam, ray, beamlet))
            if result is None:
                continue

            dose_image = load_image(dose_path)
            dose_geometry = SiddonGeometry.from_metadata(dose_image)
            profile = compute_risk_profile(
                result, dose_image["array"], dose_geometry,
                smooth_sigma_mm=args.smooth_sigma_mm,
            )
            risk = np.asarray(profile.risk, dtype=np.float64)
            finite = np.isfinite(risk)
            matched += 1
            contributions.append((result.segments.indices_zyx, risk))

            if np.any(finite):
                finite_indices = np.flatnonzero(finite)
                peak_i = int(finite_indices[np.argmax(risk[finite])])
                risk_max = float(risk[peak_i])
                risk_path = float(profile.path_mm[peak_i])
                delta_peak = float(profile.cumulative_delta_wepl_mm[peak_i])
                grad_peak = float(profile.dose_gradient[peak_i])
                risk_status = "ok"
                n_finite = int(np.count_nonzero(finite))
            else:
                risk_max = risk_path = delta_peak = grad_peak = float("nan")
                risk_status = "no_finite_risk_samples"
                n_finite = 0

            r80, r80_status = extract_r80_with_status(
                profile.path_mm, profile.dose
            )
            dr_pred = predicted_range_shift_mm(profile, spr_ref=result.ct_spr)
            dr_finite = actual_range_shift_mm(profile)
            row = {
                "patient_id": patient_id,
                "anatomical_region": rec.get("anatomical_region", ""),
                "model": args.model,
                "beam": beam, "ray": ray, "beamlet": beamlet,
                "energy_mev": result.energy_mev,
                "risk_status": risk_status,
                "n_segments": profile.n_samples,
                "n_finite_risk_samples": n_finite,
                "max_abs_delta_wepl_mm": _finite_max_abs(
                    profile.cumulative_delta_wepl_mm
                ),
                "max_abs_dose_gradient": _finite_max_abs(profile.dose_gradient),
                "risk_max": risk_max,
                "risk_argmax_path_mm": risk_path,
                "delta_wepl_at_risk_max_mm": delta_peak,
                "dose_gradient_at_risk_max": grad_peak,
                "r80_ref_mm": r80,
                "r80_status": r80_status,
                "delta_r_pred_mm": dr_pred,
                "delta_r_finite_map_mm": dr_finite,
                "elapsed_patient_ms": "",
            }
            patient_ray_rows.append(row)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        for row in patient_ray_rows:
            row["elapsed_patient_ms"] = elapsed_ms
        ray_rows.extend(patient_ray_rows)

        sparse_map = aggregate_segment_risks(
            tuple(int(v) for v in ct_hu.shape), contributions
        )
        map_path = model_dir / f"{patient_id}_risk_map.npz"
        _save_sparse_map(
            map_path, sparse_map, patient_id=patient_id, model=args.model,
            ct_image=ct_image, smooth_sigma_mm=args.smooth_sigma_mm,
        )
        patient_rows.append({
            "patient_id": patient_id,
            "model": args.model,
            "patient_status": "ok",
            "status_reason": "",
            "n_plan_beamlets": len(ray_results),
            "n_dose_files": len(dose_paths),
            "n_matched_beamlets": matched,
            "n_map_voxels": sparse_map.n_voxels,
            "elapsed_patient_ms": elapsed_ms,
            "risk_map_file": str(map_path),
        })
        print(
            f"{patient_id}: {matched}/{len(dose_paths)} dose beamlets, "
            f"{sparse_map.n_voxels} mapped voxels, {elapsed_ms/1000:.1f} s"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ray_csv = args.output_dir / f"expansion_ray_risk_{args.model}.csv"
    with ray_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(ray_rows)

    patient_csv = args.output_dir / f"expansion_patient_risk_{args.model}.csv"
    patient_fields = [
        "patient_id", "model", "patient_status", "status_reason",
        "n_plan_beamlets", "n_dose_files", "n_matched_beamlets",
        "n_map_voxels", "elapsed_patient_ms", "risk_map_file",
    ]
    with patient_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=patient_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(patient_rows)

    metadata = {
        "model": args.model,
        "cohort_manifest": str(args.cohort_manifest),
        "selected_patient_count": len(patients),
        "metric": "abs(cumulative_delta_wepl_mm) * abs(dose_gradient_per_mm)",
        "spatial_mapping": "each Siddon segment contribution assigned to its CT voxel index",
        "aggregation": {
            "risk_max": "maximum finite sampled-beamlet segment risk in the voxel",
            "risk_mean": "arithmetic mean of finite sampled-beamlet segment risks in the voxel",
            "n_contributors": "number of finite Siddon segment contributions in the voxel",
        },
        "fluence_or_mu_weighting": False,
        "interpretation": (
            "sampled-beamlet risk localization map; not a full treatment-plan "
            "dose/risk map and not a calibrated absolute dose-error prediction"
        ),
        "dose_smoothing_sigma_mm": args.smooth_sigma_mm,
        "unmapped_voxels": "not stored in sparse maps; dense expansion fills them with NaN",
        "range_shift_definitions": {
            "delta_r_pred_mm": "first-order: -ΔWEPL(R80_ref) / SPR_ref(R80_ref); NaN if R80 or valid positive SPR unavailable",
            "delta_r_finite_map_mm": "analytical remapping: R80(D_ref(z + ΔWEPL(z))) - R80(D_ref); not an independent Monte Carlo recalculation",
        },
    }
    (args.output_dir / f"risk_map_metadata_{args.model}.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print()
    print(f"Ray-level risk: {ray_csv} ({len(ray_rows)} records)")
    print(f"Patient summary: {patient_csv}")
    print(f"Sparse maps: {model_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
