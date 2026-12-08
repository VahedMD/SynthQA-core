#!/usr/bin/env python3
"""Compare WEPL-based dose-profile reconstruction with pyRadPlan HongPB.

This is a beamlet-level method benchmark, not a clinical-plan recalculation.
It uses the same balanced 120 beamlets as the SynthQA expansion analysis by
 default, and resolves only their MC reference dose files from the local cache.

Requires the optional dependency: pip install -e ".[pencilbeam]"
The DoseRAD beam_params.json file is required for the same HU-to-density LUT
used by the published DoseRAD pyRadPlan baseline.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from synthqa_core.io.huggingface_manager import DoseRADManager
from synthqa_core.io.image_loader import load_image
from synthqa_core.calibration.doserad_materials import load_doserad_materials
from synthqa_core.io.plan_parser import parse_doserad_plan
from synthqa_core.pencilbeam.metrics import compare_profiles, fit_reference_scale
from synthqa_core.risk.sampling import select_balanced_120
from synthqa_core.risk.validity import classify_spr_validity, spr_at_depth, validity_qualified_first_order_mm
from synthqa_core.risk.wepl_dose_gradient import (
    compute_risk_profile, extract_r80, predicted_range_shift_mm,
    reconstruct_perturbed_dose,
)
from synthqa_core.surrogates.perturbation import apply_model_a, apply_model_b, apply_model_c
from synthqa_core.surrogates.ray_spr import SPRCache
from synthqa_core.surrogates.ray_wepl_on_demand import process_plan_rays_on_demand
from synthqa_core.surrogates.siddon import SiddonGeometry

LOG = logging.getLogger("synthqa.pencilbeam")


def _load_hlut(beam_params_path: Path) -> np.ndarray:
    with beam_params_path.open("r", encoding="utf-8") as f:
        params = json.load(f)
    try:
        entries = params["hu_to_density"]["entries"]
    except (KeyError, TypeError) as exc:
        raise ValueError("beam_params.json must contain hu_to_density.entries") from exc
    rows = []
    for i, entry in enumerate(entries):
        vals = list(entry.values()) if isinstance(entry, dict) else list(entry)
        if len(vals) < 2:
            raise ValueError(f"Invalid HU LUT entry at index {i}: {entry!r}")
        rows.append((float(vals[0]), float(vals[1])))
    hlut = np.asarray(rows, dtype=np.float64)
    if hlut.ndim != 2 or hlut.shape[0] < 2 or hlut.shape[1] != 2:
        raise ValueError("HU LUT must be an N×2 array of HU and density")
    if not np.all(np.isfinite(hlut)) or np.any(hlut[:, 1] <= 0):
        raise ValueError("HU LUT contains non-finite values or non-positive densities")
    # Preserve the supplied values; sort only by HU for pyRadPlan lookup.
    hlut = hlut[np.argsort(hlut[:, 0], kind="stable")]
    if np.any(np.diff(hlut[:, 0]) <= 0):
        raise ValueError("HU LUT HU coordinates must be strictly increasing")
    return hlut


def _find_raw_beamlet(plan_json: dict, key: tuple[int, int, int]):
    b_id, r_id, l_id = key
    for beam in plan_json["beams"]:
        if int(beam["beam_idx"]) != b_id:
            continue
        for ray in beam["rays"]:
            if int(ray["ray_idx"]) != r_id:
                continue
            for bl in ray["beamlets"]:
                if int(bl["beamlet_idx"]) == l_id:
                    return beam, ray, bl
    raise KeyError(f"Beamlet key {key} is absent from the raw plan JSON")


def _sitk_geometry(image: sitk.Image) -> SiddonGeometry:
    return SiddonGeometry(
        shape_zyx=tuple(reversed(image.GetSize())),
        spacing_xyz=tuple(float(x) for x in image.GetSpacing()),
        origin_xyz=tuple(float(x) for x in image.GetOrigin()),
        direction=tuple(float(x) for x in image.GetDirection()),
    )


def _write_sct_like_ct(ct_path: Path, sct_hu: np.ndarray, output_path: Path) -> None:
    ref = sitk.ReadImage(str(ct_path))
    arr = np.asarray(sct_hu, dtype=np.float32)
    if tuple(reversed(ref.GetSize())) != arr.shape:
        raise ValueError("sCT HU array shape does not match CT image geometry")
    image = sitk.GetImageFromArray(arr)
    image.CopyInformation(ref)
    sitk.WriteImage(image, str(output_path), useCompression=True)


def _build_pb_context(ct_path: Path, beam_params_path: Path):
    try:
        from pyRadPlan import IonPlan, calc_dose_forward
        from pyRadPlan.ct import ct_from_file
        from pyRadPlan.cst import StructureSet
        from pyRadPlan.stf import SteeringInformation
        from pyRadPlan.stf._beam import Beam
        from pyRadPlan.geometry import get_beam_rotation_matrix
        from pyRadPlan.machines import load_from_name
    except ImportError as exc:
        raise RuntimeError(
            'pyRadPlan is required. Install with: pip install -e ".[pencilbeam]"'
        ) from exc

    ct = ct_from_file(str(ct_path))
    cst = StructureSet(vois=[], ct_image=ct)
    cst.create_body_seg()
    machine = load_from_name("protons", "Generic")
    energies = np.asarray(sorted(machine.energies), dtype=np.float64)
    plan = IonPlan(radiation_mode="protons", machine="Generic")
    plan.prop_dose_calc = {
        "engine": "HongPB",
        "dose_grid": {"resolution": ct.resolution},
        "air_offset_correction": True,
        "geometric_lateral_cutoff": 25.0,
        "trace_on_dose_grid": True,
        "hlut": _load_hlut(beam_params_path),
    }
    return ct, cst, plan, machine, energies, (calc_dose_forward, SteeringInformation, Beam, get_beam_rotation_matrix)


def _calculate_pb_beamlet(context, plan_json: dict, key: tuple[int, int, int]):
    ct, cst, pln, machine, machine_energies, api = context
    calc_dose_forward, SteeringInformation, Beam, get_beam_rotation_matrix = api
    beam_json, ray_json, bl_json = _find_raw_beamlet(plan_json, key)
    gantry = float(beam_json["gantry_angle"])
    target = np.asarray(ray_json["ray_target"], dtype=np.float64)
    rotation = get_beam_rotation_matrix(gantry, 0.0)
    sad = float(machine.sad)
    source_bev = np.asarray([0.0, -sad, 0.0])
    source_world = rotation @ source_bev
    requested_energy = float(bl_json["energy"])
    matched_energy = float(machine_energies[np.argmin(np.abs(machine_energies - requested_energy))])
    beam = Beam.model_validate({
        "gantry_angle": gantry,
        "couch_angle": 0.0,
        "radiation_mode": "protons",
        "machine": "Generic",
        "SAD": sad,
        "iso_center": target,
        "source_point_bev": source_bev,
        "source_point": source_world,
        "rays": [{
            "ray_pos_bev": np.zeros(3),
            "ray_pos": np.zeros(3),
            "beamlets": [{"energy": matched_energy}],
        }],
    })
    stf = SteeringInformation(beams=[beam])
    result = calc_dose_forward(ct, cst, stf, pln)
    dose_image = result["physical_dose"]
    if not isinstance(dose_image, sitk.Image):
        raise TypeError("pyRadPlan physical_dose output is not a SimpleITK image")
    return dose_image, requested_energy, matched_energy


def _model_hu(ct_hu: np.ndarray, model: str) -> np.ndarray:
    if model == "A":
        return apply_model_a(ct_hu)
    if model == "B":
        return apply_model_b(ct_hu)
    if model == "C":
        return apply_model_c(ct_hu, seed=42)
    raise ValueError(model)


def _r80_shift(path: np.ndarray, base: np.ndarray, changed: np.ndarray) -> float:
    r0 = extract_r80(path, base)
    r1 = extract_r80(path, changed)
    return float(r1 - r0) if np.isfinite(r0) and np.isfinite(r1) else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache-dir", type=Path, default=Path("data/cache/huggingface"))
    ap.add_argument("--patient-id", default="1THB143")
    ap.add_argument("--model", choices=["A", "B", "C"], required=True)
    ap.add_argument("--sampling", choices=["balanced120", "all"], default="balanced120")
    ap.add_argument("--beam-params", type=Path, required=True,
                    help="DoseRAD dataset beam_params.json containing hu_to_density.entries")
    ap.add_argument("--materials", type=Path, default=Path("data/reference/doserad2026_geant4_materials.json"))
    ap.add_argument("--output-dir", type=Path, default=Path("outputs/pencilbeam"))
    ap.add_argument("--max-beamlets", type=int, default=None,
                    help="Small smoke-test limit; omit for the full selected sample")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.beam_params.is_file():
        ap.error(f"DoseRAD beam parameter file not found: {args.beam_params}")
    if not args.materials.is_file():
        ap.error(f"DoseRAD Geant4 material reference not found: {args.materials}")

    patient_dir = args.cache_dir / "proton" / "training" / args.patient_id
    ct_path = patient_dir / "image" / "ct.mha"
    plan_path = patient_dir / f"{args.patient_id}.json"
    if not ct_path.is_file() or not plan_path.is_file():
        ap.error(f"Patient CT or plan is missing under {patient_dir}")
    with plan_path.open("r", encoding="utf-8") as f:
        raw_plan = json.load(f)
    parsed_plan = parse_doserad_plan(plan_path)
    plan_keys = {
        (int(b.beam_idx), int(r.ray_idx), int(bl.beamlet_idx))
        for b, r, bl in parsed_plan.iter_beamlets()
    }
    keys = sorted(select_balanced_120(plan_keys)) if args.sampling == "balanced120" else sorted(plan_keys)
    if args.max_beamlets is not None:
        if args.max_beamlets < 1:
            ap.error("--max-beamlets must be positive")
        keys = keys[:args.max_beamlets]

    dose_names = [f"Dose_B{b}_R{r}_L{l}.mha" for b, r, l in keys]
    dose_dir = patient_dir / "dose"
    dose_paths = {name: dose_dir / name for name in dose_names if (dose_dir / name).is_file()}
    missing_names = [name for name in dose_names if name not in dose_paths]
    if missing_names and args.offline:
        raise FileNotFoundError(f"Offline mode: missing selected MC reference dose files: {missing_names[:20]}")
    if missing_names:
        manager = DoseRADManager(args.cache_dir)
        downloaded = manager.ensure_selected_doses(args.patient_id, missing_names, modality="proton")
        dose_paths.update(downloaded)
    if len(dose_paths) != len(dose_names):
        raise RuntimeError("Not all requested MC reference dose files were resolved")

    ct_data = load_image(ct_path)
    ct_hu = np.asarray(ct_data["array"])
    sct_hu = _model_hu(ct_hu, args.model)
    geometry = SiddonGeometry.from_metadata(ct_data)
    materials = load_doserad_materials(args.materials)
    wrs = process_plan_rays_on_demand(
        parsed_plan, ct_hu, sct_hu, geometry, materials,
        cache=SPRCache(), include_cumulative=True, include_spr_samples=True,
        beamlet_keys=set(keys),
    )
    wr_index = {(w.beam_idx, w.ray_idx, w.beamlet_idx): w for w in wrs}
    if set(wr_index) != set(keys):
        raise RuntimeError(f"WEPL result key mismatch: expected {len(keys)}, got {len(wr_index)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    t_patient = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="synthqa_pb_") as tmp:
        sct_path = Path(tmp) / f"{args.patient_id}_{args.model}_sct.mha"
        _write_sct_like_ct(ct_path, sct_hu, sct_path)
        pb_ct_context = _build_pb_context(ct_path, args.beam_params)
        pb_sct_context = _build_pb_context(sct_path, args.beam_params)

        for idx, key in enumerate(keys, 1):
            t0 = time.perf_counter()
            b, r, l = key
            LOG.info("[%d/%d] PB calculation B%d R%d L%d", idx, len(keys), b, r, l)
            mc = load_image(dose_paths[f"Dose_B{b}_R{r}_L{l}.mha"])
            mc_geom = SiddonGeometry.from_metadata(mc)
            mc_arr = np.asarray(mc["array"], dtype=np.float64)
            pb_ct_img, requested_e, matched_e = _calculate_pb_beamlet(pb_ct_context, raw_plan, key)
            pb_sct_img, requested_e2, matched_e2 = _calculate_pb_beamlet(pb_sct_context, raw_plan, key)
            if not np.isclose(requested_e, requested_e2) or not np.isclose(matched_e, matched_e2):
                raise RuntimeError("CT and sCT PB energy mismatch")
            pb_ct_arr = sitk.GetArrayFromImage(pb_ct_img).astype(np.float64)
            pb_sct_arr = sitk.GetArrayFromImage(pb_sct_img).astype(np.float64)
            pb_geom = _sitk_geometry(pb_ct_img)
            if pb_ct_img.GetSize() != pb_sct_img.GetSize() or pb_ct_img.GetOrigin() != pb_sct_img.GetOrigin() or pb_ct_img.GetSpacing() != pb_sct_img.GetSpacing() or pb_ct_img.GetDirection() != pb_sct_img.GetDirection():
                raise RuntimeError("pyRadPlan CT and sCT dose grids differ")

            wr = wr_index[key]
            mc_prof = compute_risk_profile(wr, mc_arr, mc_geom)
            pb_ct_prof = compute_risk_profile(wr, pb_ct_arr, pb_geom)
            pb_sct_prof = compute_risk_profile(wr, pb_sct_arr, pb_geom)
            dose_ref = mc_prof.dose
            dose_pb_ct = pb_ct_prof.dose
            dose_pb_sct = pb_sct_prof.dose
            dose_recon = reconstruct_perturbed_dose(
                mc_prof.path_mm, dose_ref, wr.cumulative_delta_wepl_mm
            )
            base_mask = np.isfinite(dose_ref) & np.isfinite(dose_pb_ct) & (dose_ref >= 0.10 * np.nanmax(dose_ref))
            scale = fit_reference_scale(dose_ref, dose_pb_ct, base_mask)
            pb_ct_scaled = scale * dose_pb_ct
            pb_sct_scaled = scale * dose_pb_sct
            delta_pb = pb_sct_scaled - pb_ct_scaled
            delta_recon = dose_recon - dose_ref
            delta_mask = np.isfinite(delta_pb) & np.isfinite(delta_recon) & base_mask
            baseline_metrics = compare_profiles(dose_ref, pb_ct_scaled, base_mask)
            response_metrics = compare_profiles(delta_recon, delta_pb, delta_mask)
            r80_mc = extract_r80(mc_prof.path_mm, dose_ref)
            r80_pb_ct = extract_r80(pb_ct_prof.path_mm, dose_pb_ct)
            r80_pb_sct = extract_r80(pb_sct_prof.path_mm, dose_pb_sct)
            r80_recon = extract_r80(mc_prof.path_mm, dose_recon)
            pb_shift = _r80_shift(pb_sct_prof.path_mm, dose_pb_ct, dose_pb_sct)
            recon_shift = float(r80_recon - r80_mc) if np.isfinite(r80_recon) and np.isfinite(r80_mc) else float("nan")
            first_order = predicted_range_shift_mm(mc_prof, spr_ref=wr.ct_spr)
            spr_r80 = spr_at_depth(mc_prof.path_mm, wr.ct_spr, r80_mc)
            spr_category = classify_spr_validity(spr_r80)
            first_order_valid = validity_qualified_first_order_mm(first_order, spr_r80)
            profile_dir = args.output_dir / "profiles" / f"model_{args.model}"
            profile_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                profile_dir / f"B{b}_R{r}_L{l}.npz",
                path_mm=mc_prof.path_mm,
                delta_wepl_mm=wr.cumulative_delta_wepl_mm,
                spr_ref=wr.ct_spr,
                mc_ct_dose= dose_ref,
                pb_ct_dose_scaled=pb_ct_scaled,
                pb_sct_dose_scaled=pb_sct_scaled,
                wepl_reconstructed_sct_dose=dose_recon,
                delta_pb_dose=delta_pb,
                delta_wepl_reconstructed_dose=delta_recon,
                dose_scale_mc_over_pb_ct=np.asarray(scale),
                requested_energy_mev=np.asarray(requested_e),
                matched_machine_energy_mev=np.asarray(matched_e),
            )
            rows.append({
                "patient_id": args.patient_id, "model": args.model,
                "beam": b, "ray": r, "beamlet": l,
                "requested_energy_mev": requested_e, "matched_machine_energy_mev": matched_e,
                "energy_snap_delta_mev": matched_e - requested_e,
                "n_profile_samples": int(mc_prof.path_mm.size),
                "dose_scale_mc_over_pb_ct": scale,
                "baseline_pb_vs_mc_mae": baseline_metrics["mae"],
                "baseline_pb_vs_mc_nrmse": baseline_metrics["nrmse"],
                "baseline_pb_vs_mc_r80_delta_mm": r80_pb_ct - r80_mc if np.isfinite(r80_pb_ct) and np.isfinite(r80_mc) else float("nan"),
                "SPR_ref_R80": spr_r80,
                "SPR_validity_category": spr_category,
                "first_order_range_shift_raw_mm": first_order,
                "first_order_range_shift_valid_mm": first_order_valid,
                "wepl_reconstructed_range_shift_mm": recon_shift,
                "pencilbeam_range_shift_mm": pb_shift,
                "range_shift_difference_pb_minus_wepl_mm": pb_shift - recon_shift if np.isfinite(pb_shift) and np.isfinite(recon_shift) else float("nan"),
                "delta_dose_response_mae": response_metrics["mae"],
                "delta_dose_response_nrmse": response_metrics["nrmse"],
                "delta_dose_response_pearson_r": response_metrics["pearson_r"],
                "n_delta_dose_samples": response_metrics["n"],
                "elapsed_beamlet_s": time.perf_counter() - t0,
                "status": "ok",
            })

    out_csv = args.output_dir / f"{args.patient_id}_model_{args.model}_{args.sampling}_pencilbeam.csv"
    if rows:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    meta = {
        "patient_id": args.patient_id, "model": args.model, "sampling": args.sampling,
        "n_selected_beamlets": len(keys), "n_successful": len(rows),
        "total_elapsed_s": time.perf_counter() - t_patient,
        "dose_engine": "pyRadPlan HongPB", "machine": "Generic proton",
        "beam_params_file": str(args.beam_params),
        "dose_normalization": "one least-squares CT PB-to-MC scalar per beamlet, reused unchanged for sCT PB",
        "scope": "single-beamlet central-axis profile comparison; not a fluence/MU-weighted treatment-plan dose",
    }
    (args.output_dir / f"{args.patient_id}_model_{args.model}_{args.sampling}_pencilbeam.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    LOG.info("Wrote %s (%d beamlets; %.1f s)", out_csv, len(rows), meta["total_elapsed_s"])
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        LOG.exception("Pencil-beam comparison failed: %s", exc)
        raise
