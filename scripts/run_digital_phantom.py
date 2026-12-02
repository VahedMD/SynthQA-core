#!/usr/bin/env python3
"""Digital bone-slab localization test (manuscript Sections 2.1 and 3.1).

Builds the 100³ phantom, applies Model B, marches a grid of rays along Z
with the on-demand WEPL pathway, reconstructs the dose-error map via Eq. 7,
and reports Dice / sensitivity / specificity at the 95th-percentile threshold.

  PYTHONPATH=src python scripts/run_digital_phantom.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from synthqa_core.calibration.doserad_materials import load_doserad_materials
from synthqa_core.phantom.digital_bone_slab import (
    apply_model_b_to_phantom,
    create_digital_bone_slab,
)
from synthqa_core.risk.wepl_dose_gradient import (
    compute_risk_profile,
    reconstruct_perturbed_dose,
)
from synthqa_core.surrogates.ray_spr import SPRCache
from synthqa_core.surrogates.ray_wepl_on_demand import process_plan_rays_on_demand
from synthqa_core.surrogates.siddon import SiddonGeometry


def dice_sensitivity_specificity(pred: np.ndarray, ref: np.ndarray) -> tuple[float, float, float]:
    pred = pred.astype(bool)
    ref = ref.astype(bool)
    tp = np.count_nonzero(pred & ref)
    fp = np.count_nonzero(pred & ~ref)
    fn = np.count_nonzero(~pred & ref)
    tn = np.count_nonzero(~pred & ~ref)
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return dice, sens, spec


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    materials_path = root / "data" / "reference" / "doserad2026_geant4_materials.json"
    if not materials_path.is_file():
        print(f"ERROR: materials not found: {materials_path}", file=sys.stderr)
        return 1

    print("Building digital bone-slab phantom...")
    phantom = create_digital_bone_slab()
    sct_hu = apply_model_b_to_phantom(phantom)
    materials = load_doserad_materials(materials_path)
    geometry = phantom.geometry

    # Synthetic plan: a grid of rays along +Z covering the field.
    # We reuse the on-demand pathway by constructing a minimal plan-like object.
    # For simplicity, call the ray functions directly for a regular grid.
    from synthqa_core.io.plan_parser import DoseRADPlan, Beam, Ray, Beamlet

    beams = []
    ray_idx = 0
    # Sample every 4th voxel in Y and X to keep runtime modest.
    for iy in range(5, 95, 1):
        for ix in range(5, 95, 1):
            source = np.array([ix * 2.0 + 1.0, iy * 2.0 + 1.0, 0.0])
            target = np.array([ix * 2.0 + 1.0, iy * 2.0 + 1.0, 200.0])
            beamlet = Beamlet(beamlet_idx=0, energy_mev=150.0)
            ray = Ray(
                ray_idx=ray_idx,
                ray_source=tuple(source),
                ray_target=tuple(target),
                beamlets=(beamlet,),
            )
            beams.append(ray)
            ray_idx += 1

    # beams list already contains Ray objects.
    all_rays = beams
    plan = DoseRADPlan(
        iso_center=(0.0, 0.0, 0.0),
        beams=(Beam(beam_idx=0, gantry_angle=0.0, rays=tuple(all_rays)),),
    )

    print(f"Processing {len(all_rays)} rays...")
    cache = SPRCache()
    results = process_plan_rays_on_demand(
        plan,
        phantom.hu,
        sct_hu,
        geometry,
        materials,
        cache=cache,
        include_cumulative=True,
        include_spr_samples=False,
    )

    # Accumulate risk and |ΔD| into volumes (max-projection into voxels).
    risk_vol = np.zeros(phantom.hu.shape, dtype=np.float64)
    abs_ddose_vol = np.zeros(phantom.hu.shape, dtype=np.float64)

    for r in results:
        profile = compute_risk_profile(
            r,
            phantom.dose_ref,
            geometry,
            smooth_sigma_mm=None,
        )
        d_sct = reconstruct_perturbed_dose(
            profile.path_mm,
            profile.dose,
            profile.cumulative_delta_wepl_mm,
        )
        abs_dd = np.abs(d_sct - profile.dose)
        idx = r.segments.indices_zyx
        n = min(len(idx), len(profile.risk))
        for k in range(n):
            z, y, x = int(idx[k, 0]), int(idx[k, 1]), int(idx[k, 2])
            if 0 <= z < risk_vol.shape[0] and 0 <= y < risk_vol.shape[1] and 0 <= x < risk_vol.shape[2]:
                risk_vol[z, y, x] = max(risk_vol[z, y, x], float(profile.risk[k]))
                if np.isfinite(abs_dd[k]):
                    abs_ddose_vol[z, y, x] = max(abs_ddose_vol[z, y, x], float(abs_dd[k]))

    # 95th-percentile binarization.
    def p95_mask(vol: np.ndarray) -> np.ndarray:
        finite = vol[np.isfinite(vol) & (vol > 0)]
        if finite.size == 0:
            return np.zeros_like(vol, dtype=bool)
        thr = np.percentile(finite, 95)
        return vol >= thr

    risk_bin = p95_mask(risk_vol)
    dose_bin = p95_mask(abs_ddose_vol)
    dice, sens, spec = dice_sensitivity_specificity(risk_bin, dose_bin)

    print()
    print("Digital phantom localization (Model B)")
    print("-" * 50)
    print(f"Rays processed:     {len(results)}")
    print(f"Risk volume max:    {np.nanmax(risk_vol):.4e}")
    print(f"|ΔD| volume max:    {np.nanmax(abs_ddose_vol):.4e}")
    print(f"Dice (95th pct):    {dice:.3f}")
    print(f"Sensitivity:        {sens:.3f}")
    print(f"Specificity:        {spec:.3f}")
    print()
    print("Manuscript reference (Section 3.1): Dice 0.939, sens 0.920, spec 0.998")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
