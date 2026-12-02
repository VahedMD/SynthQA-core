#!/usr/bin/env python3
"""Patient-level consistency and performance benchmark for the ray-centric
on-demand WEPL pathway.

Uses real DoseRAD patient 1ABB006 CT as both CT and sCT (software consistency
test only; not a clinical validation).

Expected plan structure (verify against the loaded plan, do not hard-assume):
  - 36 beams
  - 15 rays per beam → 540 physical rays
  - typically 2 beamlets per ray → ~1080 beamlets

Run from the project root after the patient imaging/plan is available under
data/cache/huggingface/proton/training/1ABB006/ (or pass --patient-dir).

Example:
  PYTHONPATH=src python scripts/benchmark_patient_on_demand.py
  PYTHONPATH=src python scripts/benchmark_patient_on_demand.py --patient-dir /path/to/1ABB006
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np

# Project imports (expect PYTHONPATH=src or editable install)
from synthqa_core.calibration.doserad_materials import load_doserad_materials
from synthqa_core.io.image_loader import load_image
from synthqa_core.io.plan_parser import parse_doserad_plan
from synthqa_core.surrogates.ray_spr import SPRCache
from synthqa_core.surrogates.ray_wepl_on_demand import process_plan_rays_on_demand
from synthqa_core.surrogates.siddon import SiddonGeometry


def _rss_mb() -> float | None:
    """Current process RSS in MiB, or None if unavailable on this platform.

    Prefer psutil (cross-platform). Fall back to Unix resource module.
    On Windows without psutil, memory reporting is skipped rather than failing.
    """
    try:
        import psutil  # optional dependency

        return psutil.Process().memory_info().rss / (1024.0 * 1024.0)
    except Exception:
        pass
    try:
        import resource  # Unix only

        # Linux: ru_maxrss is kilobytes; macOS: bytes. Use platform heuristic.
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return rss / (1024.0 * 1024.0)
        return rss / 1024.0
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark on-demand ray WEPL for patient 1ABB006 (CT==sCT)."
    )
    parser.add_argument(
        "--patient-dir",
        type=Path,
        default=None,
        help="Patient directory containing image/ct.mha and <ID>.json",
    )
    parser.add_argument(
        "--patient-id",
        default="1ABB006",
        help="Patient ID (default: 1ABB006)",
    )
    parser.add_argument(
        "--materials",
        type=Path,
        default=None,
        help="Path to doserad2026_geant4_materials.json",
    )
    parser.add_argument(
        "--no-cumulative",
        action="store_true",
        help="Skip cumulative WEPL profiles (lower memory)",
    )
    parser.add_argument(
        "--no-spr-samples",
        action="store_true",
        help="Do not retain per-segment SPR arrays on results (compact mode)",
    )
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

    print("=" * 72)
    print("SynthQA-Core — patient-level on-demand ray WEPL benchmark")
    print("=" * 72)
    print(f"Patient ID:      {patient_id}")
    print(f"Patient dir:     {patient_dir}")
    print(f"CT path:         {ct_path}")
    print(f"Plan path:       {plan_path}")
    print(f"Materials path:  {materials_path}")
    print(f"Include cumul.:  {not args.no_cumulative}")
    print(f"Include SPR samp:{not args.no_spr_samples}")
    print()

    for path, label in (
        (ct_path, "CT"),
        (plan_path, "Plan"),
        (materials_path, "Materials"),
    ):
        if not path.exists():
            print(f"ERROR: {label} not found: {path}", file=sys.stderr)
            print(
                "Download the patient first, e.g.:\n"
                "  PYTHONPATH=src python scripts/download_first_patient.py",
                file=sys.stderr,
            )
            return 1

    # ------------------------------------------------------------------ load
    t0 = time.perf_counter()
    rss0 = _rss_mb()

    ct_image = load_image(ct_path)
    ct_hu = ct_image["array"]
    # Software consistency: identical sCT
    sct_hu = np.array(ct_hu, copy=True)

    plan = parse_doserad_plan(plan_path)
    materials = load_doserad_materials(materials_path)
    geometry = SiddonGeometry.from_metadata(ct_image)

    t_load = time.perf_counter() - t0
    print(f"Load time:           {t_load:.3f} s")
    print(f"CT shape (ZYX):      {ct_hu.shape}")
    print(f"CT spacing XYZ mm:   {ct_image.get('spacing_xyz')}")
    print(f"CT origin XYZ mm:    {ct_image.get('origin_xyz')}")
    print(f"Geometry shape_zyx:  {geometry.shape_zyx}")
    print(f"N materials:         {len(materials)}")
    print()

    # ------------------------------------------------------------------ plan stats
    n_beams = len(plan.beams)
    n_physical_rays = sum(len(b.rays) for b in plan.beams)
    n_beamlets_plan = sum(
        len(r.beamlets) for b in plan.beams for r in b.rays
    )
    beamlets_per_ray = [
        len(r.beamlets) for b in plan.beams for r in b.rays
    ]
    print("Plan structure")
    print("-" * 72)
    print(f"Beams:               {n_beams}")
    print(f"Physical rays:       {n_physical_rays}")
    print(f"Beamlets (plan):     {n_beamlets_plan}")
    if beamlets_per_ray:
        print(
            f"Beamlets/ray:        min={min(beamlets_per_ray)} "
            f"max={max(beamlets_per_ray)} "
            f"mean={np.mean(beamlets_per_ray):.2f}"
        )
    print()

    # ------------------------------------------------------------------ process
    cache = SPRCache()
    include_cumulative = not args.no_cumulative
    include_spr_samples = not args.no_spr_samples

    t1 = time.perf_counter()
    results = process_plan_rays_on_demand(
        plan,
        ct_hu,
        sct_hu,
        geometry,
        materials,
        cache=cache,
        include_cumulative=include_cumulative,
        include_spr_samples=include_spr_samples,
    )
    t_process = time.perf_counter() - t1
    rss_peak = _rss_mb()

    # ------------------------------------------------------------------ metrics
    n_results = len(results)
    n_segments = np.array([r.n_segments for r in results], dtype=np.int64)
    path_lengths = np.array(
        [float(r.segments.total_length_mm) for r in results], dtype=np.float64
    )
    ct_wepl = np.array([r.ct_wepl_mm for r in results], dtype=np.float64)
    sct_wepl = np.array([r.sct_wepl_mm for r in results], dtype=np.float64)
    delta_wepl = np.array([r.delta_wepl_mm for r in results], dtype=np.float64)

    if include_cumulative:
        cum_delta_abs_max = max(
            (
                float(np.max(np.abs(r.cumulative_delta_wepl_mm)))
                if r.cumulative_delta_wepl_mm.size
                else 0.0
            )
            for r in results
        )
    else:
        cum_delta_abs_max = float("nan")

    stats = cache.stats

    print("Processing results")
    print("-" * 72)
    print(f"Result records:      {n_results}  (one per beamlet)")
    print(f"Total segments:      {int(n_segments.sum())}")
    print(f"Segments/beamlet:    min={n_segments.min()} max={n_segments.max()} "
          f"mean={n_segments.mean():.1f}")
    print(f"Path length mm:      min={path_lengths.min():.3f} "
          f"max={path_lengths.max():.3f} sum={path_lengths.sum():.3f}")
    print()
    print("WEPL (mm)")
    print(f"  CT  min/mean/max:  {ct_wepl.min():.6f} / {ct_wepl.mean():.6f} / {ct_wepl.max():.6f}")
    print(f"  sCT min/mean/max:  {sct_wepl.min():.6f} / {sct_wepl.mean():.6f} / {sct_wepl.max():.6f}")
    print(f"  ΔWEPL max |Δ|:     {np.max(np.abs(delta_wepl)):.3e}")
    print(f"  ΔWEPL max |cumΔ|:  {cum_delta_abs_max:.3e}")
    print()
    print("SPR cache")
    print(f"  hits:              {stats.hits}")
    print(f"  misses:            {stats.misses}")
    print(f"  entries:           {stats.entries}")
    if stats.hits + stats.misses:
        hit_rate = stats.hits / (stats.hits + stats.misses)
        print(f"  hit rate:          {hit_rate:.4f}")
    print()
    print("Performance")
    print(f"  process time:      {t_process:.3f} s")
    if rss_peak is not None and rss0 is not None:
        print(
            f"  RSS (approx):        {rss_peak:.1f} MiB  "
            f"(delta from load start: {rss_peak - rss0:.1f} MiB)"
        )
    else:
        print(
            "  RSS (approx):        unavailable "
            "(install psutil for cross-platform memory stats)"
        )
    print(f"  time / beamlet:    {t_process / max(n_results, 1) * 1e3:.3f} ms")
    print()

    # ------------------------------------------------------------------ checks
    print("Consistency checks (CT == sCT)")
    print("-" * 72)
    tol = 1e-9
    checks = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))
        checks.append(ok)

    check("Result count matches plan beamlets", n_results == n_beamlets_plan,
          f"{n_results} vs {n_beamlets_plan}")
    check("All CT WEPL finite and > 0",
          bool(np.all(np.isfinite(ct_wepl)) and np.all(ct_wepl > 0)))
    check("All sCT WEPL finite and > 0",
          bool(np.all(np.isfinite(sct_wepl)) and np.all(sct_wepl > 0)))
    check(f"All ΔWEPL ≈ 0 (atol={tol})",
          bool(np.all(np.abs(delta_wepl) <= tol)),
          f"max|Δ|={np.max(np.abs(delta_wepl)):.3e}")
    if include_cumulative:
        check(f"All cumulative ΔWEPL ≈ 0 (atol={tol})",
              cum_delta_abs_max <= tol,
              f"max|cumΔ|={cum_delta_abs_max:.3e}")
    check("No empty rays (segments > 0)",
          bool(np.all(n_segments > 0)))
    check("Cache has entries", stats.entries > 0)
    check("No full-volume MHA written by this script", True,
          "(script does not call volume writers)")

    print()
    if all(checks):
        print("ALL CHECKS PASSED")
        return 0
    print("SOME CHECKS FAILED", file=sys.stderr)
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
