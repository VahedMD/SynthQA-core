#!/usr/bin/env python3
"""Generate Tables 1 and 2 for the manuscript.

Table 1: stratified cohort characteristics.
Table 2: patient-level estimator results (Model C, tissue SPR).

Usage:
  python scripts/manuscript/generate_tables_1_2.py \\
      --case-level outputs/reproducibility/stratified_case_level_C.csv \\
      --output-dir outputs/manuscript/tables
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def _f(row: dict, key: str) -> float:
    v = row.get(key, "")
    try:
        return float(v) if v else np.nan
    except ValueError:
        return np.nan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-level", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/manuscript/tables"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with args.case_level.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # --- Table 1: cohort characteristics ---
    patients = {}
    for r in rows:
        pid = r["patient_id"]
        if pid not in patients:
            patients[pid] = {
                "patient_id": pid,
                "anatomical_region": r["anatomical_region"],
                "metal_status": r["metal_status"],
                "stratum": r["stratum"],
            }
    t1 = args.output_dir / "table1_cohort.csv"
    with t1.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["patient_id", "anatomical_region", "metal_status", "stratum"])
        writer.writeheader()
        for pid in sorted(patients):
            writer.writerow(patients[pid])
    print(f"Wrote {t1} ({len(patients)} patients)")

    # --- Table 2: patient-level results (tissue SPR) ---
    by_pid = defaultdict(list)
    for r in rows:
        if r.get("status") == "ok" and r.get("FiniteMap_mm") and 0.5 < _f(r, "SPR_ref_R80") < 1.5:
            by_pid[r["patient_id"]].append(r)

    t2 = args.output_dir / "table2_patient_results.csv"
    with t2.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "patient_id", "region", "n_rays",
            "FO_median_mm", "FM_median_mm",
            "MedAE_mm", "MAE_mm",
            "SPR_median",
        ])
        for pid in sorted(by_pid):
            recs = by_pid[pid]
            fo = np.array([_f(r, "FirstOrder_mm") for r in recs])
            fm = np.array([_f(r, "FiniteMap_mm") for r in recs])
            err = np.abs(fo - fm)
            spr = np.array([_f(r, "SPR_ref_R80") for r in recs])
            writer.writerow([
                pid, recs[0]["anatomical_region"], len(recs),
                f"{np.nanmedian(fo):+.3f}", f"{np.nanmedian(fm):+.3f}",
                f"{np.nanmedian(err):.3f}", f"{np.nanmean(err):.3f}",
                f"{np.nanmedian(spr):.3f}",
            ])
    print(f"Wrote {t2} ({len(by_pid)} patients)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
