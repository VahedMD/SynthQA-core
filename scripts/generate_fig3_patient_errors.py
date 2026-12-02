#!/usr/bin/env python3
"""Figure 3: patient-level absolute error distribution (Model C, tissue SPR).

Usage:
  python scripts/manuscript/generate_fig3_patient_errors.py \\
      --case-level outputs/reproducibility/stratified_case_level_C.csv \\
      --output outputs/manuscript/figures/fig3_patient_errors.png
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "savefig.bbox": "tight"})
THORAX = "#1f77b4"
ABDOMEN = "#ff7f0e"


def _f(row, key):
    v = row.get(key, "")
    try:
        return float(v) if v else np.nan
    except ValueError:
        return np.nan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-level", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("fig3_patient_errors.png"))
    args = parser.parse_args()

    with args.case_level.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    by_pid = defaultdict(list)
    for r in rows:
        if r.get("status") == "ok" and r.get("FiniteMap_mm") and 0.5 < _f(r, "SPR_ref_R80") < 1.5:
            by_pid[r["patient_id"]].append(r)

    records = []
    for pid, recs in by_pid.items():
        fo = np.array([_f(r, "FirstOrder_mm") for r in recs])
        fm = np.array([_f(r, "FiniteMap_mm") for r in recs])
        records.append({
            "pid": pid,
            "region": recs[0]["anatomical_region"],
            "medae": np.nanmedian(np.abs(fo - fm)),
        })
    records.sort(key=lambda x: x["medae"])

    fig, ax = plt.subplots(figsize=(6, 4))
    y = np.arange(len(records))
    colors = [THORAX if r["region"] == "thorax" else ABDOMEN for r in records]
    ax.barh(y, [r["medae"] for r in records], color=colors, height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels([r["pid"] for r in records], fontsize=8)
    ax.set_xlabel("Median absolute error (mm)")
    ax.set_title("Patient-level error (Model C, tissue SPR)")
    ax.axvline(0, color="k", lw=0.5)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
