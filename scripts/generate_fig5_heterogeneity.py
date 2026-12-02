#!/usr/bin/env python3
"""Figure 5: absolute error vs SPR interval CV (Model C, tissue SPR).

Usage:
  python scripts/manuscript/generate_fig5_heterogeneity.py \\
      --case-level outputs/reproducibility/stratified_case_level_C.csv \\
      --output outputs/manuscript/figures/fig5_heterogeneity.png
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "savefig.bbox": "tight"})


def _f(row, key):
    v = row.get(key, "")
    try:
        return float(v) if v else np.nan
    except ValueError:
        return np.nan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-level", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("fig5_heterogeneity.png"))
    args = parser.parse_args()

    with args.case_level.open(newline="", encoding="utf-8") as f:
        rows = [
            r for r in csv.DictReader(f)
            if r.get("status") == "ok"
            and r.get("SPR_interval_CV")
            and 0.5 < _f(r, "SPR_ref_R80") < 1.5
        ]

    cv = np.array([_f(r, "SPR_interval_CV") for r in rows])
    fo = np.array([_f(r, "FirstOrder_mm") for r in rows])
    fm = np.array([_f(r, "FiniteMap_mm") for r in rows])
    abs_err = np.abs(fo - fm)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(cv, abs_err, s=10, alpha=0.5, c="#1f77b4", edgecolors="none")
    ax.set_xlabel("SPR interval coefficient of variation")
    ax.set_ylabel("Absolute first-order error (mm)")
    ax.set_title(f"Error vs SPR heterogeneity (n={len(rows)})")
    # Exploratory Spearman
    from scipy.stats import spearmanr
    mask = np.isfinite(cv) & np.isfinite(abs_err)
    if mask.sum() > 5:
        rho, p = spearmanr(cv[mask], abs_err[mask])
        ax.text(0.95, 0.95, f"Spearman ρ={rho:.2f}\n(exploratory)",
                transform=ax.transAxes, ha="right", va="top", fontsize=8)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
