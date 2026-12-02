#!/usr/bin/env python3
"""Figure 4: local vs effective SPR (Model C, tissue SPR).

Usage:
  python scripts/manuscript/generate_fig4_spr.py \\
      --case-level outputs/reproducibility/stratified_case_level_C.csv \\
      --output outputs/manuscript/figures/fig4_spr.png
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
    parser.add_argument("--output", type=Path, default=Path("fig4_spr.png"))
    args = parser.parse_args()

    with args.case_level.open(newline="", encoding="utf-8") as f:
        rows = [
            r for r in csv.DictReader(f)
            if r.get("status") == "ok"
            and r.get("Effective_SPR_interval")
            and 0.5 < _f(r, "SPR_ref_R80") < 1.5
        ]

    local = np.array([_f(r, "SPR_ref_R80") for r in rows])
    eff = np.array([_f(r, "Effective_SPR_interval") for r in rows])

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    # Panel A: scatter
    axes[0].scatter(local, eff, s=10, alpha=0.5, c="#1f77b4", edgecolors="none")
    lim = [min(local.min(), eff.min()) * 0.95, max(local.max(), eff.max()) * 1.05]
    axes[0].plot(lim, lim, "k--", lw=0.8)
    axes[0].set_xlabel("Local SPR at R80")
    axes[0].set_ylabel("Effective interval SPR")
    axes[0].set_title(f"Local vs effective SPR (n={len(rows)})")
    axes[0].set_aspect("equal", adjustable="box")

    # Panel B: ratio histogram
    ratio = eff / local
    axes[1].hist(ratio, bins=40, color="#1f77b4", alpha=0.7, edgecolor="none")
    axes[1].axvline(1.0, color="k", ls="--", lw=0.8)
    axes[1].set_xlabel("Effective / local SPR")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"Ratio (median {np.nanmedian(ratio):.3f})")

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
