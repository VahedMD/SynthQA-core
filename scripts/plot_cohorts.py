#!/usr/bin/env python3
"""Visualize stratified and expansion cohort composition.

Reads the manifests produced by build_cohort_manifests.py and writes
a summary figure.

Example:
  PYTHONPATH=src python scripts/plot_cohorts.py \\
      --manifest-dir outputs/reproducibility \\
      --output cohort_overview.png
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


def _load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path,
                        default=Path("outputs/reproducibility"))
    parser.add_argument("--output", type=Path, default=Path("cohort_overview.png"))
    args = parser.parse_args()

    strat_csv = args.manifest_dir / "stratified_cohort_manifest.csv"
    exp_csv = args.manifest_dir / "expansion_cohort_manifest_v1.csv"
    exp_json = args.manifest_dir / "expansion_cohort_summary.json"

    if not strat_csv.is_file():
        raise SystemExit(f"Stratified manifest not found: {strat_csv}")

    strat = _load_csv(strat_csv)
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

    # --- Panel 1: stratified stratum counts ---
    strata_order = [
        "thorax_metal", "thorax_non_metal",
        "abdomen_metal", "abdomen_non_metal",
    ]
    strata_labels = ["Thorax\nmetal", "Thorax\nnon-metal",
                     "Abdomen\nmetal", "Abdomen\nnon-metal"]
    counts = Counter(r["stratum"] for r in strat)
    vals = [counts.get(s, 0) for s in strata_order]
    colors = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c"]
    axes[0].bar(strata_labels, vals, color=colors)
    axes[0].set_ylim(0, max(vals) + 1)
    axes[0].set_title(f"Stratified cohort (n={len(strat)})")
    axes[0].set_ylabel("Patients")
    for i, v in enumerate(vals):
        axes[0].text(i, v + 0.1, str(v), ha="center", fontsize=10)

    # --- Panel 2: stratified region × metal ---
    regions = ["thorax", "abdomen"]
    metals = ["metal", "non_metal"]
    matrix = np.zeros((len(regions), len(metals)), dtype=int)
    for r in strat:
        ri = regions.index(r["anatomical_region"])
        mi = metals.index(r["metal_status"])
        matrix[ri, mi] += 1
    im = axes[1].imshow(matrix, cmap="Blues", vmin=0, vmax=4)
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Metal", "Non-metal"])
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(["Thorax", "Abdomen"])
    axes[1].set_title("Stratified cross-tab")
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, str(matrix[i, j]), ha="center", va="center",
                         color="white" if matrix[i, j] > 2 else "black", fontsize=14)
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # --- Panel 3: expansion decision breakdown ---
    if exp_csv.is_file():
        exp = _load_csv(exp_csv)
        selected = sum(1 for r in exp if r["selected"] in ("True", "true", "1"))
        reasons = Counter(r["eligibility_reason"] for r in exp if r["selected"] not in ("True", "true", "1"))
        # Group for display
        labels = ["Selected"]
        values = [selected]
        color_list = ["#2ca02c"]
        for reason, n in reasons.most_common():
            labels.append(reason.replace("_", "\n"))
            values.append(n)
            color_list.append("#aaaaaa")
        axes[2].barh(labels[::-1], values[::-1], color=color_list[::-1])
        axes[2].set_title(f"Expansion decisions (examined={len(exp)})")
        axes[2].set_xlabel("Candidates")
    else:
        axes[2].text(0.5, 0.5, "Expansion manifest\nnot found",
                     ha="center", va="center", transform=axes[2].transAxes)
        axes[2].set_title("Expansion decisions")

    fig.suptitle("Cohort composition", fontsize=13)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=120)
    print(f"Wrote {args.output}")

    # Console summary
    print()
    print("Stratified:")
    for s, lab in zip(strata_order, ["thorax-metal", "thorax-nonmetal",
                                     "abdomen-metal", "abdomen-nonmetal"]):
        print(f"  {lab:20s} {counts.get(s, 0)}")
    if exp_json.is_file():
        summary = json.loads(exp_json.read_text())
        print()
        print("Expansion:")
        print(f"  selected: {summary.get('final_selected_count')}")
        print(f"  examined: {summary.get('candidates_examined')}")
        checks = summary.get("checks", {})
        for k, v in checks.items():
            print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
