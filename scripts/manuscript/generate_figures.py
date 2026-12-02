#!/usr/bin/env python3
"""Generate manuscript figures from stratified case-level CSVs.

Usage:
  python scripts/manuscript/generate_figures.py \\
      --model-b outputs/reproducibility/stratified_case_level.csv \\
      --model-c outputs/reproducibility/stratified_case_level_C.csv \\
      --model-a outputs/reproducibility/stratified_case_level_A.csv \\
      --output-dir outputs/manuscript/figures
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})

THORAX_COLOR = "#1f77b4"
ABDOMEN_COLOR = "#ff7f0e"


def _f(row: dict, key: str) -> float:
    v = row.get(key, "")
    try:
        return float(v) if v else np.nan
    except ValueError:
        return np.nan


def load_tissue_spr(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [
        r for r in rows
        if r.get("status") == "ok"
        and r.get("FiniteMap_mm")
        and 0.5 < _f(r, "SPR_ref_R80") < 1.5
    ]


def fig_scatter(models: dict[str, list[dict]], out: Path) -> None:
    """First-order vs finite map scatter for three models."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    titles = {"B": "Model B (bone)", "C": "Model C (realistic)", "A": "Model A (global)"}
    for ax, (name, data) in zip(axes, models.items()):
        fo = np.array([_f(r, "FirstOrder_mm") for r in data])
        fm = np.array([_f(r, "FiniteMap_mm") for r in data])
        colors = [THORAX_COLOR if r["anatomical_region"] == "thorax" else ABDOMEN_COLOR for r in data]
        ax.scatter(fo, fm, c=colors, s=12, alpha=0.6, edgecolors="none")
        lim = max(np.nanmax(np.abs(fo)), np.nanmax(np.abs(fm))) * 1.1
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
        ax.set_xlabel("First-order (mm)")
        ax.set_ylabel("Finite map (mm)")
        ax.set_title(titles[name])
        ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_bland_altman(data: list[dict], out: Path, title: str) -> None:
    """Bland-Altman plot of first-order minus finite map."""
    fo = np.array([_f(r, "FirstOrder_mm") for r in data])
    fm = np.array([_f(r, "FiniteMap_mm") for r in data])
    mean = (fo + fm) / 2
    diff = fo - fm
    bias = np.nanmean(diff)
    sd = np.nanstd(diff)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(mean, diff, s=12, alpha=0.5, c=THORAX_COLOR, edgecolors="none")
    ax.axhline(bias, color="k", lw=1, label=f"bias {bias:+.2f} mm")
    ax.axhline(bias + 1.96 * sd, color="k", ls="--", lw=0.8)
    ax.axhline(bias - 1.96 * sd, color="k", ls="--", lw=0.8)
    ax.set_xlabel("Mean of first-order and finite map (mm)")
    ax.set_ylabel("First-order − finite map (mm)")
    ax.set_title(f"{title} (n={len(data)})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-b", type=Path, required=True)
    parser.add_argument("--model-c", type=Path, required=True)
    parser.add_argument("--model-a", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/manuscript/figures"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    models = {
        "B": load_tissue_spr(args.model_b),
        "C": load_tissue_spr(args.model_c),
        "A": load_tissue_spr(args.model_a),
    }

    fig_scatter(models, args.output_dir / "fig2_scatter.png")
    fig_bland_altman(models["C"], args.output_dir / "fig3_bland_altman_C.png", "Model C")
    fig_bland_altman(models["A"], args.output_dir / "fig3_bland_altman_A.png", "Model A")
    print(f"Figures written to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
