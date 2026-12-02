#!/usr/bin/env python3
"""Generate manuscript tables from stratified case-level CSVs.

Usage:
  python scripts/manuscript/generate_tables.py \\
      --model-b outputs/reproducibility/stratified_case_level.csv \\
      --model-c outputs/reproducibility/stratified_case_level_C.csv \\
      --model-a outputs/reproducibility/stratified_case_level_A.csv \\
      --output-dir outputs/manuscript/tables
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def _f(row: dict, key: str) -> float:
    v = row.get(key, "")
    try:
        return float(v) if v else np.nan
    except ValueError:
        return np.nan


def load_tissue_spr(path: Path) -> list[dict]:
    """Load rows with valid finite map and tissue-like SPR."""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [
        r for r in rows
        if r.get("status") == "ok"
        and r.get("FiniteMap_mm")
        and 0.5 < _f(r, "SPR_ref_R80") < 1.5
    ]


def metrics(rows: list[dict]) -> dict:
    fo = np.array([_f(r, "FirstOrder_mm") for r in rows])
    fm = np.array([_f(r, "FiniteMap_mm") for r in rows])
    err = fo - fm
    return {
        "n": len(rows),
        "MAE_mm": np.nanmean(np.abs(err)),
        "MedAE_mm": np.nanmedian(np.abs(err)),
        "RMSE_mm": np.sqrt(np.nanmean(err ** 2)),
        "Bias_mm": np.nanmean(err),
        "Pearson_r": np.corrcoef(fo, fm)[0, 1] if len(rows) > 1 else np.nan,
        "MaxAbs_mm": np.nanmax(np.abs(err)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-b", type=Path, required=True)
    parser.add_argument("--model-c", type=Path, required=True)
    parser.add_argument("--model-a", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/manuscript/tables"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    models = {"B": args.model_b, "C": args.model_c, "A": args.model_a}

    out = args.output_dir / "table3_performance.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "model", "region", "n", "MAE_mm", "MedAE_mm",
            "RMSE_mm", "Bias_mm", "Pearson_r", "MaxAbs_mm",
        ])
        for name, path in models.items():
            data = load_tissue_spr(path)
            for region in ("thorax", "abdomen", "combined"):
                sub = data if region == "combined" else [
                    r for r in data if r["anatomical_region"] == region
                ]
                m = metrics(sub)
                writer.writerow([
                    name, region, m["n"],
                    f"{m['MAE_mm']:.3f}", f"{m['MedAE_mm']:.3f}",
                    f"{m['RMSE_mm']:.3f}", f"{m['Bias_mm']:+.3f}",
                    f"{m['Pearson_r']:.3f}", f"{m['MaxAbs_mm']:.2f}",
                ])
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
