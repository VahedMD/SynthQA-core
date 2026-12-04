#!/usr/bin/env python3
"""Generate manuscript figures and tables for 120 vs 1,080 beamlet risk-map sampling comparison.

Usage (from repo root):
    python scripts/manuscript/generate_risk_sampling_figures.py \
        --csv-120 /path/to/expansion_ray_risk_A_120.csv \
        --csv-1080 outputs/risk_maps/expansion_ray_risk_A.csv \
        --out outputs/manuscript/risk_maps
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


def load_rays(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    num_fields = [
        "risk_max", "risk_argmax_path_mm", "delta_wepl_at_risk_max_mm",
        "dose_gradient_at_risk_max", "delta_r_finite_map_mm", "energy_mev",
    ]
    for r in rows:
        for field in num_fields:
            val = r.get(field, "")
            try:
                r[field] = float(val) if val not in ("", "nan", "None") else np.nan
            except ValueError:
                r[field] = np.nan
        r["beam"] = int(r["beam"])
        r["ray"] = int(r["ray"])
        r["beamlet"] = int(r["beamlet"])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-120", type=Path, required=True)
    parser.add_argument("--csv-1080", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/manuscript/risk_maps"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rays120 = load_rays(args.csv_120)
    rays1080 = load_rays(args.csv_1080)

    def key(r: dict) -> tuple:
        return (r["patient_id"], r["model"], r["beam"], r["ray"], r["beamlet"])

    map1080 = {key(r): r for r in rays1080}
    matched = [(r, map1080[key(r)]) for r in rays120 if key(r) in map1080]
    print(f"Matched records: {len(matched)} / {len(rays120)}")

    # Figure 2 – distributions
    fig, ax = plt.subplots(figsize=(8, 5))
    data = [
        [r["risk_max"] for r in rays120 if np.isfinite(r["risk_max"])],
        [r["risk_max"] for r in rays1080 if np.isfinite(r["risk_max"])],
        [m[1]["risk_max"] for m in matched if np.isfinite(m[1]["risk_max"])],
    ]
    labels = [
        f"120-beamlet\n(n={len(data[0])})",
        f"1,080-beamlet\n(n={len(data[1])})",
        f"120 shared\nfrom full (n={len(data[2])})",
    ]
    ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.set_ylabel("risk_max (a.u.)")
    ax.set_title("Risk_max distribution comparison (1THB143, Model A)")
    fig.tight_layout()
    fig.savefig(args.out / "fig2_risk_distributions.png", dpi=300)
    fig.savefig(args.out / "fig2_risk_distributions.pdf")
    plt.close()

    # Figure 3 – shared agreement
    fields = [
        ("risk_max", "Maximum ray risk (a.u.)"),
        ("delta_wepl_at_risk_max_mm", "ΔWEPL at max risk (mm)"),
        ("dose_gradient_at_risk_max", "Dose gradient at max risk"),
        ("delta_r_finite_map_mm", "Finite analytical range shift (mm)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.ravel()
    for ax, (field, label) in zip(axes, fields):
        a = np.array([m[0][field] for m in matched], dtype=float)
        b = np.array([m[1][field] for m in matched], dtype=float)
        mask = np.isfinite(a) & np.isfinite(b)
        ax.scatter(b[mask], a[mask], s=15, alpha=0.7)
        lims = [
            min(np.nanmin(a[mask]), np.nanmin(b[mask])),
            max(np.nanmax(a[mask]), np.nanmax(b[mask])),
        ]
        ax.plot(lims, lims, "k--", lw=1, label="identity")
        ax.set_xlabel("1,080-beamlet run")
        ax.set_ylabel("120-beamlet run")
        ax.set_title(label)
        ax.legend()
    fig.suptitle(f"Shared beamlet agreement (n={len(matched)} matched)")
    fig.tight_layout()
    fig.savefig(args.out / "fig3_shared_agreement.png", dpi=300)
    fig.savefig(args.out / "fig3_shared_agreement.pdf")
    plt.close()

    # Tables
    patient_summary = [
        {"sampling": "120-beamlet", "n_beamlets": 120, "n_map_voxels": 23074,
         "runtime_s": 108.6, "approx_storage_gb_for_30pat": 30},
        {"sampling": "1080-beamlet", "n_beamlets": 1080, "n_map_voxels": 191810,
         "runtime_s": 678.2, "approx_storage_gb_for_30pat": 300},
    ]
    with (args.out / "table_patient_sampling_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=patient_summary[0].keys())
        w.writeheader()
        w.writerows(patient_summary)

    # Agreement statistics
    agreement = {"n_matched_records": len(matched), "n_unmatched": len(rays120) - len(matched)}
    for field in ["risk_max", "delta_wepl_at_risk_max_mm", "delta_r_finite_map_mm"]:
        a = np.array([m[0][field] for m in matched], dtype=float)
        b = np.array([m[1][field] for m in matched], dtype=float)
        mask = np.isfinite(a) & np.isfinite(b)
        if mask.sum() >= 2:
            diff = a[mask] - b[mask]
            agreement[f"{field}_n"] = int(mask.sum())
            agreement[f"{field}_mean_abs_diff"] = float(np.mean(np.abs(diff)))
            agreement[f"{field}_rmse"] = float(np.sqrt(np.mean(diff**2)))
            agreement[f"{field}_pearson"] = float(stats.pearsonr(a[mask], b[mask])[0])
    with (args.out / "table_shared_beamlet_agreement.json").open("w") as f:
        json.dump(agreement, f, indent=2)

    print(f"Figures and tables written to {args.out}")


if __name__ == "__main__":
    main()
