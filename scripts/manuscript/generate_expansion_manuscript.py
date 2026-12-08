#!/usr/bin/env python3
"""Generate expansion-arm manuscript figures and tables from balanced-120 outputs.

The script intentionally requires case-level estimator CSVs and risk CSVs to
contain identical patient/beam/ray/beamlet keys. This prevents accidentally
combining the historical unbalanced case-level analysis with the current
balanced-120 risk-map analysis.

All inferential summaries are patient-cluster aware: pooled beamlet metrics
are shown descriptively, alongside summaries of per-patient metrics. No
patient-level model validation or clinical acceptance classification is done.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm


MODELS = ("A", "B", "C")
REGIONS = ("thorax", "abdomen")
VALID_CATEGORIES = (
    "low_spr_outside_validity", "intermediate", "soft_tissue", "bone",
    "unclassifiable",
)
COLORS = {
    "A": "#3569a8", "B": "#d17a22", "C": "#29966f",
    "thorax": "#3569a8", "abdomen": "#d17a22",
}
CATEGORY_COLORS = {
    "low_spr_outside_validity": "#b44c4c",
    "intermediate": "#d99a35",
    "soft_tissue": "#4b8f72",
    "bone": "#536fa6",
    "unclassifiable": "#999999",
}


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def validate_inputs(manifest: pd.DataFrame, case: dict, risk: dict) -> list[str]:
    required_manifest = {"patient_id", "selected", "anatomical_region", "metal_status"}
    if not required_manifest.issubset(manifest.columns):
        raise ValueError(f"Manifest missing columns: {sorted(required_manifest - set(manifest.columns))}")
    selected_mask = manifest["selected"].astype(str).str.lower().isin({"true", "1", "yes"})
    selected = manifest.loc[selected_mask].copy()
    expected_ids = set(selected["patient_id"].astype(str))
    if len(expected_ids) != 30:
        raise ValueError(f"Expected 30 selected expansion patients; found {len(expected_ids)}")
    if selected["patient_id"].astype(str).duplicated().any():
        raise ValueError("Selected expansion manifest contains duplicate patient IDs")
    if selected["metal_status"].astype(str).str.lower().eq("metal").any():
        raise ValueError("Selected expansion manifest contains a metal-artifact patient")

    keys = ["patient_id", "beam", "ray", "beamlet"]
    expected_beamlet_keys = {
        (b, r, l)
        for b in (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33)
        for r in (0, 3, 7, 11, 14)
        for l in (0, 1)
    }
    for model in MODELS:
        c = case[model]
        r = risk[model]
        required_case = set(keys + [
            "model", "anatomical_region", "status", "FirstOrder_mm",
            "FiniteMap_mm", "SPR_ref_R80", "SPR_validity_regime",
            "R80_ref_mm", "r80_status", "ModelB_exposure_class",
        ])
        required_risk = set(keys + [
            "patient_id", "model", "anatomical_region", "risk_status",
            "risk_max", "r80_status", "SPR_ref_R80",
            "first_order_validity_category", "delta_r_first_order_valid_mm",
            "delta_r_finite_map_mm",
        ])
        if not required_case.issubset(c.columns):
            raise ValueError(f"Case-level Model {model} CSV missing columns: {sorted(required_case - set(c.columns))}")
        if not required_risk.issubset(r.columns):
            raise ValueError(f"Risk Model {model} CSV missing columns: {sorted(required_risk - set(r.columns))}")
        if set(c["model"].dropna().astype(str)) != {model}:
            raise ValueError(f"Case-level CSV for Model {model} contains unexpected model labels")
        if set(r["model"].dropna().astype(str)) != {model}:
            raise ValueError(f"Risk CSV for Model {model} contains unexpected model labels")
        if set(c["patient_id"].astype(str)) != expected_ids:
            raise ValueError(f"Case-level Model {model} patient IDs do not match the frozen 30-patient manifest")
        if set(r["patient_id"].astype(str)) != expected_ids:
            raise ValueError(f"Risk Model {model} patient IDs do not match the frozen 30-patient manifest")
        if c.duplicated(keys).any() or r.duplicated(keys).any():
            raise ValueError(f"Duplicate patient/beam/ray/beamlet key in Model {model}")
        ck = set(map(tuple, c[keys].astype({"patient_id": str, "beam": int, "ray": int, "beamlet": int}).to_numpy()))
        rk = set(map(tuple, r[keys].astype({"patient_id": str, "beam": int, "ray": int, "beamlet": int}).to_numpy()))
        if ck != rk:
            raise ValueError(
                f"Model {model} case-level and risk-level beamlet keys differ "
                f"({len(ck-rk)} case-only, {len(rk-ck)} risk-only). "
                "Regenerate case-level outputs with --sampling balanced120."
            )
        # Verify that both analysis paths use the same local reference SPR,
        # first-order estimator and finite analytical remapping.
        cidx = c.set_index(keys).sort_index()
        ridx = r.set_index(keys).sort_index()
        for cfield, rfield, atol in (
            ("SPR_ref_R80", "SPR_ref_R80", 1e-4),
            ("FirstOrder_mm", "delta_r_first_order_raw_mm", 5e-4),
            ("FiniteMap_mm", "delta_r_finite_map_mm", 5e-4),
        ):
            cv = pd.to_numeric(cidx[cfield], errors="coerce").to_numpy(float)
            rv = pd.to_numeric(ridx[rfield], errors="coerce").to_numpy(float)
            if not np.allclose(cv, rv, rtol=0, atol=atol, equal_nan=True):
                raise ValueError(f"Model {model} mismatch between case-level {cfield} and risk-level {rfield}")
        ccats = cidx["SPR_validity_regime"].fillna("unclassifiable").astype(str).to_numpy()
        rcats = ridx["first_order_validity_category"].fillna("unclassifiable").astype(str).to_numpy()
        if not np.array_equal(ccats, rcats):
            raise ValueError(f"Model {model} SPR validity categories differ between case-level and risk-level outputs")
        per_patient = c.groupby("patient_id").size()
        if not (per_patient == 120).all():
            raise ValueError(f"Model {model} case-level data must contain exactly 120 rows per patient")
        for pid, group in c.groupby("patient_id"):
            observed = set(zip(group["beam"].astype(int), group["ray"].astype(int), group["beamlet"].astype(int)))
            if observed != expected_beamlet_keys:
                raise ValueError(f"Model {model}, patient {pid} does not use the frozen balanced-120 key set")
    # Reference-CT SPR at reference R80 is not model-specific. Guard against
    # accidental changes in the underlying reference geometry/dose between
    # perturbation runs.
    ref = case["A"].set_index(keys)["SPR_ref_R80"].astype(float)
    for model in ("B", "C"):
        other = case[model].set_index(keys)["SPR_ref_R80"].astype(float)
        joined = pd.concat([ref.rename("A"), other.rename(model)], axis=1)
        finite = joined.dropna()
        if len(finite) and not np.allclose(finite["A"], finite[model], rtol=0, atol=1e-6):
            raise ValueError(f"SPR_ref_R80 differs between Models A and {model}; check reference inputs")
    return sorted(expected_ids)


def finite_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in columns:
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out.loc[~np.isfinite(out[col]), col] = np.nan
    return out


def qsummary(x: pd.Series) -> tuple[float, float, float]:
    v = pd.to_numeric(x, errors="coerce").to_numpy(float)
    v = v[np.isfinite(v)]
    if not len(v):
        return (np.nan, np.nan, np.nan)
    return (float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75)))


def error_metrics(df: pd.DataFrame) -> dict:
    e = df["_error"].dropna().to_numpy(float)
    if not len(e):
        return dict(n_rays=0, bias_mm=np.nan, mae_mm=np.nan, medae_mm=np.nan,
                    rmse_mm=np.nan, p95_abs_error_mm=np.nan, pearson_r=np.nan)
    x = df.loc[df["_error"].notna(), "FirstOrder_mm"].to_numpy(float)
    y = df.loc[df["_error"].notna(), "FiniteMap_mm"].to_numpy(float)
    corr = float(np.corrcoef(x, y)[0, 1]) if len(x) > 1 and np.std(x) > 0 and np.std(y) > 0 else np.nan
    return dict(
        n_rays=int(len(e)), bias_mm=float(np.mean(e)),
        mae_mm=float(np.mean(np.abs(e))),
        medae_mm=float(np.median(np.abs(e))),
        rmse_mm=float(np.sqrt(np.mean(e**2))),
        p95_abs_error_mm=float(np.percentile(np.abs(e), 95)),
        pearson_r=corr,
    )


def patient_cluster_bootstrap_median(values: list[float], seed: int = 42, n_boot: int = 2000) -> tuple[float, float]:
    vals = np.asarray([v for v in values if np.isfinite(v)], dtype=float)
    if len(vals) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    draws = rng.choice(vals, size=(n_boot, len(vals)), replace=True)
    medians = np.median(draws, axis=1)
    return float(np.percentile(medians, 2.5)), float(np.percentile(medians, 97.5))


def build_tables(manifest: pd.DataFrame, case: dict, risk: dict,
                 patient_risk: dict, outdir: Path) -> dict[str, pd.DataFrame]:
    selected = manifest[manifest["selected"].astype(str).str.lower().isin({"true", "1", "yes"})].copy()
    selected["patient_id"] = selected["patient_id"].astype(str)
    selected["anatomical_region"] = selected["anatomical_region"].astype(str).str.lower()

    cohort_rows = []
    for region in ("combined", *REGIONS):
        sub = selected if region == "combined" else selected[selected.anatomical_region == region]
        cohort_rows.append({
            "region": region, "n_patients": len(sub),
            "n_non_metal_patients": int((sub.metal_status.astype(str).str.lower() == "non_metal").sum()),
            "n_beams": 12, "beam_indices": "0,3,6,9,12,15,18,21,24,27,30,33",
            "rays_per_beam": 5, "ray_indices": "0,3,7,11,14",
            "beamlets_per_ray": 2, "beamlet_indices": "0,1",
            "beamlets_per_patient": 120, "total_beamlet_records_per_model": len(sub) * 120,
        })
    tables: dict[str, pd.DataFrame] = {"table1_cohort": pd.DataFrame(cohort_rows)}

    # Risk summary: pooled ray distribution plus patient-level summaries to
    # avoid presenting 3,600 beamlets as 3,600 independent patients.
    risk_rows = []
    for model in MODELS:
        d = finite_numeric(risk[model], ["risk_max"])
        for region in ("combined", *REGIONS):
            sub = d if region == "combined" else d[d.anatomical_region == region]
            patient = sub.groupby("patient_id").agg(
                patient_median_risk=("risk_max", "median"),
                patient_p95_risk=("risk_max", lambda x: np.nanpercentile(x.dropna(), 95) if x.notna().any() else np.nan),
                patient_nonzero_fraction=("risk_max", lambda x: float((x.fillna(0) > 0).mean())),
            ).reset_index()
            med, q1, q3 = qsummary(patient.patient_p95_risk)
            medrisk, q1risk, q3risk = qsummary(patient.patient_median_risk)
            values = sub.risk_max.dropna().to_numpy(float)
            risk_rows.append({
                "model": model, "region": region, "n_rays": len(sub),
                "n_patients": sub.patient_id.nunique(),
                "zero_risk_fraction": float((sub.risk_max.fillna(0) == 0).mean()),
                "pooled_mean_risk": float(np.mean(values)) if len(values) else np.nan,
                "pooled_median_risk": float(np.median(values)) if len(values) else np.nan,
                "pooled_p95_risk": float(np.percentile(values, 95)) if len(values) else np.nan,
                "pooled_p99_risk": float(np.percentile(values, 99)) if len(values) else np.nan,
                "pooled_max_risk": float(np.max(values)) if len(values) else np.nan,
                "patient_median_of_median_risk": medrisk,
                "patient_median_of_median_risk_q1": q1risk,
                "patient_median_of_median_risk_q3": q3risk,
                "patient_median_of_p95_risk": med,
                "patient_p95_risk_q1": q1,
                "patient_p95_risk_q3": q3,
            })
    tables["table2_risk_distribution"] = pd.DataFrame(risk_rows)

    # Estimator performance, using the study-defined local SPR qualification.
    # Include only rays with both estimates and SPR_ref_R80 >= 0.5.
    estimator_rows = []
    patient_error_rows = []
    for model in MODELS:
        d = finite_numeric(case[model], ["FirstOrder_mm", "FiniteMap_mm", "SPR_ref_R80"])
        d["_error"] = d["FirstOrder_mm"] - d["FiniteMap_mm"]
        d["_abs_error"] = d["_error"].abs()
        qualified = d[
            (d["status"] == "ok") & d["SPR_ref_R80"].ge(0.5)
            & d["FirstOrder_mm"].notna() & d["FiniteMap_mm"].notna()
        ].copy()
        for region in ("combined", *REGIONS):
            sub = qualified if region == "combined" else qualified[qualified.anatomical_region == region]
            metrics = error_metrics(sub)
            by_patient = sub.groupby("patient_id").agg(
                patient_mae=("_abs_error", "mean"),
                patient_bias=("_error", "mean"),
                patient_medae=("_abs_error", "median"),
            ).reset_index()
            for _, pr in by_patient.iterrows():
                patient_error_rows.append({
                    "model": model, "region": region, "patient_id": pr.patient_id,
                    "patient_mae_mm": pr.patient_mae, "patient_bias_mm": pr.patient_bias,
                    "patient_medae_mm": pr.patient_medae,
                })
            pmed, pq1, pq3 = qsummary(by_patient.patient_mae if len(by_patient) else pd.Series(dtype=float))
            ci_lo, ci_hi = patient_cluster_bootstrap_median(
                by_patient.patient_mae.tolist() if len(by_patient) else [], seed=42
            )
            all_region = d if region == "combined" else d[d.anatomical_region == region]
            n_r80 = int(all_region["R80_ref_mm"].notna().sum()) if "R80_ref_mm" in all_region else int(all_region["SPR_ref_R80"].notna().sum())
            estimator_rows.append({
                "model": model, "region": region,
                "n_all_selected_rays": len(all_region),
                "n_r80_available": n_r80,
                "n_spr_qualified_with_both_estimates": metrics["n_rays"],
                "n_patients": len(by_patient),
                **metrics,
                "median_patient_mae_mm": pmed,
                "patient_mae_q1_mm": pq1, "patient_mae_q3_mm": pq3,
                "patient_mae_median_bootstrap_ci95_low_mm": ci_lo,
                "patient_mae_median_bootstrap_ci95_high_mm": ci_hi,
            })
    tables["table3_estimator_performance"] = pd.DataFrame(estimator_rows)
    tables["table3b_patient_estimator_errors"] = pd.DataFrame(patient_error_rows)

    # SPR validity distribution is a reference-CT/reference-R80 property and
    # should not be counted three times across perturbation models.
    validity_rows = []
    dvalid = finite_numeric(case["A"], ["SPR_ref_R80"])
    for region in ("combined", *REGIONS):
        sub = dvalid if region == "combined" else dvalid[dvalid.anatomical_region == region]
        total = len(sub)
        counts = sub["SPR_validity_regime"].fillna("unclassifiable").value_counts()
        for category in VALID_CATEGORIES:
            n = int(counts.get(category, 0))
            validity_rows.append({
                "region": region, "validity_category": category,
                "n_rays": n, "percent_of_selected_rays": 100.0*n/total if total else np.nan,
                "n_patients": sub.loc[sub["SPR_validity_regime"].fillna("unclassifiable") == category, "patient_id"].nunique(),
            })
    tables["table4_spr_validity"] = pd.DataFrame(validity_rows)

    r80_rows = []
    d_r80 = risk["A"]
    for region in ("combined", *REGIONS):
        sub = d_r80 if region == "combined" else d_r80[d_r80.anatomical_region == region]
        total = len(sub)
        counts = sub["r80_status"].fillna("unavailable").value_counts()
        for status, n in sorted(counts.items()):
            r80_rows.append({
                "region": region, "r80_status": status, "n_rays": int(n),
                "percent_of_selected_rays": 100.0*int(n)/total if total else np.nan,
                "n_patients": sub.loc[sub["r80_status"].fillna("unavailable") == status, "patient_id"].nunique(),
            })
    tables["table4b_r80_availability"] = pd.DataFrame(r80_rows)

    # Model B exposure analysis is an anatomical subgroup description, not a
    # separate validation exercise. Retain unclassifiable/negative controls.
    b = finite_numeric(case["B"], ["FirstOrder_mm", "FiniteMap_mm", "SPR_ref_R80"])
    b["_error"] = b.FirstOrder_mm - b.FiniteMap_mm
    b["_abs_error"] = b._error.abs()
    exposure_rows = []
    for region in ("combined", *REGIONS):
        subregion = b if region == "combined" else b[b.anatomical_region == region]
        for exposure in ("bone_affected", "negative_control", "unclassifiable"):
            sub = subregion[subregion.ModelB_exposure_class == exposure]
            valid = sub[sub.SPR_ref_R80.ge(0.5) & sub._abs_error.notna()]
            by_patient = valid.groupby("patient_id")._abs_error.mean()
            med, q1, q3 = qsummary(by_patient)
            exposure_rows.append({
                "region": region, "exposure_class": exposure,
                "n_rays": len(sub), "n_with_estimable_error": len(valid),
                "n_patients": sub.patient_id.nunique(),
                "pooled_bias_mm": float(valid._error.mean()) if len(valid) else np.nan,
                "pooled_mae_mm": float(valid._abs_error.mean()) if len(valid) else np.nan,
                "median_patient_mae_mm": med, "patient_mae_q1_mm": q1,
                "patient_mae_q3_mm": q3,
            })
    tables["table5_model_b_exposure"] = pd.DataFrame(exposure_rows)

    # Map processing is operational characterization of sparse localization
    # outputs, not patient-level model validation.
    map_rows = []
    for model in MODELS:
        pr = patient_risk[model]
        for region in ("combined", *REGIONS):
            sub = pr if region == "combined" else pr.merge(
                selected[["patient_id", "anatomical_region"]].drop_duplicates(),
                on="patient_id", how="left"
            ).query("anatomical_region == @region")
            if len(sub):
                for metric in ("n_map_voxels", "elapsed_patient_ms", "n_matched_beamlets"):
                    vals = pd.to_numeric(sub[metric], errors="coerce").dropna()
                    med, q1, q3 = qsummary(vals)
                    map_rows.append({
                        "model": model, "region": region, "metric": metric,
                        "n_patients": int(vals.size), "median": med, "q1": q1, "q3": q3,
                    })
    tables["table6_sparse_map_computation"] = pd.DataFrame(map_rows)

    outdir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(outdir / f"{name}.csv", index=False)
        # LaTeX is included for direct manuscript table integration.
        try:
            (outdir / f"{name}.tex").write_text(
                frame.to_latex(index=False, escape=True, float_format=lambda x: f"{x:.3g}"),
                encoding="utf-8",
            )
        except Exception as exc:
            warnings.warn(f"Could not write LaTeX for {name}: {exc}")
    return tables


def fig_risk_distributions(risk: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    positions, labels = [], []
    patient_values = []
    pos = 1
    for model in MODELS:
        d = risk[model]
        for region in REGIONS:
            sub = d[d.anatomical_region.astype(str).str.lower() == region]
            vals = sub.groupby("patient_id").risk_max.quantile(0.95).dropna().to_numpy(float)
            patient_values.append(vals)
            positions.append(pos)
            labels.append(f"{model}\n{region.title()}")
            pos += 1
    bp = ax.boxplot(patient_values, positions=positions, widths=0.65,
                    patch_artist=True, showfliers=False)
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(COLORS[MODELS[i // 2]])
        patch.set_alpha(0.55)
    rng = np.random.default_rng(42)
    for x, vals in zip(positions, patient_values):
        jitter = rng.uniform(-0.12, 0.12, len(vals))
        ax.scatter(x + jitter, vals, s=22, alpha=0.8, color="#333333", zorder=3)
    ax.set_xticks(positions, labels)
    ax.set_ylabel("Patient-level 95th percentile of ray risk (native dose-gradient units)")
    ax.set_title("Gradient-weighted WEPL risk across the expansion cohort")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig1_patient_risk_distribution.png", dpi=300)
    fig.savefig(out / "fig1_patient_risk_distribution.pdf")
    plt.close(fig)


def fig_estimator_scatter(case: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), sharex=True, sharey=True)
    allvals = []
    data = {}
    for model in MODELS:
        d = finite_numeric(case[model], ["FirstOrder_mm", "FiniteMap_mm", "SPR_ref_R80"])
        d = d[(d.SPR_ref_R80 >= 0.5) & d.FirstOrder_mm.notna() & d.FiniteMap_mm.notna()]
        data[model] = d
        if len(d):
            allvals.extend(d.FirstOrder_mm.abs().tolist())
            allvals.extend(d.FiniteMap_mm.abs().tolist())
    lim = float(np.nanpercentile(allvals, 99)) if allvals else 1.0
    lim = max(lim, 0.5)
    for ax, model in zip(axes, MODELS):
        d = data[model]
        for category in ("intermediate", "soft_tissue", "bone"):
            sub = d[d.SPR_validity_regime == category]
            if len(sub):
                ax.scatter(sub.FirstOrder_mm, sub.FiniteMap_mm, s=12, alpha=0.48,
                           label=category.replace("_", " "), color=CATEGORY_COLORS[category])
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title(f"Model {model} (n={len(d)})")
        ax.set_xlabel("First-order estimate (mm)")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Finite analytical remapping (mm)")
    axes[-1].legend(fontsize=7, loc="best")
    fig.suptitle("First-order range estimate versus finite analytical remapping\nSPR_ref(R80) ≥ 0.5; axes clipped at pooled 99th percentile")
    fig.tight_layout()
    fig.savefig(out / "fig2_first_order_vs_finite_map.png", dpi=300)
    fig.savefig(out / "fig2_first_order_vs_finite_map.pdf")
    plt.close(fig)


def fig_patient_error(case: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, model in zip(axes, MODELS):
        d = finite_numeric(case[model], ["FirstOrder_mm", "FiniteMap_mm", "SPR_ref_R80"])
        d = d[(d.SPR_ref_R80 >= 0.5) & d.FirstOrder_mm.notna() & d.FiniteMap_mm.notna()]
        d["_abs_error"] = (d.FirstOrder_mm - d.FiniteMap_mm).abs()
        p = d.groupby(["patient_id", "anatomical_region"])._abs_error.mean().reset_index()
        for region in REGIONS:
            sub = p[p.anatomical_region.astype(str).str.lower() == region]
            x = np.full(len(sub), 0 if region == "thorax" else 1) + np.random.default_rng(42).uniform(-0.08, 0.08, len(sub))
            ax.scatter(x, sub._abs_error, s=25, alpha=0.75, label=region.title(),
                       color=COLORS[region])
            if len(sub):
                med = sub._abs_error.median()
                ax.plot([(-0.18 if region == "thorax" else 0.82),
                         (0.18 if region == "thorax" else 1.18)], [med, med],
                        color=COLORS[region], lw=2)
        ax.set_xticks([0, 1], ["Thorax", "Abdomen"])
        ax.set_title(f"Model {model}")
        ax.set_xlabel("Anatomical region")
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Per-patient MAE (mm)")
    fig.suptitle("Patient-clustered first-order versus finite-map absolute error\nOnly rays with SPR_ref(R80) ≥ 0.5 and both estimates available")
    fig.tight_layout()
    fig.savefig(out / "fig3_patient_clustered_estimator_error.png", dpi=300)
    fig.savefig(out / "fig3_patient_clustered_estimator_error.pdf")
    plt.close(fig)


def fig_validity(case: dict, out: Path) -> None:
    d = case["A"].copy()
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    x = np.arange(len(REGIONS))
    bottom = np.zeros(len(REGIONS))
    for cat in VALID_CATEGORIES:
        vals = []
        for region in REGIONS:
            sub = d[d.anatomical_region.astype(str).str.lower() == region]
            counts = sub.SPR_validity_regime.fillna("unclassifiable").value_counts(normalize=True)
            vals.append(100 * counts.get(cat, 0.0))
        ax.bar(x, vals, bottom=bottom, label=cat.replace("_", " "),
               color=CATEGORY_COLORS[cat], width=0.62)
        bottom += np.asarray(vals)
    ax.set_xticks(x, ["Thorax", "Abdomen"])
    ax.set_ylabel("Selected beamlets (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Reference-CT SPR validity at reference R80")
    ax.legend(fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "fig4_spr_validity_distribution.png", dpi=300)
    fig.savefig(out / "fig4_spr_validity_distribution.pdf")
    plt.close(fig)


def fig_model_b_exposure(case: dict, out: Path) -> None:
    d = finite_numeric(case["B"], ["FirstOrder_mm", "FiniteMap_mm", "SPR_ref_R80"])
    d = d[(d.SPR_ref_R80 >= 0.5) & d.FirstOrder_mm.notna() & d.FiniteMap_mm.notna()]
    d["_abs_error"] = (d.FirstOrder_mm - d.FiniteMap_mm).abs()
    p = d.groupby(["patient_id", "ModelB_exposure_class"])._abs_error.mean().reset_index()
    classes = ["bone_affected", "negative_control"]
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    data = [p.loc[p.ModelB_exposure_class == c, "_abs_error"].to_numpy(float) for c in classes]
    ax.boxplot(data, tick_labels=["Bone-affected", "Negative control"], showfliers=False)
    for i, vals in enumerate(data, start=1):
        ax.scatter(np.full(len(vals), i) + np.random.default_rng(42+i).uniform(-0.08, 0.08, len(vals)),
                   vals, s=24, alpha=0.75, color="#444444")
    ax.set_ylabel("Per-patient MAE (mm)")
    ax.set_title("Model B: estimator discrepancy by anatomical exposure")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "fig5_model_b_exposure_controls.png", dpi=300)
    fig.savefig(out / "fig5_model_b_exposure_controls.pdf")
    plt.close(fig)


def fig_representative_maps(risk_dir: Path, patient_id: str, out: Path) -> None:
    maps = []
    positives = []
    for model in MODELS:
        path = risk_dir / f"model_{model}" / f"{patient_id}_risk_map.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing representative risk map: {path}")
        with np.load(path) as z:
            shape = tuple(int(v) for v in z["shape_zyx"])
            dense = np.full(shape, np.nan, dtype=np.float32)
            dense.ravel()[z["flat_indices"].astype(np.int64)] = z["risk_max"].astype(np.float32)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                projection = np.nanmax(dense, axis=0)
            origin = z["origin_xyz"]
            spacing = z["spacing_xyz"]
            direction = z["direction"].reshape(3, 3)
            maps.append((model, projection, origin, spacing, direction))
            pos = projection[np.isfinite(projection) & (projection > 0)]
            if len(pos):
                positives.extend(pos.tolist())
    vmin = max(float(np.min(positives)), 1e-12) if positives else 1e-12
    vmax = max(float(np.max(positives)), vmin * 1.01) if positives else 1.0
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    image = None
    for ax, (model, projection, origin, spacing, direction) in zip(axes, maps):
        if np.allclose(direction, np.eye(3), atol=1e-6):
            extent = [
                origin[0] - spacing[0] / 2,
                origin[0] + (projection.shape[1] - 0.5) * spacing[0],
                origin[1] - spacing[1] / 2,
                origin[1] + (projection.shape[0] - 0.5) * spacing[1],
            ]
            xlabel, ylabel = "X (mm)", "Y (mm)"
        else:
            extent = None
            xlabel, ylabel = "X index", "Y index"
        image = ax.imshow(np.ma.masked_invalid(projection), origin="lower",
                           extent=extent, cmap="inferno",
                           norm=LogNorm(vmin=vmin, vmax=vmax), interpolation="nearest")
        ax.set_title(f"Model {model}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    fig.colorbar(image, ax=axes.ravel().tolist(), label="Maximum sampled-beamlet risk (native dose-gradient units)", shrink=0.82)
    fig.suptitle(f"Sparse risk-map maximum projection — {patient_id}\nNo CT anatomy overlay; unmapped voxels remain blank")
    fig.savefig(out / "fig6_representative_sparse_risk_maps.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / "fig6_representative_sparse_risk_maps.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("outputs/reproducibility/expansion_cohort_manifest_v2.csv"))
    p.add_argument("--case-dir", type=Path, default=Path("outputs/reproducibility"))
    p.add_argument("--risk-dir", type=Path, default=Path("outputs/risk_maps_balanced120"))
    p.add_argument("--output-dir", type=Path, default=Path("outputs/manuscript/expansion"))
    p.add_argument("--representative-patient", default="1THB143")
    args = p.parse_args()

    manifest = read_csv(args.manifest)
    case = {m: read_csv(args.case_dir / f"expansion_case_level_{m}.csv") for m in MODELS}
    risk = {m: read_csv(args.risk_dir / f"expansion_ray_risk_{m}.csv") for m in MODELS}
    patient_risk = {m: read_csv(args.risk_dir / f"expansion_patient_risk_{m}.csv") for m in MODELS}
    patients = validate_inputs(manifest, case, risk)

    # Standardize the region label and numeric fields after strict key checks.
    for model in MODELS:
        case[model]["anatomical_region"] = case[model]["anatomical_region"].astype(str).str.lower()
        risk[model]["anatomical_region"] = risk[model]["anatomical_region"].astype(str).str.lower()
        case[model] = finite_numeric(case[model], ["FirstOrder_mm", "FiniteMap_mm", "SPR_ref_R80"])
        risk[model] = finite_numeric(risk[model], ["risk_max"])
        if not (patient_risk[model]["patient_status"].astype(str) == "ok").all():
            raise ValueError(f"Risk patient summary for Model {model} contains incomplete/failed patients")
        if set(patient_risk[model]["patient_id"].astype(str)) != set(patients):
            raise ValueError(f"Risk patient summary Model {model} does not match cohort manifest")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "figures").mkdir(parents=True, exist_ok=True)
    (args.output_dir / "tables").mkdir(parents=True, exist_ok=True)
    tables = build_tables(manifest, case, risk, patient_risk, args.output_dir / "tables")
    fig_risk_distributions(risk, args.output_dir / "figures")
    fig_estimator_scatter(case, args.output_dir / "figures")
    fig_patient_error(case, args.output_dir / "figures")
    fig_validity(case, args.output_dir / "figures")
    fig_model_b_exposure(case, args.output_dir / "figures")
    fig_representative_maps(args.risk_dir, args.representative_patient, args.output_dir / "figures")

    summary = {
        "cohort_n": len(patients),
        "patients": patients,
        "sampling": {
            "beams": [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33],
            "rays": [0, 3, 7, 11, 14],
            "beamlets": [0, 1],
            "beamlets_per_patient": 120,
        },
        "analysis_principles": [
            "beamlet records are nested within patients; patient-level summaries accompany pooled ray metrics",
            "all SPR validity categories and unclassifiable observations are retained in validity tables",
            "primary first-order versus finite-map comparison requires SPR_ref_R80 >= 0.5 and both estimates",
            "finite mapping is analytical remapping, not independent perturbed-sCT Monte Carlo dose recalculation",
            "risk maps are sparse sampled-beamlet localization maps without fluence or MU weighting",
            "risk score is not calibrated as absolute dose error and is not assigned clinical risk tiers",
            "the expansion arm characterizes the surrogate under synthetic perturbations; it is not patient-specific clinical model validation",
        ],
    }
    (args.output_dir / "analysis_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Validated {len(patients)} patients and 3,600 matched balanced beamlet keys per model.")
    print(f"Generated {len(tables)} tables and six figure panels/files under {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
