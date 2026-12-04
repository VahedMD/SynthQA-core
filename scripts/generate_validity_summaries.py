#!/usr/bin/env python3
"""Generate SPR-validity and Model-B exposure summaries from enriched case CSVs.

Inputs are the three outputs of ``run_stratified_cohort.py`` after rerunning
Models A, B and C with the updated validity/exposure fields. The script keeps
beamlet-level observations nested within patient and also emits patient-level
summaries so the pooled records are not mistaken for independent patients.

Example:
  python scripts/generate_validity_summaries.py \
    --model-a outputs/reproducibility/stratified_case_level_A.csv \
    --model-b outputs/reproducibility/stratified_case_level.csv \
    --model-c outputs/reproducibility/stratified_case_level_C.csv
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


NUMERIC = ("FirstOrder_mm", "FiniteMap_mm")


def number(value: str) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def read_records(path: Path, expected_model: str) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        records = list(csv.DictReader(handle))
    if not records:
        raise ValueError(f"No records found in {path}")
    required = {"patient_id", "anatomical_region", "status", *NUMERIC,
                "SPR_validity_regime", "ModelB_exposure_class"}
    missing = required.difference(records[0])
    if missing:
        raise ValueError(
            f"{path} lacks new fields {sorted(missing)}. "
            "Rerun run_stratified_cohort.py with the updated code first."
        )
    for row in records:
        if row.get("model") != expected_model:
            raise ValueError(
                f"Expected model {expected_model} in {path}, found {row.get('model')}"
            )
        first = number(row.get("FirstOrder_mm", ""))
        finite = number(row.get("FiniteMap_mm", ""))
        row["_error"] = first - finite if first is not None and finite is not None else None
        row["_abs_error"] = abs(row["_error"]) if row["_error"] is not None else None
    return records


def summarize(records: list[dict], keys: tuple[str, ...]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in records:
        groups[tuple(row.get(k, "") for k in keys)].append(row)
    output = []
    for key, rows in sorted(groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        valid = [r for r in rows if r["_error"] is not None]
        errors = [r["_error"] for r in valid]
        abs_errors = [r["_abs_error"] for r in valid]
        record = dict(zip(keys, key))
        record.update({
            "n_records": len(rows),
            "n_with_estimable_error": len(valid),
            "n_patients": len({r["patient_id"] for r in valid}),
            "bias_mm": sum(errors) / len(errors) if errors else "",
            "mae_mm": sum(abs_errors) / len(abs_errors) if abs_errors else "",
            "rmse_mm": math.sqrt(sum(e * e for e in errors) / len(errors)) if errors else "",
            "median_absolute_error_mm": median(abs_errors) if abs_errors else "",
            "p95_absolute_error_mm": percentile(abs_errors, 0.95) if abs_errors else "",
        })
        output.append(record)
    return output


def patient_summaries(records: list[dict], keys: tuple[str, ...]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for row in records:
        if row["_error"] is None:
            continue
        group_key = tuple(row.get(k, "") for k in keys) + (row["patient_id"],)
        groups[group_key].append(row)
    output = []
    for key, rows in sorted(groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        errors = [r["_error"] for r in rows]
        abs_errors = [r["_abs_error"] for r in rows]
        record = dict(zip((*keys, "patient_id"), key))
        record.update({
            "n_records": len(rows),
            "bias_mm": sum(errors) / len(errors),
            "mae_mm": sum(abs_errors) / len(abs_errors),
            "rmse_mm": math.sqrt(sum(e * e for e in errors) / len(errors)),
        })
        output.append(record)
    return output


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No summary rows to write: {path}")
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-a", type=Path, required=True)
    parser.add_argument("--model-b", type=Path, required=True)
    parser.add_argument("--model-c", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/reproducibility"))
    args = parser.parse_args()

    records = []
    for model, path in (("A", args.model_a), ("B", args.model_b), ("C", args.model_c)):
        records.extend(read_records(path, model))

    # Main summaries keep Model-B negative controls distinct from bone-affected
    # observations. A/C have exposure_class=not_applicable by construction.
    grouping = ("model", "anatomical_region", "SPR_validity_regime", "ModelB_exposure_class")
    all_summary = summarize(records, grouping)
    patient_summary = patient_summaries(records, grouping)

    # Explicit primary-analysis and control datasets for transparent reporting.
    primary = []
    controls = []
    for row in records:
        regime = row.get("SPR_validity_regime", "unclassifiable")
        model = row.get("model")
        exposure = row.get("ModelB_exposure_class", "")
        if model == "B":
            if exposure == "bone_affected" and regime != "low_spr_outside_validity" and regime != "unclassifiable":
                primary.append(row)
            elif exposure == "negative_control":
                controls.append(row)
        elif regime not in ("low_spr_outside_validity", "unclassifiable"):
            primary.append(row)

    write_csv(args.output_dir / "spr_validity_performance_summary.csv", all_summary)
    write_csv(args.output_dir / "spr_validity_patient_summary.csv", patient_summary)
    write_csv(args.output_dir / "spr_validity_primary_analysis.csv", summarize(primary, grouping))
    write_csv(args.output_dir / "model_b_negative_control_summary.csv",
              summarize(controls, ("anatomical_region", "SPR_validity_regime", "ModelB_exposure_class")))

    print(f"Loaded {len(records)} observations across {len({r['patient_id'] for r in records})} patients.")
    print(f"Wrote four summaries to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
