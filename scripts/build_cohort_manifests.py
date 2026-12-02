#!/usr/bin/env python3
"""Build frozen stratified and expansion cohort manifests.

Ordinary execution writes the frozen stratified list and, if a patient
inventory is supplied, the expansion cohort. It does not reshuffle the
stratified cohort and does not overwrite an existing expansion manifest
unless --refresh is given.

Example:
  PYTHONPATH=src python scripts/build_cohort_manifests.py \\
      --inventory data/manifests/doserad2026_proton_patients.csv \\
      --output-dir outputs/reproducibility
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from synthqa_core.cohorts.expansion import (
    select_expansion_cohort,
    write_expansion_manifest,
)
from synthqa_core.cohorts.stratified import (
    write_stratified_manifest,
    stratified_patient_ids,
)


def _load_inventory(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "patient_id" not in (reader.fieldnames or []):
            raise SystemExit(f"Inventory {path} has no patient_id column")
        return [row["patient_id"] for row in reader if row.get("patient_id")]


def _eligibility_from_inventory(inventory_path: Path):
    """Eligibility: patient has CT, plan, and at least one dose file."""
    with inventory_path.open(newline="", encoding="utf-8") as f:
        rows = {r["patient_id"]: r for r in csv.DictReader(f)}

    def check(pid: str) -> tuple[bool, str]:
        rec = rows.get(pid)
        if rec is None:
            return False, "not_in_inventory"
        if rec.get("has_ct", "").lower() not in ("true", "1"):
            return False, "missing_ct"
        if rec.get("has_plan", "").lower() not in ("true", "1"):
            return False, "missing_plan"
        try:
            dose_count = int(rec.get("dose_count", "0"))
        except ValueError:
            dose_count = 0
        if dose_count <= 0:
            return False, "missing_dose"
        return True, "files_present"

    return check


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=None,
                        help="CSV with patient_id and file flags (from build_dataset_manifest)")
    parser.add_argument("--pb-ids", type=Path, default=None,
                        help="Optional text file of PB-comparison patient IDs (one per line)")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("outputs/reproducibility"))
    parser.add_argument("--refresh", action="store_true",
                        help="Overwrite an existing expansion manifest")
    args = parser.parse_args()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    # --- Stratified (always frozen) ---
    strat_csv = out / "stratified_cohort_manifest.csv"
    strat_json = out / "stratified_cohort_summary.json"
    write_stratified_manifest(strat_csv, strat_json)
    print(f"Wrote frozen stratified manifest ({len(stratified_patient_ids())} patients)")
    print(f"  {strat_csv}")
    print(f"  {strat_json}")

    # --- Expansion ---
    if args.inventory is None:
        print("No --inventory given; expansion cohort not generated.")
        return 0

    exp_csv = out / "expansion_cohort_manifest_v1.csv"
    exp_json = out / "expansion_cohort_summary.json"
    if exp_csv.exists() and not args.refresh:
        print(f"Expansion manifest already exists: {exp_csv}")
        print("Use --refresh to regenerate (previous file will be kept as .prev).")
        return 0

    if exp_csv.exists() and args.refresh:
        prev = exp_csv.with_suffix(".csv.prev")
        exp_csv.replace(prev)
        print(f"Previous expansion manifest moved to {prev}")

    candidates = _load_inventory(args.inventory)
    pb_ids = []
    if args.pb_ids and args.pb_ids.is_file():
        pb_ids = [ln.strip() for ln in args.pb_ids.read_text().splitlines() if ln.strip()]

    elig = _eligibility_from_inventory(args.inventory)
    selected, examined = select_expansion_cohort(
        candidates,
        pb_comparison_ids=pb_ids,
        eligibility_fn=elig,
    )
    write_expansion_manifest(examined, exp_csv, exp_json)
    print(f"Wrote expansion manifest ({len(selected)} selected, {len(examined)} examined)")
    print(f"  {exp_csv}")
    print(f"  {exp_json}")

    if len(selected) != 30:
        print(f"WARNING: selected {len(selected)} patients (target 30).", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
