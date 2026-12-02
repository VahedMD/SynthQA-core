"""Frozen 12-patient stratified cohort.

Selection is independent of analysis metrics. The list below is the
authoritative default and is not regenerated during ordinary execution.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import csv
import json

# Frozen stratified cohort v2 (non-metal only).
# Metal-artifact patients are excluded: the abdominal metal stratum
# contained only 2 patients, and metal artifacts are outside the scope
# of the sCT range-QA question addressed here.
# Stratum counts: thorax 6, abdomen 6. Balanced by region.
FROZEN_STRATIFIED: tuple[dict, ...] = (
    {"patient_id": "1THB002", "anatomical_region": "thorax", "metal_status": "non_metal", "stratum": "thorax", "selection_order": 1},
    {"patient_id": "1THB008", "anatomical_region": "thorax", "metal_status": "non_metal", "stratum": "thorax", "selection_order": 2},
    {"patient_id": "1THB011", "anatomical_region": "thorax", "metal_status": "non_metal", "stratum": "thorax", "selection_order": 3},
    {"patient_id": "1THB016", "anatomical_region": "thorax", "metal_status": "non_metal", "stratum": "thorax", "selection_order": 4},
    {"patient_id": "1THB017", "anatomical_region": "thorax", "metal_status": "non_metal", "stratum": "thorax", "selection_order": 5},
    {"patient_id": "1THB023", "anatomical_region": "thorax", "metal_status": "non_metal", "stratum": "thorax", "selection_order": 6},
    {"patient_id": "1ABB006", "anatomical_region": "abdomen", "metal_status": "non_metal", "stratum": "abdomen", "selection_order": 7},
    {"patient_id": "1ABB011", "anatomical_region": "abdomen", "metal_status": "non_metal", "stratum": "abdomen", "selection_order": 8},
    {"patient_id": "1ABB020", "anatomical_region": "abdomen", "metal_status": "non_metal", "stratum": "abdomen", "selection_order": 9},
    {"patient_id": "1ABB021", "anatomical_region": "abdomen", "metal_status": "non_metal", "stratum": "abdomen", "selection_order": 10},
    {"patient_id": "1ABB030", "anatomical_region": "abdomen", "metal_status": "non_metal", "stratum": "abdomen", "selection_order": 11},
    {"patient_id": "1ABB031", "anatomical_region": "abdomen", "metal_status": "non_metal", "stratum": "abdomen", "selection_order": 12},
)

DATASET_SOURCE = "LMUK-RADONC-PHYS-RES/DoseRAD2026"
DATASET_VERSION = "training-split-proton"
SELECTION_METHOD = "frozen_manual_stratified_v1"


def stratified_patient_ids() -> list[str]:
    return [r["patient_id"] for r in FROZEN_STRATIFIED]


def write_stratified_manifest(
    csv_path: str | Path,
    json_path: str | Path,
    software_version: str = "0.3.0",
) -> None:
    """Write the frozen stratified manifest and summary."""
    csv_path = Path(csv_path)
    json_path = Path(json_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "patient_id", "anatomical_region", "metal_status", "stratum",
        "selection_method", "selection_order", "selected",
        "eligibility_status", "exclusion_reason",
        "dataset_source", "dataset_version",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rec in FROZEN_STRATIFIED:
            writer.writerow({
                **rec,
                "selection_method": SELECTION_METHOD,
                "selected": True,
                "eligibility_status": "eligible",
                "exclusion_reason": "",
                "dataset_source": DATASET_SOURCE,
                "dataset_version": DATASET_VERSION,
            })

    by_region: dict[str, int] = {}
    by_metal: dict[str, int] = {}
    by_stratum: dict[str, int] = {}
    for rec in FROZEN_STRATIFIED:
        by_region[rec["anatomical_region"]] = by_region.get(rec["anatomical_region"], 0) + 1
        by_metal[rec["metal_status"]] = by_metal.get(rec["metal_status"], 0) + 1
        by_stratum[rec["stratum"]] = by_stratum.get(rec["stratum"], 0) + 1

    summary = {
        "total_selected": len(FROZEN_STRATIFIED),
        "counts_by_region": by_region,
        "counts_by_metal_status": by_metal,
        "counts_by_stratum": by_stratum,
        "frozen_patient_ids": stratified_patient_ids(),
        "dataset_source": DATASET_SOURCE,
        "dataset_version": DATASET_VERSION,
        "selection_method": SELECTION_METHOD,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "software_version": software_version,
        "note": (
            "Non-metal only; balanced by anatomical region. Metal patients excluded. "
            "were available. Do not describe as perfectly balanced."
        ),
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
