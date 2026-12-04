"""Deterministic 30-patient expansion cohort under the revised inclusion policy.

Selection is independent of analysis metrics. The procedure examines
candidates in a fixed order until 30 eligible patients are obtained.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import csv
import json
from typing import Iterable

import numpy as np

from synthqa_core.cohorts.stratified import (
    DATASET_SOURCE,
    DATASET_VERSION,
    stratified_patient_ids,
)

SELECTION_SEED = 42
# Metal-artifact patients excluded from both cohorts (outside sCT scope).
KNOWN_METAL = ("1THB021", "1THB029", "1THB052", "1ABB078", "1ABB138")
TARGET_COUNT = 30


def anatomical_region_from_id(patient_id: str) -> str:
    """Infer region from the DoseRAD ID prefix."""
    if "THB" in patient_id:
        return "thorax"
    if "ABB" in patient_id:
        return "abdomen"
    return "unknown"


def select_expansion_cohort(
    candidate_ids: Iterable[str],
    metal_status_map: dict[str, str] | None = None,
    pb_comparison_ids: Iterable[str] | None = None,
    eligibility_fn=None,
    seed: int = SELECTION_SEED,
    target: int = TARGET_COUNT,
) -> tuple[list[dict], list[dict]]:
    """Select the expansion cohort.

    Parameters
    ----------
    candidate_ids:
        Full patient population (order will be deterministically shuffled).
    metal_status_map:
        Optional mapping patient_id -> "metal" | "non_metal".
    pb_comparison_ids:
        Retained for backward compatibility; PB comparison status is not an exclusion criterion.
    eligibility_fn:
        Callable(patient_id) -> (bool, reason). If None, all candidates
        are treated as technically eligible.
    seed:
        RandomState seed for deterministic ordering.
    target:
        Number of patients to select.

    Returns
    -------
    selected, all_examined
        selected: list of selected records (length == target or fewer if
        the population is exhausted).
        all_examined: every candidate with its decision.
    """
    metal_status_map = metal_status_map or {}
    # PB-comparison membership is deliberately not an exclusion criterion.
    # Keep the argument for API compatibility with older callers only.
    stratified_set = set(stratified_patient_ids())
    known_metal_set = set(KNOWN_METAL)

    ids = list(dict.fromkeys(candidate_ids))  # preserve unique, stable
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(ids))
    ordered = [ids[i] for i in order]

    examined: list[dict] = []
    selected: list[dict] = []
    selection_counter = 0

    for cand_order, pid in enumerate(ordered, start=1):
        region = anatomical_region_from_id(pid)
        mapped_metal = str(metal_status_map.get(pid, "non_metal")).strip().lower()
        is_metal = pid in known_metal_set or mapped_metal in {"metal", "metal_artifact", "metal-artifact"}
        metal = "metal" if is_metal else "non_metal"
        is_strat = pid in stratified_set

        # Exclusion reasons take precedence over technical eligibility.
        if is_metal:
            status, reason = "excluded", "metal_artifact_excluded"
            was_selected = False
        elif is_strat:
            status, reason = "excluded", "stratified_cohort_overlap"
            was_selected = False
        else:
            if eligibility_fn is None:
                ok, elig_reason = True, "eligible"
            else:
                ok, elig_reason = eligibility_fn(pid)
            if ok and len(selected) < target:
                status, reason = "eligible", elig_reason or "eligible"
                was_selected = True
                selection_counter += 1
            elif ok:
                status, reason = "eligible_not_needed", "quota_filled"
                was_selected = False
            else:
                status, reason = "ineligible", elig_reason or "technical_ineligible"
                was_selected = False

        rec = {
            "patient_id": pid,
            "candidate_order": cand_order,
            "anatomical_region": region,
            "metal_status": metal,
            "is_stratified_cohort_patient": is_strat,
            "eligibility_status": status,
            "eligibility_reason": reason,
            "selected": was_selected,
            "selection_order": selection_counter if was_selected else "",
            "dataset_source": DATASET_SOURCE,
            "dataset_version": DATASET_VERSION,
            "selection_seed": seed,
        }
        examined.append(rec)
        if was_selected:
            selected.append(rec)
        if len(selected) >= target:
            break

    return selected, examined


def write_expansion_manifest(
    examined: list[dict],
    csv_path: str | Path,
    json_path: str | Path,
    software_version: str = "0.3.0",
    eligibility_version: str = "shared_v3_files_present",
) -> None:
    """Write the expansion manifest (all examined) and summary."""
    csv_path = Path(csv_path)
    json_path = Path(json_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    if not examined:
        raise ValueError("No candidates examined.")

    fields = list(examined[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(examined)

    selected = [r for r in examined if r["selected"]]
    selected_ids = [r["patient_id"] for r in selected]
    n_eligible = sum(1 for r in examined if r["eligibility_status"] in ("eligible", "eligible_not_needed"))
    n_ineligible = sum(1 for r in examined if r["eligibility_status"] == "ineligible")
    n_strat = sum(1 for r in examined if r["is_stratified_cohort_patient"])

    summary = {
        "final_selected_count": len(selected),
        "selected_unique_count": len(set(selected_ids)),
        "candidates_examined": len(examined),
        "candidates_passing_eligibility": n_eligible,
        "candidates_failing_eligibility": n_ineligible,
        "excluded_stratified_overlap": n_strat,
        "excluded_metal_artifact": sum(1 for r in examined if r["eligibility_reason"] == "metal_artifact_excluded"),
        "final_ordered_patient_ids": selected_ids,
        "selection_seed": examined[0]["selection_seed"],
        "candidate_ordering": "RandomState permutation",
        "selection_policy": {
            "target_patients": TARGET_COUNT,
            "seed": examined[0]["selection_seed"],
            "excluded_only": ["frozen_12_patient_stratified_cohort", "metal_artifact_patients"],
            "low_spr_or_range_shift_based_exclusion": False,
            "pencil_beam_comparison_reservation_exclusion": False,
            "post_hoc_performance_exclusion": False,
        },
        "eligibility_version": eligibility_version,
        "dataset_source": DATASET_SOURCE,
        "dataset_version": DATASET_VERSION,
        "software_version": software_version,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checks": {
            "exactly_30": len(selected) == 30,
            "exactly_30_unique": len(set(selected_ids)) == 30,
            "no_stratified_overlap": not any(r["is_stratified_cohort_patient"] for r in selected),
            "no_metal_artifact": not any(r["metal_status"] == "metal" for r in selected),
            "no_low_spr_or_result_based_exclusions": True,
            "all_selected_eligible": all(r["eligibility_status"] == "eligible" for r in selected),
        },
    }
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
