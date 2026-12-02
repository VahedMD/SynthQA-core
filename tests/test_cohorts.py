"""Tests for reproducible cohort selection."""
from synthqa_core.cohorts.stratified import (
    FROZEN_STRATIFIED,
    stratified_patient_ids,
)
from synthqa_core.cohorts.expansion import (
    select_expansion_cohort,
    EXPLICIT_HOLDOUTS,
)


def test_stratified_is_frozen_12():
    ids = stratified_patient_ids()
    assert len(ids) == 12
    assert len(set(ids)) == 12
    # Expected stratum counts
    from collections import Counter
    strata = Counter(r["stratum"] for r in FROZEN_STRATIFIED)
    assert strata["thorax_metal"] == 3
    assert strata["thorax_non_metal"] == 3
    assert strata["abdomen_metal"] == 2
    assert strata["abdomen_non_metal"] == 4


def test_expansion_excludes_stratified_and_holdout():
    # Synthetic population large enough to fill 30 after exclusions.
    pop = [f"1THB{i:03d}" for i in range(1, 40)] + [f"1ABB{i:03d}" for i in range(1, 40)]
    pop.append("1THB121")
    selected, examined = select_expansion_cohort(pop, target=30)
    sel_ids = [r["patient_id"] for r in selected]
    assert len(sel_ids) == 30
    assert len(set(sel_ids)) == 30
    # No stratified overlap
    strat = set(stratified_patient_ids())
    assert not (set(sel_ids) & strat)
    # Holdout excluded
    assert "1THB121" not in sel_ids
    # Holdout recorded
    hold = [r for r in examined if r["patient_id"] == "1THB121"]
    assert hold and hold[0]["eligibility_reason"] == "explicit_predefined_holdout"


def test_expansion_is_deterministic():
    pop = [f"P{i:03d}" for i in range(100)]
    a, _ = select_expansion_cohort(pop, target=30)
    b, _ = select_expansion_cohort(pop, target=30)
    assert [r["patient_id"] for r in a] == [r["patient_id"] for r in b]
