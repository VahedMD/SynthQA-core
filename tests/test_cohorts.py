"""Tests for reproducible cohort selection under the current protocol."""
from synthqa_core.cohorts.stratified import FROZEN_STRATIFIED, stratified_patient_ids
from synthqa_core.cohorts.expansion import KNOWN_METAL, select_expansion_cohort


def test_stratified_is_frozen_12_nonmetal():
    ids = stratified_patient_ids()
    assert len(ids) == 12
    assert len(set(ids)) == 12
    assert all(r["metal_status"] == "non_metal" for r in FROZEN_STRATIFIED)


def test_expansion_excludes_only_stratified_and_metal():
    pop = (
        [f"1THB{i:03d}" for i in range(1, 160)]
        + [f"1ABB{i:03d}" for i in range(1, 180)]
    )
    selected, _ = select_expansion_cohort(
        pop, pb_comparison_ids=["1THB121"], target=30
    )
    ids = {r["patient_id"] for r in selected}
    assert len(ids) == 30
    assert not (ids & set(stratified_patient_ids()))
    assert not (ids & set(KNOWN_METAL))

    # A former holdout is eligible when it occurs in the candidate population.
    small = ["1THB121"] + [f"Q{i:03d}" for i in range(29)]
    selected_small, _ = select_expansion_cohort(
        small, pb_comparison_ids=["1THB121"], target=30
    )
    assert "1THB121" in {r["patient_id"] for r in selected_small}


def test_expansion_is_deterministic():
    pop = [f"P{i:03d}" for i in range(100)]
    a, _ = select_expansion_cohort(pop, target=30)
    b, _ = select_expansion_cohort(pop, target=30)
    assert [r["patient_id"] for r in a] == [r["patient_id"] for r in b]


def test_metal_status_map_excludes_additional_metal_cases():
    pop = ["P001", "P002"] + [f"P{i:03d}" for i in range(3, 32)]
    metal_map = {"P001": "metal", "P002": "non_metal"}
    selected, _ = select_expansion_cohort(
        pop, metal_status_map=metal_map, target=30
    )
    ids = {r["patient_id"] for r in selected}
    assert "P001" not in ids
    assert "P002" in ids
