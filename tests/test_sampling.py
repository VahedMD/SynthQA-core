import pytest

from synthqa_core.risk.sampling import (
    BALANCED_120_BEAMS,
    BALANCED_120_RAYS,
    balanced_120_keys,
    select_balanced_120,
    validate_balanced_120_keys,
)


def test_balanced_120_has_exact_12_by_5_by_2_design():
    keys = balanced_120_keys()
    assert len(keys) == 120
    assert {b for b, _, _ in keys} == set(BALANCED_120_BEAMS)
    assert {r for _, r, _ in keys} == set(BALANCED_120_RAYS)
    assert {l for _, _, l in keys} == {0, 1}
    validate_balanced_120_keys(keys)


def test_balanced_120_selection_requires_all_design_keys():
    full = {
        (beam, ray, beamlet)
        for beam in range(36)
        for ray in range(15)
        for beamlet in range(2)
    }
    selected = select_balanced_120(full)
    assert selected == balanced_120_keys()


def test_balanced_120_rejects_missing_plan_key():
    full = balanced_120_keys()
    full.remove((33, 14, 1))
    with pytest.raises(ValueError, match="missing"):
        select_balanced_120(full)


def test_balanced_120_validation_rejects_wrong_subset():
    keys = balanced_120_keys()
    keys.remove((33, 14, 1))
    keys.add((34, 14, 1))
    with pytest.raises(ValueError, match="mismatch"):
        validate_balanced_120_keys(keys)
