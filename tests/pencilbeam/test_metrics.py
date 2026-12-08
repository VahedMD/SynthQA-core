import numpy as np
import pytest

from synthqa_core.pencilbeam.metrics import compare_profiles, fit_reference_scale


def test_fit_reference_scale_recovers_single_scalar():
    reference = np.array([0.0, 2.0, 4.0, 6.0])
    calculated = np.array([0.0, 1.0, 2.0, 3.0])
    mask = reference > 0
    assert fit_reference_scale(reference, calculated, mask) == pytest.approx(2.0)


def test_compare_profiles_exact_match():
    values = np.array([0.0, 1.0, 3.0, 2.0])
    result = compare_profiles(values, values.copy())
    assert result["n"] == 4
    assert result["mae"] == pytest.approx(0.0)
    assert result["rmse"] == pytest.approx(0.0)
    assert result["pearson_r"] == pytest.approx(1.0)


def test_compare_profiles_mask_and_nan_handling():
    ref = np.array([1.0, 2.0, np.nan, 4.0])
    est = np.array([2.0, 2.0, 5.0, 5.0])
    result = compare_profiles(ref, est, np.array([True, True, True, False]))
    assert result["n"] == 2
    assert result["mae"] == pytest.approx(0.5)


def test_fit_scale_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        fit_reference_scale(np.ones(3), np.ones(2), np.ones(3, dtype=bool))
