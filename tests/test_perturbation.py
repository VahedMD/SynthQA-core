"""Tests for controlled HU perturbations."""
import numpy as np
import pytest

from synthqa_core.calibration.doserad_materials import DOSERAD_HU_MAX, DOSERAD_HU_MIN
from synthqa_core.surrogates.perturbation import (
    apply_global_hu_offset,
    apply_slab_hu_offset,
)


def test_global_offset_positive():
    hu = np.zeros((2, 2, 2), dtype=np.float32)
    out = apply_global_hu_offset(hu, 50.0, clip_to_calibration=False)
    np.testing.assert_allclose(out, 50.0)


def test_global_offset_clips():
    hu = np.full((2, 2, 2), 3990.0)
    out = apply_global_hu_offset(hu, 50.0, clip_to_calibration=True)
    assert np.all(out <= DOSERAD_HU_MAX)
    assert np.all(out >= DOSERAD_HU_MIN)


def test_slab_offset_axis0():
    hu = np.zeros((4, 3, 3), dtype=np.float32)
    out = apply_slab_hu_offset(hu, 100.0, axis=0, start=1, stop=3, clip_to_calibration=False)
    assert np.all(out[1:3] == 100.0)
    assert np.all(out[0] == 0.0)
    assert np.all(out[3] == 0.0)


def test_slab_invalid_range_raises():
    hu = np.zeros((4, 3, 3))
    with pytest.raises(ValueError):
        apply_slab_hu_offset(hu, 10.0, axis=0, start=2, stop=2)


def test_model_a_is_plus_50():
    from synthqa_core.surrogates.perturbation import apply_model_a
    hu = np.zeros((2, 2, 2))
    out = apply_model_a(hu)
    np.testing.assert_allclose(out, 50.0)


def test_model_b_only_affects_bone():
    from synthqa_core.surrogates.perturbation import apply_model_b
    hu = np.array([[[0.0, 200.0, 301.0, 1000.0]]])
    out = apply_model_b(hu)
    # Soft tissue unchanged; bone reduced by 200.
    assert out[0, 0, 0] == pytest.approx(0.0)
    assert out[0, 0, 1] == pytest.approx(200.0)
    assert out[0, 0, 2] == pytest.approx(101.0)
    assert out[0, 0, 3] == pytest.approx(800.0)
