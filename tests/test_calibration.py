
import numpy as np

from synthqa_core.calibration.hu_to_density import (
    hu_to_density,
    DOSERAD_HU_DENSITY_CURVE,
)


def test_calibration_anchor_points():
    hu = DOSERAD_HU_DENSITY_CURVE[:, 0]
    expected = DOSERAD_HU_DENSITY_CURVE[:, 1]

    actual = hu_to_density(hu)

    np.testing.assert_allclose(actual, expected)



def test_hu_zero():
    density = hu_to_density(0)

    assert np.isclose(
        float(density),
        1.005735,
        atol=1e-6,
    )



def test_non_monotonic_transition():
    result = hu_to_density(np.array([-10, -9, 120, 121]))

    assert result[1] < result[0]
    assert result[3] < result[2]


def test_clipping():
    result = hu_to_density(np.array([-2000, 5000]))

    expected = np.array([
        1.2e-3,
        3.698428,
    ])

    np.testing.assert_allclose(result, expected)


def test_no_clipping():
    import pytest

    with pytest.raises(ValueError):
        hu_to_density(np.array([-2000, 5000]), clip=False)
