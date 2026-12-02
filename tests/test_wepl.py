
import numpy as np
import pytest

from synthqa_core.surrogates.siddon import (
    SiddonGeometry,
    siddon_traverse,
)
from synthqa_core.surrogates.wepl import (
    calculate_wepl,
    calculate_delta_wepl,
    calculate_cumulative_wepl,
    calculate_cumulative_delta_wepl,
)


@pytest.fixture
def geometry():
    return SiddonGeometry(
        shape_zyx=(3, 3, 6),
        spacing_xyz=(1.0, 1.0, 2.0),
        origin_xyz=(0.0, 0.0, 0.0),
        direction=(
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        ),
    )


@pytest.fixture
def segments(geometry):
    return siddon_traverse(
        (-2.0, 1.0, 2.0),
        (8.0, 1.0, 2.0),
        geometry,
    )


def test_constant_spr_wepl(segments):
    spr = np.full((3, 3, 6), 1.2)

    assert calculate_wepl(spr, segments) == pytest.approx(7.2)


def test_delta_wepl_sign_convention(segments):
    ct = np.full((3, 3, 6), 1.0)
    sct = np.full((3, 3, 6), 1.1)

    # Six mm inside the image, with +0.1 SPR difference.
    assert calculate_delta_wepl(ct, sct, segments) == pytest.approx(0.6)


def test_negative_delta_wepl(segments):
    ct = np.full((3, 3, 6), 1.1)
    sct = np.full((3, 3, 6), 1.0)

    assert calculate_delta_wepl(ct, sct, segments) == pytest.approx(-0.6)


def test_cumulative_wepl(segments):
    spr = np.full((3, 3, 6), 1.2)

    result = calculate_cumulative_wepl(spr, segments)

    np.testing.assert_allclose(
        result,
        np.arange(1, 7) * 1.2,
    )


def test_cumulative_delta_wepl(segments):
    ct = np.full((3, 3, 6), 1.0)
    sct = np.full((3, 3, 6), 1.1)

    result = calculate_cumulative_delta_wepl(ct, sct, segments)

    np.testing.assert_allclose(
        result,
        np.arange(1, 7) * 0.1,
    )


def test_total_equals_final_cumulative_value(segments):
    spr = np.random.default_rng(42).uniform(
        0.8, 1.5, size=(3, 3, 6)
    )

    total = calculate_wepl(spr, segments)
    cumulative = calculate_cumulative_wepl(spr, segments)

    assert total == pytest.approx(cumulative[-1])


def test_ct_and_sct_must_have_same_shape(segments):
    ct = np.ones((3, 3, 6))
    sct = np.ones((3, 3, 5))

    with pytest.raises(ValueError):
        calculate_delta_wepl(ct, sct, segments)


def test_nonpositive_spr_is_rejected(segments):
    spr = np.ones((3, 3, 6))
    spr[1, 1, 2] = 0.0

    with pytest.raises(ValueError):
        calculate_wepl(spr, segments)


def test_empty_ray():
    geometry = SiddonGeometry(
        shape_zyx=(3, 3, 3),
        spacing_xyz=(1.0, 1.0, 1.0),
        origin_xyz=(0.0, 0.0, 0.0),
        direction=(
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        ),
    )

    empty_segments = siddon_traverse(
        (-2.0, 10.0, 1.0),
        (5.0, 10.0, 1.0),
        geometry,
    )

    spr = np.ones((3, 3, 3))

    assert calculate_wepl(spr, empty_segments) == 0.0
    assert calculate_delta_wepl(spr, spr, empty_segments) == 0.0
    assert calculate_cumulative_wepl(spr, empty_segments).size == 0
