
import numpy as np
import pytest

from synthqa_core.surrogates.siddon import (
    SiddonGeometry,
    integrate_voxel_values,
    siddon_traverse,
)


@pytest.fixture
def geometry():
    return SiddonGeometry(
        shape_zyx=(4, 5, 6),
        spacing_xyz=(1.0, 1.0, 2.0),
        origin_xyz=(0.0, 0.0, 0.0),
        direction=(
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        ),
    )


def test_axis_aligned_ray(geometry):
    # Along X through the center of voxel (z=1, y=2).
    result = siddon_traverse(
        (-2.0, 2.0, 2.0),
        (8.0, 2.0, 2.0),
        geometry,
    )

    assert result.n_segments == 6
    np.testing.assert_array_equal(
        result.indices_zyx,
        np.array([[1, 2, x] for x in range(6)]),
    )
    np.testing.assert_allclose(result.lengths_mm, 1.0)
    assert result.total_length_mm == pytest.approx(6.0)


def test_anisotropic_z_traversal(geometry):
    result = siddon_traverse(
        (2.0, 2.0, -2.0),
        (2.0, 2.0, 10.0),
        geometry,
    )

    assert result.n_segments == 4
    np.testing.assert_array_equal(
        result.indices_zyx,
        np.array([[z, 2, 2] for z in range(4)]),
    )
    np.testing.assert_allclose(result.lengths_mm, 2.0)
    assert result.total_length_mm == pytest.approx(8.0)


def test_ray_outside_image_returns_empty(geometry):
    result = siddon_traverse(
        (-2.0, 10.0, 2.0),
        (8.0, 10.0, 2.0),
        geometry,
    )

    assert result.n_segments == 0
    assert result.total_length_mm == 0.0


def test_constant_image_integral(geometry):
    image = np.ones(geometry.shape_zyx, dtype=np.float64) * 1.5

    result = siddon_traverse(
        (-2.0, 2.0, 2.0),
        (8.0, 2.0, 2.0),
        geometry,
    )

    wepl = integrate_voxel_values(image, result)

    assert wepl == pytest.approx(9.0)


def test_zero_length_ray_raises(geometry):
    with pytest.raises(ValueError):
        siddon_traverse(
            (1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0),
            geometry,
        )


def test_rotated_image_geometry():
    # 90-degree rotation around Z.
    geometry = SiddonGeometry(
        shape_zyx=(2, 3, 4),
        spacing_xyz=(1.0, 1.0, 1.0),
        origin_xyz=(10.0, 20.0, 30.0),
        direction=(
            0.0, -1.0, 0.0,
            1.0,  0.0, 0.0,
            0.0,  0.0, 1.0,
        ),
    )

    # Continuous index X: 0 -> 4 maps to physical Y: 20 -> 24.
    result = siddon_traverse(
        (10.0, 19.0, 30.0),
        (10.0, 25.0, 30.0),
        geometry,
    )

    assert result.n_segments == 4
    np.testing.assert_array_equal(
        result.indices_zyx,
        np.array([[0, 0, x] for x in range(4)]),
    )
    np.testing.assert_allclose(result.lengths_mm, 1.0)
