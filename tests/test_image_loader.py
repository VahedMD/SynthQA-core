
import numpy as np
import pytest
import SimpleITK as sitk

from synthqa_core.io.image_loader import (
    load_image,
    get_image_metadata,
)


@pytest.fixture
def synthetic_mha(tmp_path):
    # Deliberately non-isotropic image.
    array = np.arange(5 * 6 * 7, dtype=np.float32).reshape(
        5, 6, 7
    )

    image = sitk.GetImageFromArray(array)

    image.SetSpacing((1.0, 1.0, 3.0))
    image.SetOrigin((10.0, 20.0, 30.0))

    path = tmp_path / "test_image.mha"
    sitk.WriteImage(image, str(path))

    return path, array


def test_image_array_order(synthetic_mha):
    path, expected = synthetic_mha

    result = load_image(path)

    assert result["array"].shape == (5, 6, 7)
    assert result["shape_zyx"] == (5, 6, 7)
    assert np.array_equal(result["array"], expected)


def test_spacing_order(synthetic_mha):
    path, _ = synthetic_mha

    result = load_image(path)

    assert result["spacing_xyz"] == (1.0, 1.0, 3.0)


def test_origin(synthetic_mha):
    path, _ = synthetic_mha

    result = load_image(path)

    assert result["origin_xyz"] == (10.0, 20.0, 30.0)


def test_metadata_without_array(synthetic_mha):
    path, _ = synthetic_mha

    metadata = get_image_metadata(path)

    assert metadata["dimension"] == 3
    assert metadata["size_xyz"] == (7, 6, 5)
    assert metadata["spacing_xyz"] == (1.0, 1.0, 3.0)


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        load_image("nonexistent.mha")
