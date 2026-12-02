
from pathlib import Path
from typing import Any

import numpy as np
import SimpleITK as sitk


def load_image(file_path: str | Path) -> dict[str, Any]:
    """
    Load a 3D medical image using SimpleITK.

    Returns
    -------
    dict
        array:
            NumPy array in (Z, Y, X) order.
        spacing_xyz:
            Physical voxel spacing in (X, Y, Z), mm.
        origin_xyz:
            Physical origin in (X, Y, Z), mm.
        direction:
            Flattened 3x3 direction cosine matrix.
        shape_zyx:
            NumPy array dimensions.
        size_xyz:
            Image dimensions in physical-axis order.
        dtype:
            NumPy data type.
        source:
            Resolved input path.
    """
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    image = sitk.ReadImage(str(path))

    if image.GetDimension() != 3:
        raise ValueError(
            f"Expected a 3D image, got {image.GetDimension()}D"
        )

    array = sitk.GetArrayFromImage(image)

    if array.ndim != 3:
        raise ValueError(
            f"Expected a 3D NumPy array, got shape {array.shape}"
        )

    return {
        "array": array,
        "spacing_xyz": tuple(image.GetSpacing()),
        "origin_xyz": tuple(image.GetOrigin()),
        "direction": tuple(image.GetDirection()),
        "shape_zyx": tuple(array.shape),
        "size_xyz": tuple(image.GetSize()),
        "dtype": str(array.dtype),
        "source": str(path.resolve()),
    }


def get_image_metadata(file_path: str | Path) -> dict:
    """
    Read image metadata without loading the voxel array.
    """
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")

    image = sitk.ReadImage(str(path))

    return {
        "dimension": image.GetDimension(),
        "spacing_xyz": tuple(image.GetSpacing()),
        "origin_xyz": tuple(image.GetOrigin()),
        "direction": tuple(image.GetDirection()),
        "size_xyz": tuple(image.GetSize()),
    }
