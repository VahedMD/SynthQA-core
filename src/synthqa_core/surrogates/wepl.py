
"""Voxel-wise water-equivalent path length (WEPL) calculations.

The implementation assumes piecewise-constant SPR values within each
voxel and uses Siddon traversal segments to integrate along a ray.

Sign convention
---------------
    delta_WEPL = WEPL_sCT - WEPL_CT

A positive delta_WEPL indicates a greater water-equivalent path length
in the sCT than in the reference CT.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from synthqa_core.surrogates.siddon import SiddonSegments


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def _validate_spr(
    spr: NDArray[np.floating],
    segments: SiddonSegments,
) -> None:
    """Validate SPR array dimensions and ray segment indices.

    This function deliberately does not scan the complete 3D SPR volume.
    For plan-level processing, full-volume validation should be performed
    once before iterating over rays.

    Values sampled along the current ray are checked by the calculation
    functions below.
    """
    if not isinstance(spr, np.ndarray):
        raise TypeError("SPR input must be a NumPy array.")

    if spr.ndim != 3:
        raise ValueError(
            f"SPR array must be 3D (ZYX); received {spr.ndim} dimensions."
        )

    if not np.issubdtype(spr.dtype, np.number):
        raise TypeError("SPR array must contain numeric values.")

    indices = segments.indices_zyx
    lengths = segments.lengths_mm

    if indices.ndim != 2 or indices.shape[1] != 3:
        raise ValueError(
            "Segment indices must have shape (N, 3) in ZYX order."
        )

    if lengths.ndim != 1:
        raise ValueError("Segment lengths must be a one-dimensional array.")

    if len(indices) != len(lengths):
        raise ValueError(
            "Number of segment indices must match the number of lengths."
        )
  
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("Segment indices must be integers.")

    if not np.all(np.isfinite(lengths)):
        raise ValueError("Segment lengths must be finite.")

    if np.any(lengths <= 0.0):
        raise ValueError("All segment lengths must be positive.")

    if np.any(indices < 0):
        raise ValueError("Segment indices cannot be negative.")

    shape = np.asarray(spr.shape, dtype=np.int64)

    if np.any(indices >= shape):
        raise IndexError(
            "At least one segment index lies outside the SPR volume."
        )


def _sample_spr(
    spr: NDArray[np.floating],
    segments: SiddonSegments,
) -> FloatArray:
    """Sample SPR values at the voxel indices traversed by a ray."""
    _validate_spr(spr, segments)

    indices = segments.indices_zyx
    voxel_spr = np.asarray(
        spr[
            indices[:, 0],
            indices[:, 1],
            indices[:, 2],
        ],
        dtype=np.float64,
    )

    if not np.all(np.isfinite(voxel_spr)):
        raise ValueError("SPR values along the ray must be finite.")

    if np.any(voxel_spr <= 0.0):
        raise ValueError("SPR values along the ray must be positive.")

    return voxel_spr


def calculate_wepl(
    spr: NDArray[np.floating],
    segments: SiddonSegments,
) -> float:
    """Calculate total WEPL along a ray.

    WEPL = sum_i(SPR_i * delta_s_i)

    Parameters
    ----------
    spr:
        Three-dimensional SPR volume in ZYX array order.
    segments:
        Siddon traversal segments for the ray.

    Returns
    -------
    float
        Total water-equivalent path length in mm.
    """
    voxel_spr = _sample_spr(spr, segments)
    lengths = np.asarray(segments.lengths_mm, dtype=np.float64)

    return float(np.sum(voxel_spr * lengths, dtype=np.float64))


def calculate_delta_wepl(
    spr_ct: NDArray[np.floating],
    spr_sct: NDArray[np.floating],
    segments: SiddonSegments,
) -> float:
    """Calculate the total WEPL difference between sCT and CT.

    Sign convention:
        delta_WEPL = WEPL_sCT - WEPL_CT

    Equivalent discrete expression:
        delta_WEPL = sum_i((SPR_sCT_i - SPR_CT_i) * delta_s_i)

    Both volumes are sampled using the same Siddon indices and segment
    lengths to ensure a consistent ray path.

    Parameters
    ----------
    spr_ct:
        Reference CT SPR volume in ZYX array order.
    spr_sct:
        Synthetic CT SPR volume in ZYX array order.
    segments:
        Siddon traversal segments shared by both volumes.

    Returns
    -------
    float
        WEPL difference in mm.
    """
    if spr_ct.shape != spr_sct.shape:
        raise ValueError(
            "CT and sCT SPR volumes must have identical shapes; "
            f"received {spr_ct.shape} and {spr_sct.shape}."
        )

    ct_values = _sample_spr(spr_ct, segments)
    sct_values = _sample_spr(spr_sct, segments)

    lengths = np.asarray(segments.lengths_mm, dtype=np.float64)

    delta_wepl = np.sum(
        (sct_values - ct_values) * lengths,
        dtype=np.float64,
    )

    return float(delta_wepl)


def calculate_cumulative_wepl(
    spr: NDArray[np.floating],
    segments: SiddonSegments,
) -> FloatArray:
    """Calculate cumulative WEPL along a ray.

    The returned array contains the cumulative WEPL at the end of each
    traversed voxel segment:

        cumulative_WEPL[k] = sum_{i=1}^{k}(SPR_i * delta_s_i)

    Returns
    -------
    numpy.ndarray
        One-dimensional cumulative WEPL array in mm, with one value
        per Siddon segment.
    """
    voxel_spr = _sample_spr(spr, segments)
    lengths = np.asarray(segments.lengths_mm, dtype=np.float64)

    contributions = voxel_spr * lengths

    return np.cumsum(contributions, dtype=np.float64)


def calculate_cumulative_delta_wepl(
    spr_ct: NDArray[np.floating],
    spr_sct: NDArray[np.floating],
    segments: SiddonSegments,
) -> FloatArray:
    """Calculate cumulative WEPL difference along a ray.

    Sign convention:
        delta_WEPL = WEPL_sCT - WEPL_CT

    The k-th output value represents the accumulated WEPL difference
    from the ray entry point through the end of segment k.

    Returns
    -------
    numpy.ndarray
        One-dimensional cumulative delta-WEPL array in mm, with one
        value per Siddon segment.
    """
    if spr_ct.shape != spr_sct.shape:
        raise ValueError(
            "CT and sCT SPR volumes must have identical shapes; "
            f"received {spr_ct.shape} and {spr_sct.shape}."
        )

    ct_values = _sample_spr(spr_ct, segments)
    sct_values = _sample_spr(spr_sct, segments)

    lengths = np.asarray(segments.lengths_mm, dtype=np.float64)

    contributions = (sct_values - ct_values) * lengths

    return np.cumsum(contributions, dtype=np.float64)
