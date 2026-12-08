"""SPR validity regimes and anatomical Model-B exposure bookkeeping."""
from __future__ import annotations

import numpy as np


def classify_spr_validity(spr_ref_r80: float) -> str:
    """Classify local reference SPR at R80 using the frozen study boundaries.

    <0.5: outside validity; [0.5, 0.9]: intermediate; (0.9, 1.1):
    soft tissue; >=1.1: bone. Missing/non-finite values are unclassifiable.
    """
    try:
        value = float(spr_ref_r80)
    except (TypeError, ValueError):
        return "unclassifiable"
    if not np.isfinite(value) or value <= 0.0:
        return "unclassifiable"
    if value < 0.5:
        return "low_spr_outside_validity"
    if value <= 0.9:
        return "intermediate"
    if value < 1.1:
        return "soft_tissue"
    return "bone"


def low_spr_path_flag(spr_ref: np.ndarray | None) -> bool | None:
    """Whether any sampled reference-CT segment along the full ray has SPR<0.5."""
    if spr_ref is None:
        return None
    values = np.asarray(spr_ref, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return bool(np.any(finite < 0.5))


def modified_voxel_intersection_to_depth(
    indices_zyx: np.ndarray,
    lengths_mm: np.ndarray,
    modified_voxel_mask: np.ndarray,
    depth_mm: float,
) -> tuple[bool | None, int]:
    """Test whether Siddon segments before ``depth_mm`` intersect modified voxels.

    A segment is included when its entry depth is strictly before the queried
    depth. Thus the voxel containing a depth inside its segment is included,
    while a segment beginning exactly at the queried depth is excluded.
    Returns (None, 0) when depth or segment data are unavailable.
    """
    indices = np.asarray(indices_zyx, dtype=np.int64)
    lengths = np.asarray(lengths_mm, dtype=np.float64)
    mask = np.asarray(modified_voxel_mask, dtype=bool)
    depth = float(depth_mm)
    if (not np.isfinite(depth) or depth < 0.0 or indices.ndim != 2
            or indices.shape[1] != 3 or lengths.ndim != 1
            or len(indices) != len(lengths) or len(lengths) == 0):
        return None, 0
    if np.any(lengths <= 0.0) or not np.all(np.isfinite(lengths)):
        raise ValueError("Siddon segment lengths must be finite and positive.")
    if np.any(indices < 0) or np.any(indices >= np.asarray(mask.shape)):
        raise IndexError("Siddon segment index lies outside modified-voxel mask.")
    starts = np.concatenate(([0.0], np.cumsum(lengths[:-1], dtype=np.float64)))
    included = starts < depth
    if not np.any(included):
        return False, 0
    hit = mask[indices[included, 0], indices[included, 1], indices[included, 2]]
    count = int(np.count_nonzero(hit))
    return bool(count > 0), count


def spr_at_depth(
    path_mm: np.ndarray,
    spr_ref: np.ndarray | None,
    depth_mm: float,
) -> float:
    """Linearly interpolate reference SPR at a physical path depth.

    Returns NaN when depth or either local bracketing SPR sample is unavailable.
    """
    path = np.asarray(path_mm, dtype=np.float64)
    if spr_ref is None:
        return float("nan")
    spr = np.asarray(spr_ref, dtype=np.float64)
    depth = float(depth_mm)
    if path.ndim != 1 or spr.shape != path.shape or path.size < 2:
        return float("nan")
    if not np.isfinite(depth) or not np.all(np.isfinite(path)):
        return float("nan")
    if np.any(np.diff(path) <= 0.0) or depth < path[0] or depth > path[-1]:
        return float("nan")

    right = int(np.searchsorted(path, depth, side="left"))
    if right < path.size and path[right] == depth:
        value = float(spr[right])
        return value if np.isfinite(value) else float("nan")
    if right == 0 or right >= path.size:
        return float("nan")
    left = right - 1
    if not (np.isfinite(spr[left]) and np.isfinite(spr[right])):
        return float("nan")
    fraction = (depth - path[left]) / (path[right] - path[left])
    return float(spr[left] + fraction * (spr[right] - spr[left]))


def validity_qualified_first_order_mm(raw_estimate_mm: float, spr_ref_r80: float) -> float:
    """Return raw first-order estimate only when SPR_R80 >= 0.5.

    The raw estimate is retained separately. This is a study-defined
    validity qualification, not a clinical acceptance threshold.
    """
    raw = float(raw_estimate_mm)
    spr = float(spr_ref_r80)
    if not (np.isfinite(raw) and np.isfinite(spr) and spr >= 0.5):
        return float("nan")
    return raw
