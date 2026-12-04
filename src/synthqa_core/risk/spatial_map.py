"""Sparse spatial aggregation of ray-wise WEPL--dose-gradient risk profiles.

The map is a sampled-beamlet risk representation, not a treatment-plan dose
or a calibrated prediction of absolute dose error. No fluence/MU weighting is
applied. Each finite Siddon segment contributes its ray-wise risk value to the
corresponding CT voxel.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SparseRiskMap:
    """Sparse CT-grid risk map.

    ``flat_indices`` are C-order flattened ZYX voxel indices. ``risk_max`` and
    ``risk_mean`` aggregate finite segment-risk contributions at each voxel.
    ``n_contributors`` counts segment contributions, not unique treatment
    fields or monitor-unit-weighted contributions.
    """

    shape_zyx: tuple[int, int, int]
    flat_indices: NDArray[np.int64]
    risk_max: NDArray[np.float32]
    risk_mean: NDArray[np.float32]
    n_contributors: NDArray[np.uint32]

    @property
    def n_voxels(self) -> int:
        return int(self.flat_indices.size)

    def to_dense(
        self,
        statistic: str = "max",
        *,
        fill_value: float = np.nan,
    ) -> NDArray[np.float32]:
        """Expand one sparse statistic to a dense ZYX array.

        Voxels not traversed by any finite-risk segment retain ``fill_value``.
        """
        if statistic not in {"max", "mean", "count"}:
            raise ValueError("statistic must be 'max', 'mean', or 'count'")
        if statistic == "max":
            values = self.risk_max
        elif statistic == "mean":
            values = self.risk_mean
        else:
            values = self.n_contributors.astype(np.float32)
        dense = np.full(int(np.prod(self.shape_zyx)), fill_value, dtype=np.float32)
        dense[self.flat_indices] = values
        return dense.reshape(self.shape_zyx)


def aggregate_segment_risks(
    shape_zyx: tuple[int, int, int],
    contributions: Iterable[tuple[NDArray, NDArray]],
) -> SparseRiskMap:
    """Aggregate ``(indices_zyx, risk_values)`` from multiple beamlets.

    The maximum is a conservative sampled-beamlet envelope. The mean is the
    arithmetic mean across finite segment contributions. Neither aggregation
    is fluence/MU weighted. Risk values must be non-negative, as produced by
    |cumulative ΔWEPL| * |dD/ds|.
    """
    shape = tuple(int(v) for v in shape_zyx)
    if len(shape) != 3 or any(v <= 0 for v in shape):
        raise ValueError("shape_zyx must contain three positive dimensions")

    flat_parts: list[NDArray[np.int64]] = []
    risk_parts: list[NDArray[np.float64]] = []
    for indices_zyx, risk_values in contributions:
        indices = np.asarray(indices_zyx, dtype=np.int64)
        risk = np.asarray(risk_values, dtype=np.float64)
        if indices.ndim != 2 or indices.shape[1] != 3:
            raise ValueError("indices_zyx must have shape (N, 3)")
        if risk.ndim != 1 or risk.size != indices.shape[0]:
            raise ValueError("risk_values must have one value per Siddon segment")
        if indices.size == 0:
            continue
        if np.any(indices < 0) or np.any(indices >= np.asarray(shape)[None, :]):
            raise IndexError("Siddon voxel index lies outside shape_zyx")
        finite = np.isfinite(risk)
        if not np.any(finite):
            continue
        vals = risk[finite]
        if np.any(vals < 0):
            raise ValueError("risk values must be non-negative")
        idx = indices[finite]
        flat = np.ravel_multi_index(idx.T, shape).astype(np.int64, copy=False)
        flat_parts.append(flat)
        risk_parts.append(vals)

    if not flat_parts:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float32)
        empty_n = np.empty(0, dtype=np.uint32)
        return SparseRiskMap(shape, empty_i, empty_f, empty_f.copy(), empty_n)

    all_flat = np.concatenate(flat_parts)
    all_risk = np.concatenate(risk_parts)
    unique_flat, inverse, counts = np.unique(
        all_flat, return_inverse=True, return_counts=True
    )
    max_values = np.full(unique_flat.size, -np.inf, dtype=np.float64)
    np.maximum.at(max_values, inverse, all_risk)
    sums = np.bincount(inverse, weights=all_risk, minlength=unique_flat.size)
    means = sums / counts

    return SparseRiskMap(
        shape_zyx=shape,
        flat_indices=unique_flat.astype(np.int64, copy=False),
        risk_max=max_values.astype(np.float32),
        risk_mean=means.astype(np.float32),
        n_contributors=counts.astype(np.uint32),
    )
