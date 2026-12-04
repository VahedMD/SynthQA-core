from __future__ import annotations

import numpy as np
import pytest

from synthqa_core.risk.spatial_map import aggregate_segment_risks


def test_sparse_risk_map_max_mean_and_counts():
    shape = (3, 3, 3)
    idx1 = np.array([[0, 0, 0], [0, 0, 1], [1, 1, 1]])
    risk1 = np.array([1.0, 2.0, 4.0])
    idx2 = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]])
    risk2 = np.array([3.0, 2.0, 5.0])

    result = aggregate_segment_risks(shape, [(idx1, risk1), (idx2, risk2)])

    assert result.n_voxels == 4
    dense_max = result.to_dense("max")
    dense_mean = result.to_dense("mean")
    dense_count = result.to_dense("count")
    assert dense_max[0, 0, 0] == pytest.approx(3.0)
    assert dense_mean[0, 0, 0] == pytest.approx(2.0)
    assert dense_count[0, 0, 0] == pytest.approx(2.0)
    assert dense_max[1, 1, 1] == pytest.approx(4.0)
    assert dense_mean[1, 1, 1] == pytest.approx(3.0)
    assert dense_count[1, 1, 1] == pytest.approx(2.0)
    assert np.isnan(dense_max[2, 0, 0])


def test_sparse_risk_map_ignores_nonfinite_risk_samples():
    idx = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2]])
    result = aggregate_segment_risks((1, 1, 3), [(idx, np.array([1.0, np.nan, np.inf]))])
    assert result.n_voxels == 1
    assert result.risk_max[0] == pytest.approx(1.0)
    assert result.n_contributors[0] == 1


def test_sparse_risk_map_empty():
    result = aggregate_segment_risks((2, 2, 2), [])
    assert result.n_voxels == 0
    assert result.to_dense("max").shape == (2, 2, 2)
    assert np.isnan(result.to_dense("max")).all()


def test_sparse_risk_map_rejects_invalid_indices_and_shapes():
    with pytest.raises(IndexError):
        aggregate_segment_risks((2, 2, 2), [(np.array([[2, 0, 0]]), np.array([1.0]))])
    with pytest.raises(ValueError):
        aggregate_segment_risks((2, 2, 2), [(np.array([[0, 0, 0]]), np.array([1.0, 2.0]))])
    with pytest.raises(ValueError):
        aggregate_segment_risks((2, 2, 2), [(np.array([[0, 0, 0]]), np.array([-1.0]))])
