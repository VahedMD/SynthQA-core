import numpy as np
import pytest

from synthqa_core.risk.validity import modified_voxel_intersection_to_depth


def test_modified_voxel_intersection_before_depth():
    indices = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 2]])
    lengths = np.array([1.0, 2.0, 1.0])
    mask = np.zeros((1, 1, 3), dtype=bool)
    mask[0, 0, 1] = True
    hit, count = modified_voxel_intersection_to_depth(indices, lengths, mask, 1.5)
    assert hit is True and count == 1


def test_modified_voxel_at_exact_depth_is_excluded():
    indices = np.array([[0, 0, 0], [0, 0, 1]])
    lengths = np.array([1.0, 2.0])
    mask = np.zeros((1, 1, 2), dtype=bool)
    mask[0, 0, 1] = True
    hit, count = modified_voxel_intersection_to_depth(indices, lengths, mask, 1.0)
    assert hit is False and count == 0


def test_unavailable_depth_is_unclassifiable():
    hit, count = modified_voxel_intersection_to_depth(
        np.array([[0, 0, 0]]), np.array([1.0]), np.zeros((1, 1, 1), bool), np.nan
    )
    assert hit is None and count == 0
