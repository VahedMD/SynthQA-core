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


def test_spr_validity_boundaries():
    from synthqa_core.risk.validity import classify_spr_validity
    assert classify_spr_validity(0.4999) == "low_spr_outside_validity"
    assert classify_spr_validity(0.5) == "intermediate"
    assert classify_spr_validity(0.9) == "intermediate"
    assert classify_spr_validity(0.9001) == "soft_tissue"
    assert classify_spr_validity(1.0999) == "soft_tissue"
    assert classify_spr_validity(1.1) == "bone"
    assert classify_spr_validity(float("nan")) == "unclassifiable"
    assert classify_spr_validity(None) == "unclassifiable"


def test_spr_at_depth_interpolates_and_handles_missing():
    from synthqa_core.risk.validity import spr_at_depth
    path = np.array([0.0, 1.0, 2.0])
    spr = np.array([0.4, 0.8, 1.2])
    assert spr_at_depth(path, spr, 0.5) == pytest.approx(0.6)
    assert np.isnan(spr_at_depth(path, None, 0.5))
    assert np.isnan(spr_at_depth(path, spr, 3.0))
    assert np.isnan(spr_at_depth(path, np.array([0.4, np.nan, 1.2]), 1.0))


def test_first_order_validity_qualification_retains_only_spr_ge_half():
    from synthqa_core.risk.validity import validity_qualified_first_order_mm
    assert validity_qualified_first_order_mm(-10.0, 0.5) == -10.0
    assert validity_qualified_first_order_mm(-10.0, 0.499) != -10.0
    assert np.isnan(validity_qualified_first_order_mm(-10.0, 0.499))
    assert np.isnan(validity_qualified_first_order_mm(float("nan"), 1.0))
