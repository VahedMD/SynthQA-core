"""Tests for first-order and finite-mapping estimators."""
import numpy as np
from synthqa_core.risk.estimators import compute_estimators
from synthqa_core.risk.wepl_dose_gradient import RiskProfile


def _profile(delta_const: float = 1.0) -> RiskProfile:
    path = np.linspace(0, 20, 21)
    dose = np.array([0.1, 0.3, 0.6, 0.9, 1.0, 0.95, 0.7, 0.4, 0.15, 0.05,
                     0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # Pad to 21
    dose = np.interp(path, np.linspace(0, 20, len(dose)), dose)
    delta = np.full_like(path, delta_const)
    return RiskProfile(
        beam_idx=0, ray_idx=0, beamlet_idx=0, energy_mev=100.0,
        path_mm=path, cumulative_delta_wepl_mm=delta,
        dose=dose, dose_gradient=np.zeros_like(path), risk=np.zeros_like(path),
    )


def test_first_order_sign():
    est = compute_estimators(_profile(1.0), spr_ref=np.ones(21))
    # Positive ΔWEPL → negative (proximal) first-order shift.
    assert est.first_order_mm < 0
    assert np.isfinite(est.finite_map_mm)


def test_zero_delta_gives_zero():
    est = compute_estimators(_profile(0.0), spr_ref=np.ones(21))
    assert abs(est.first_order_mm) < 1e-9
    assert abs(est.finite_map_mm) < 1e-6


def test_missing_spr_does_not_fall_back_to_one():
    est = compute_estimators(_profile(1.0), spr_ref=None)
    assert np.isnan(est.first_order_mm)
    assert est.spr_validity_regime == "unclassifiable"
    assert est.low_spr_path_flag is None


def test_spr_validity_boundaries_and_path_diagnostic():
    from synthqa_core.risk.validity import classify_spr_validity, low_spr_path_flag
    assert classify_spr_validity(0.4999) == "low_spr_outside_validity"
    assert classify_spr_validity(0.5) == "intermediate"
    assert classify_spr_validity(0.9) == "intermediate"
    assert classify_spr_validity(0.9001) == "soft_tissue"
    assert classify_spr_validity(1.0999) == "soft_tissue"
    assert classify_spr_validity(1.1) == "bone"
    assert classify_spr_validity(float("nan")) == "unclassifiable"
    assert low_spr_path_flag(np.array([1.0, 0.4, 1.0])) is True
    assert low_spr_path_flag(np.array([1.0, 0.6, 1.0])) is False
