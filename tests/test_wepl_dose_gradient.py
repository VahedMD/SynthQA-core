"""Tests for the WEPL–dose-gradient risk localization metric."""
from __future__ import annotations

import numpy as np
import pytest

from synthqa_core.risk.wepl_dose_gradient import (
    along_ray_gradient,
    compute_risk_profile,
    sample_volume_at_points,
)
from synthqa_core.surrogates.ray_wepl_on_demand import OnDemandRayWEPLResult
from synthqa_core.surrogates.siddon import SiddonGeometry, SiddonSegments


def _geom(shape=(8, 8, 8), spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0)):
    return SiddonGeometry(
        shape_zyx=shape,
        spacing_xyz=spacing,
        origin_xyz=origin,
        direction=(1, 0, 0, 0, 1, 0, 0, 0, 1),
    )


def _make_result(
    lengths,
    cum_delta,
    source=(0.0, 4.0, 4.0),
    target=(8.0, 4.0, 4.0),
    t_enter=0.0,
    t_exit=1.0,
):
    n = len(lengths)
    indices = np.zeros((n, 3), dtype=np.int64)
    segments = SiddonSegments(
        indices_zyx=indices,
        lengths_mm=np.asarray(lengths, dtype=np.float64),
        t_enter=t_enter,
        t_exit=t_exit,
    )
    return OnDemandRayWEPLResult(
        beam_idx=0,
        gantry_angle=0.0,
        ray_idx=0,
        beamlet_idx=0,
        energy_mev=100.0,
        source_xyz_mm=source,
        target_xyz_mm=target,
        segments=segments,
        ct_wepl_mm=0.0,
        sct_wepl_mm=0.0,
        delta_wepl_mm=0.0,
        cumulative_ct_wepl_mm=np.zeros(n),
        cumulative_sct_wepl_mm=np.zeros(n),
        cumulative_delta_wepl_mm=np.asarray(cum_delta, dtype=np.float64),
        ct_spr=np.ones(n),
        sct_spr=np.ones(n),
    )


def test_along_ray_gradient_constant_is_zero():
    v = np.ones(5)
    L = np.ones(5)
    g = along_ray_gradient(v, L)
    np.testing.assert_allclose(g, 0.0, atol=1e-12)


def test_along_ray_gradient_linear():
    # Dose increases by 2 per mm. Segment length 1 mm → gradient ≈ 2.
    L = np.ones(5)
    mid = np.cumsum(L) - 0.5 * L
    v = 2.0 * mid
    g = along_ray_gradient(v, L)
    # Interior should be exact; ends are one-sided but still exact for linear.
    np.testing.assert_allclose(g, 2.0, atol=1e-12)


def test_sample_volume_at_points_identity():
    geom = _geom()
    vol = np.arange(8 * 8 * 8, dtype=np.float64).reshape(8, 8, 8)
    # Sample at voxel center (1, 2, 3) in XYZ → index (1, 2, 3) XYZ → ZYX [3, 2, 1]
    pts = np.array([[1.0, 2.0, 3.0]])
    sampled = sample_volume_at_points(vol, geom, pts)
    expected = vol[3, 2, 1]
    assert sampled[0] == pytest.approx(expected)


def test_risk_zero_when_delta_wepl_zero():
    geom = _geom()
    # Linear dose ramp along x.
    x = np.arange(8, dtype=np.float64)
    vol = np.broadcast_to(x, (8, 8, 8)).copy()
    lengths = np.ones(6)
    cum_delta = np.zeros(6)
    result = _make_result(lengths, cum_delta, source=(0.5, 4.0, 4.0), target=(6.5, 4.0, 4.0))
    profile = compute_risk_profile(result, vol, geom)
    assert profile.n_samples == 6
    np.testing.assert_allclose(profile.risk, 0.0, atol=1e-12)


def test_risk_nonzero_when_delta_and_gradient_present():
    geom = _geom()
    x = np.arange(8, dtype=np.float64)
    vol = np.broadcast_to(x, (8, 8, 8)).copy()
    lengths = np.ones(6)
    cum_delta = np.full(6, 2.0)  # constant 2 mm ΔWEPL
    result = _make_result(lengths, cum_delta, source=(0.5, 4.0, 4.0), target=(6.5, 4.0, 4.0))
    profile = compute_risk_profile(result, vol, geom)
    # Gradient of a unit ramp sampled at 1 mm spacing is ~1.
    # Risk = |2| * |grad| should be positive.
    assert np.all(profile.risk > 0)
    assert profile.max_risk > 0


def test_risk_requires_cumulative():
    geom = _geom()
    vol = np.zeros((8, 8, 8))
    lengths = np.ones(3)
    result = _make_result(lengths, np.ones(3))
    # Manually clear cumulative to simulate include_cumulative=False.
    result = OnDemandRayWEPLResult(
        **{**result.__dict__, "cumulative_delta_wepl_mm": np.empty(0)}
    )
    with pytest.raises(ValueError, match="cumulative"):
        compute_risk_profile(result, vol, geom)


def test_extract_r80_linear_falloff():
    from synthqa_core.risk.wepl_dose_gradient import extract_r80
    path = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    dose = np.array([0.0, 1.0, 0.9, 0.5, 0.0])  # peak at index 1
    r80 = extract_r80(path, dose)
    # 80% of peak (1.0) is 0.8; falls between index 2 (0.9) and 3 (0.5).
    # frac = (0.8 - 0.9) / (0.5 - 0.9) = 0.25
    assert r80 == pytest.approx(2.0 + 0.25)


def test_classify_risk_tier_thresholds():
    from synthqa_core.risk.wepl_dose_gradient import classify_risk_tier
    assert classify_risk_tier(0.5, 1.0, 1.0) == 0
    assert classify_risk_tier(2.0, 0.05, 1.0) == 0          # gradient too small
    assert classify_risk_tier(2.0, 0.2, 1.0) == 1
    assert classify_risk_tier(4.0, 0.2, 1.0) == 2


def test_reconstruct_perturbed_dose_proximal_shift():
    from synthqa_core.risk.wepl_dose_gradient import reconstruct_perturbed_dose
    path = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    dose = np.array([0.0, 0.5, 1.0, 0.5, 0.0])
    # Positive ΔWEPL of 1 mm everywhere → query at z+1 → proximal shift.
    delta = np.ones(5)
    recon = reconstruct_perturbed_dose(path, dose, delta)
    # At z=0, query z=1 → dose 0.5; at z=1, query z=2 → dose 1.0, etc.
    np.testing.assert_allclose(recon[:4], [0.5, 1.0, 0.5, 0.0], atol=1e-12)
    assert np.isnan(recon[4])  # query at 5 is outside


def test_actual_range_shift_sign():
    from synthqa_core.risk.wepl_dose_gradient import (
        RiskProfile, actual_range_shift_mm, predicted_range_shift_mm,
    )
    # Simple profile with a clear peak and fall-off.
    path = np.linspace(0, 10, 11)
    dose = np.array([0, 0.2, 0.5, 0.8, 1.0, 0.9, 0.6, 0.3, 0.1, 0.0, 0.0])
    # Constant +1 mm ΔWEPL → proximal shift of the reconstructed profile.
    delta = np.ones_like(path)
    profile = RiskProfile(
        beam_idx=0, ray_idx=0, beamlet_idx=0, energy_mev=100.0,
        path_mm=path,
        cumulative_delta_wepl_mm=delta,
        dose=dose,
        dose_gradient=np.zeros_like(path),
        risk=np.zeros_like(path),
    )
    dr_act = actual_range_shift_mm(profile)
    spr = np.ones_like(path)
    dr_pred = predicted_range_shift_mm(profile, spr_ref=spr)
    # Both should be negative (proximal) for positive ΔWEPL.
    assert dr_act < 0
    assert dr_pred < 0


def test_predicted_range_shift_spr_denominator():
    """SPR denominator is applied: ΔR = -ΔWEPL / SPR."""
    from synthqa_core.risk.wepl_dose_gradient import RiskProfile, predicted_range_shift_mm
    path = np.linspace(0, 20, 21)
    # Dose profile with R80 around 5 mm.
    dose = np.array([0.1, 0.4, 0.7, 0.95, 1.0, 0.85, 0.5, 0.2, 0.05] + [0.0] * 12)
    dose = np.interp(path, np.linspace(0, 20, len(dose)), dose)
    delta = np.full_like(path, 2.0)  # +2.0 mm
    profile = RiskProfile(
        beam_idx=0, ray_idx=0, beamlet_idx=0, energy_mev=100.0,
        path_mm=path, cumulative_delta_wepl_mm=delta,
        dose=dose, dose_gradient=np.zeros_like(path), risk=np.zeros_like(path),
    )
    spr = np.full_like(path, 1.25)
    result = predicted_range_shift_mm(profile, spr_ref=spr)
    assert np.isclose(result, -2.0 / 1.25, atol=1e-6)

    # Different SPR must change the result.
    spr2 = np.full_like(path, 1.5)
    result2 = predicted_range_shift_mm(profile, spr_ref=spr2)
    assert np.isclose(result2, -2.0 / 1.5, atol=1e-6)
    assert not np.isclose(result, result2)


def test_predicted_range_shift_unavailable_spr():
    """Unavailable SPR yields NaN, never a fallback to -ΔWEPL."""
    from synthqa_core.risk.wepl_dose_gradient import RiskProfile, predicted_range_shift_mm
    path = np.linspace(0, 10, 11)
    dose = np.array([0, 0.2, 0.5, 0.8, 1.0, 0.9, 0.6, 0.3, 0.1, 0.0, 0.0])
    delta = np.full_like(path, 2.0)
    profile = RiskProfile(
        beam_idx=0, ray_idx=0, beamlet_idx=0, energy_mev=100.0,
        path_mm=path, cumulative_delta_wepl_mm=delta,
        dose=dose, dose_gradient=np.zeros_like(path), risk=np.zeros_like(path),
    )
    # None
    assert np.isnan(predicted_range_shift_mm(profile, spr_ref=None))
    # NaN SPR
    spr_nan = np.full_like(path, np.nan)
    assert np.isnan(predicted_range_shift_mm(profile, spr_ref=spr_nan))
    # Zero SPR
    spr_zero = np.zeros_like(path)
    assert np.isnan(predicted_range_shift_mm(profile, spr_ref=spr_zero))
    # Negative SPR
    spr_neg = np.full_like(path, -1.0)
    assert np.isnan(predicted_range_shift_mm(profile, spr_ref=spr_neg))
    # Confirm it is not falling back to -delta (= -2.0)
    for spr in (None, spr_nan, spr_zero, spr_neg):
        val = predicted_range_shift_mm(profile, spr_ref=spr)
        assert np.isnan(val) or not np.isclose(val, -2.0)


def test_predicted_range_shift_unavailable_r80():
    """No valid R80 → no first-order estimate."""
    from synthqa_core.risk.wepl_dose_gradient import RiskProfile, predicted_range_shift_mm
    path = np.linspace(0, 10, 11)
    # Dose never reaches 80% of max in a way that R80 can be extracted,
    # or simply flat/zero so extract_r80 returns nan.
    dose = np.zeros_like(path)
    delta = np.ones_like(path)
    spr = np.ones_like(path)
    profile = RiskProfile(
        beam_idx=0, ray_idx=0, beamlet_idx=0, energy_mev=100.0,
        path_mm=path, cumulative_delta_wepl_mm=delta,
        dose=dose, dose_gradient=np.zeros_like(path), risk=np.zeros_like(path),
    )
    assert np.isnan(predicted_range_shift_mm(profile, spr_ref=spr))


def test_predicted_range_shift_sign_convention():
    """Positive ΔWEPL → negative shift; negative ΔWEPL → positive shift (with positive SPR)."""
    from synthqa_core.risk.wepl_dose_gradient import RiskProfile, predicted_range_shift_mm
    path = np.linspace(0, 10, 11)
    dose = np.array([0, 0.2, 0.5, 0.8, 1.0, 0.9, 0.6, 0.3, 0.1, 0.0, 0.0])
    spr = np.full_like(path, 1.2)
    # Positive ΔWEPL
    profile_pos = RiskProfile(
        beam_idx=0, ray_idx=0, beamlet_idx=0, energy_mev=100.0,
        path_mm=path, cumulative_delta_wepl_mm=np.full_like(path, 1.5),
        dose=dose, dose_gradient=np.zeros_like(path), risk=np.zeros_like(path),
    )
    assert predicted_range_shift_mm(profile_pos, spr_ref=spr) < 0
    # Negative ΔWEPL
    profile_neg = RiskProfile(
        beam_idx=0, ray_idx=0, beamlet_idx=0, energy_mev=100.0,
        path_mm=path, cumulative_delta_wepl_mm=np.full_like(path, -1.5),
        dose=dose, dose_gradient=np.zeros_like(path), risk=np.zeros_like(path),
    )
    assert predicted_range_shift_mm(profile_neg, spr_ref=spr) > 0
