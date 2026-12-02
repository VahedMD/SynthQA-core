
from types import SimpleNamespace

import numpy as np
import pytest

from synthqa_core.surrogates.siddon import SiddonGeometry
from synthqa_core.surrogates.ray_wepl import process_plan_rays


@pytest.fixture
def geometry():
    return SiddonGeometry(
        shape_zyx=(3, 3, 6),
        spacing_xyz=(1.0, 1.0, 2.0),
        origin_xyz=(0.0, 0.0, 0.0),
        direction=(
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
        ),
    )


@pytest.fixture
def plan():
    beamlets = [
        SimpleNamespace(beamlet_idx=0, energy_mev=100.0),
        SimpleNamespace(beamlet_idx=1, energy_mev=120.0),
    ]

    ray = SimpleNamespace(
        ray_idx=0,
        ray_source=(-2.0, 1.0, 2.0),
        ray_target=(8.0, 1.0, 2.0),
        beamlets=beamlets,
    )

    beam = SimpleNamespace(
        beam_idx=0,
        gantry_angle=0.0,
        rays=[ray],
    )

    return SimpleNamespace(beams=[beam])


def test_process_plan_ray(plan, geometry):
    ct = np.ones(geometry.shape_zyx)
    sct = np.full(geometry.shape_zyx, 1.1)

    results = process_plan_rays(plan, ct, sct, geometry)

    assert len(results) == 1

    result = results[0]

    assert result.beam_idx == 0
    assert result.ray_idx == 0
    assert result.n_segments == 6
    assert result.n_beamlets == 2

    assert result.ct_wepl_mm == pytest.approx(6.0)
    assert result.sct_wepl_mm == pytest.approx(6.6)
    assert result.delta_wepl_mm == pytest.approx(0.6)


def test_beamlet_association(plan, geometry):
    ct = np.ones(geometry.shape_zyx)
    sct = np.ones(geometry.shape_zyx)

    result = process_plan_rays(plan, ct, sct, geometry)[0]

    assert [b.beamlet_idx for b in result.beamlets] == [0, 1]
    assert [b.energy_mev for b in result.beamlets] == [100.0, 120.0]


def test_cumulative_results(plan, geometry):
    ct = np.ones(geometry.shape_zyx)
    sct = np.full(geometry.shape_zyx, 1.1)

    result = process_plan_rays(plan, ct, sct, geometry)[0]

    np.testing.assert_allclose(
        result.cumulative_ct_wepl_mm,
        np.arange(1, 7),
    )

    np.testing.assert_allclose(
        result.cumulative_delta_wepl_mm,
        np.arange(1, 7) * 0.1,
    )

    assert result.cumulative_delta_wepl_mm[-1] == pytest.approx(
        result.delta_wepl_mm
    )


def test_cumulative_can_be_disabled(plan, geometry):
    ct = np.ones(geometry.shape_zyx)
    sct = np.full(geometry.shape_zyx, 1.1)

    result = process_plan_rays(
        plan, ct, sct, geometry, include_cumulative=False
    )[0]

    assert result.delta_wepl_mm == pytest.approx(0.6)
    assert result.cumulative_ct_wepl_mm.size == 0
    assert result.cumulative_sct_wepl_mm.size == 0
    assert result.cumulative_delta_wepl_mm.size == 0


def test_invalid_plan_ray_energy_is_rejected(plan, geometry):
    plan.beams[0].rays[0].beamlets[0].energy_mev = -10.0

    ct = np.ones(geometry.shape_zyx)
    sct = np.ones(geometry.shape_zyx)

    with pytest.raises(ValueError):
        process_plan_rays(plan, ct, sct, geometry)


def test_mismatched_spr_shapes_are_rejected(plan, geometry):
    ct = np.ones(geometry.shape_zyx)
    sct = np.ones((3, 3, 5))

    with pytest.raises(ValueError):
        process_plan_rays(plan, ct, sct, geometry)


def test_duplicate_ray_identifier_is_rejected(plan, geometry):
    duplicate = SimpleNamespace(
        ray_idx=0,
        ray_source=(-2.0, 1.0, 2.0),
        ray_target=(8.0, 1.0, 2.0),
        beamlets=[
            SimpleNamespace(beamlet_idx=0, energy_mev=100.0)
        ],
    )

    plan.beams[0].rays.append(duplicate)

    ct = np.ones(geometry.shape_zyx)
    sct = np.ones(geometry.shape_zyx)

    with pytest.raises(ValueError, match="Duplicate ray identifier"):
        process_plan_rays(plan, ct, sct, geometry)
