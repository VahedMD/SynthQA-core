from types import SimpleNamespace

import numpy as np
import pytest

from synthqa_core.calibration.doserad_materials import DoseRADMaterial, build_material_volume
from synthqa_core.calibration.spr_volume import build_calculated_spr_volume
from synthqa_core.surrogates.ray_spr import (
    SPRCache,
    _material_lookup,
    calculate_ray_spr,
    calculate_spr_from_ray_samples,
    prepare_ray_material_samples,
)
from synthqa_core.surrogates.ray_wepl_on_demand import process_plan_rays_on_demand
from synthqa_core.surrogates.siddon import SiddonGeometry, siddon_traverse


WATER = {"H": 0.111894, "O": 0.888106}


@pytest.fixture
def materials():
    return [
        DoseRADMaterial(1, "Ordinary", -1024, 1600, 1.0, WATER, 78.0, "Ordinary"),
        DoseRADMaterial(2, "HU1600to1620", 1600, 1620, 1.5, WATER, 78.0, "Bone"),
        DoseRADMaterial(3, "HU4000to4000", 4000, 4000, 3.7, WATER, 78.0, "Reference"),
    ]


@pytest.fixture
def geometry():
    return SiddonGeometry(
        shape_zyx=(2, 2, 6),
        spacing_xyz=(1.0, 1.0, 2.0),
        origin_xyz=(0.0, 0.0, 0.0),
        direction=(1, 0, 0, 0, 1, 0, 0, 0, 1),
    )


def test_ray_spr_matches_full_volume_reference(materials, geometry):
    hu = np.zeros(geometry.shape_zyx, dtype=np.float32)
    hu[0, 0, 2:4] = 500
    segments = siddon_traverse((-2, 0, 0), (8, 0, 0), geometry)

    ray = calculate_ray_spr(hu, segments, materials, 100.0)
    full_material = build_material_volume(hu, materials)
    full_spr = build_calculated_spr_volume(
        full_material, materials, kinetic_energy_mev=100.0
    )

    expected_ids = full_material.material_ids[
        segments.indices_zyx[:, 0],
        segments.indices_zyx[:, 1],
        segments.indices_zyx[:, 2],
    ]
    expected_density = full_material.density_g_cm3[
        segments.indices_zyx[:, 0],
        segments.indices_zyx[:, 1],
        segments.indices_zyx[:, 2],
    ]
    expected_spr = full_spr.array[
        segments.indices_zyx[:, 0],
        segments.indices_zyx[:, 1],
        segments.indices_zyx[:, 2],
    ]
    np.testing.assert_array_equal(ray.material_ids, expected_ids)
    np.testing.assert_allclose(ray.density_g_cm3, expected_density, rtol=0, atol=1e-7)
    np.testing.assert_allclose(ray.spr, expected_spr, rtol=1e-7, atol=1e-7)


def test_cache_reuses_material_density_energy(materials):
    cache = SPRCache()
    first = cache.get(materials[0], 1.0005, 100.0)
    second = cache.get(materials[0], 1.0005, 100.0)
    assert first == second
    assert cache.stats.hits == 1
    assert cache.stats.misses == 1
    assert cache.stats.entries == 1


def test_on_demand_plan_ct_self_comparison_is_zero(materials, geometry):
    beamlets = [
        SimpleNamespace(beamlet_idx=0, energy_mev=100.0),
        SimpleNamespace(beamlet_idx=1, energy_mev=120.0),
    ]
    ray = SimpleNamespace(
        ray_idx=0,
        ray_source=(-2.0, 0.0, 0.0),
        ray_target=(8.0, 0.0, 0.0),
        beamlets=beamlets,
    )
    plan = SimpleNamespace(
        beams=[SimpleNamespace(beam_idx=0, gantry_angle=0.0, rays=[ray])]
    )
    hu = np.zeros(geometry.shape_zyx, dtype=np.float32)
    cache = SPRCache()
    results = process_plan_rays_on_demand(
        plan, hu, hu.copy(), geometry, materials, cache=cache
    )
    assert len(results) == 2
    for result in results:
        assert result.delta_wepl_mm == pytest.approx(0.0, abs=1e-12)
        assert result.ct_wepl_mm == pytest.approx(result.sct_wepl_mm)
        assert result.cumulative_delta_wepl_mm[-1] == pytest.approx(0.0, abs=1e-12)
    assert cache.stats.hits > 0


def test_on_demand_plan_processes_only_requested_beamlets(materials, geometry):
    beamlets = [
        SimpleNamespace(beamlet_idx=0, energy_mev=100.0),
        SimpleNamespace(beamlet_idx=1, energy_mev=120.0),
    ]
    ray = SimpleNamespace(
        ray_idx=0,
        ray_source=(-2.0, 0.0, 0.0),
        ray_target=(8.0, 0.0, 0.0),
        beamlets=beamlets,
    )
    plan = SimpleNamespace(
        beams=[SimpleNamespace(beam_idx=0, gantry_angle=0.0, rays=[ray])]
    )
    hu = np.zeros(geometry.shape_zyx, dtype=np.float32)
    results = process_plan_rays_on_demand(
        plan, hu, hu.copy(), geometry, materials,
        beamlet_keys={(0, 0, 1)},
    )
    assert len(results) == 1
    assert (results[0].beam_idx, results[0].ray_idx, results[0].beamlet_idx) == (0, 0, 1)


def test_on_demand_plan_rejects_missing_requested_beamlet(materials, geometry):
    beamlets = [SimpleNamespace(beamlet_idx=0, energy_mev=100.0)]
    ray = SimpleNamespace(
        ray_idx=0,
        ray_source=(-2.0, 0.0, 0.0),
        ray_target=(8.0, 0.0, 0.0),
        beamlets=beamlets,
    )
    plan = SimpleNamespace(
        beams=[SimpleNamespace(beam_idx=0, gantry_angle=0.0, rays=[ray])]
    )
    hu = np.zeros(geometry.shape_zyx, dtype=np.float32)
    with pytest.raises(ValueError, match="absent from the plan"):
        process_plan_rays_on_demand(
            plan, hu, hu.copy(), geometry, materials,
            beamlet_keys={(0, 0, 1)},
        )


def test_compact_mode_omits_optional_arrays(materials, geometry):
    beamlets = [
        SimpleNamespace(beamlet_idx=0, energy_mev=100.0),
        SimpleNamespace(beamlet_idx=1, energy_mev=120.0),
    ]
    ray = SimpleNamespace(
        ray_idx=0,
        ray_source=(-2.0, 0.0, 0.0),
        ray_target=(8.0, 0.0, 0.0),
        beamlets=beamlets,
    )
    plan = SimpleNamespace(
        beams=[SimpleNamespace(beam_idx=0, gantry_angle=0.0, rays=[ray])]
    )
    hu = np.zeros(geometry.shape_zyx, dtype=np.float32)
    results = process_plan_rays_on_demand(
        plan,
        hu,
        hu.copy(),
        geometry,
        materials,
        include_cumulative=False,
        include_spr_samples=False,
    )
    assert len(results) == 2
    for result in results:
        assert result.delta_wepl_mm == pytest.approx(0.0, abs=1e-12)
        assert result.ct_wepl_mm > 0.0
        assert result.cumulative_ct_wepl_mm.size == 0
        assert result.cumulative_sct_wepl_mm.size == 0
        assert result.cumulative_delta_wepl_mm.size == 0
        assert result.ct_spr.size == 0
        assert result.sct_spr.size == 0


def test_material_lookup_reuse_matches_default(materials, geometry):
    hu = np.zeros(geometry.shape_zyx, dtype=np.float32)
    hu[0, 0, 2:4] = 500
    segments = siddon_traverse((-2, 0, 0), (8, 0, 0), geometry)
    samples = prepare_ray_material_samples(hu, segments, materials)
    lookup = _material_lookup(materials)
    a = calculate_spr_from_ray_samples(samples, materials, 100.0)
    b = calculate_spr_from_ray_samples(
        samples, materials, 100.0, material_lookup=lookup
    )
    np.testing.assert_allclose(a.spr, b.spr, rtol=0, atol=0)


def test_ray_spr_empty_segments_returns_empty(materials, geometry):
    from synthqa_core.surrogates.siddon import SiddonSegments

    empty = SiddonSegments(
        np.empty((0, 3), dtype=np.int64),
        np.empty(0, dtype=np.float64),
        0.0,
        0.0,
    )
    result = calculate_ray_spr(
        np.zeros(geometry.shape_zyx), empty, materials, 100.0
    )
    assert result.n_segments == 0
    assert result.spr.size == 0


def test_ray_spr_rejects_out_of_range_hu(materials, geometry):
    hu = np.zeros(geometry.shape_zyx)
    hu[0, 0, 0] = 5000
    segments = siddon_traverse((-2, 0, 0), (8, 0, 0), geometry)
    with pytest.raises(ValueError, match="calibration range"):
        calculate_ray_spr(hu, segments, materials, 100.0)


def test_cache_keeps_adjacent_density_bins_distinct(materials):
    cache = SPRCache()
    a = cache.get(materials[0], 1.0005, 100.0)
    b = cache.get(materials[0], 1.0015, 100.0)
    assert a != pytest.approx(b)
    assert cache.stats.misses == 2
    assert cache.stats.entries == 2
