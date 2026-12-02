
import numpy as np
import pytest

from synthqa_core.calibration.doserad_materials import (
    DoseRADMaterial,
    MaterialVolume,
)
from synthqa_core.calibration.spr_volume import (
    build_calculated_spr_volume,
)


WATER_COMPOSITION = {
    "H": 0.111894,
    "O": 0.888106,
}


def make_materials():
    return [
        DoseRADMaterial(
            material_id=1,
            name="WaterLike",
            hu_min=-10,
            hu_max=10,
            nominal_density_g_cm3=1.0,
            elemental_mass_fractions=WATER_COMPOSITION,
            mean_excitation_energy_eV=78.0,
            source_variable="WaterLike",
        ),
        DoseRADMaterial(
            material_id=2,
            name="DenseWaterLike",
            hu_min=11,
            hu_max=100,
            nominal_density_g_cm3=1.2,
            elemental_mass_fractions=WATER_COMPOSITION,
            mean_excitation_energy_eV=78.0,
            source_variable="DenseWaterLike",
        ),
    ]


def make_volume():
    return MaterialVolume(
        material_ids=np.array(
            [[[1, 1, 2], [2, 2, 1]]],
            dtype=np.uint16,
        ),
        density_g_cm3=np.array(
            [[[1.0, 1.0, 1.2], [1.2, 1.2, 1.0]]],
            dtype=np.float32,
        ),
        metadata={"unassigned_voxel_count": 0},
    )


def test_build_calculated_spr_volume():
    result = build_calculated_spr_volume(
        make_volume(),
        make_materials(),
    )

    assert result.array.shape == (1, 2, 3)
    assert result.array.dtype == np.float32
    assert np.all(np.isfinite(result.array))
    assert np.all(result.array > 0)

    # Same composition and I-value as water, at water density.
    assert result.array[0, 0, 0] == pytest.approx(1.0, rel=1e-6)
    assert result.array[0, 1, 2] == pytest.approx(1.0, rel=1e-6)

    # At 1.2 g/cm3, the linear stopping power is 1.2 times
    # the stopping power of the same composition at 1.0 g/cm3.
    assert result.array[0, 0, 2] == pytest.approx(1.2, rel=1e-6)

    assert result.metadata["reference_energy_mev"] == 150.0
    assert result.metadata["n_unique_material_density_pairs"] == 2
    assert result.metadata["calculation_status"] == (
        "uncalibrated_physics_baseline"
    )


def test_build_calculated_spr_volume_rejects_missing_material():
    volume = MaterialVolume(
        material_ids=np.array([[[3]]], dtype=np.uint16),
        density_g_cm3=np.array([[[1.0]]], dtype=np.float32),
        metadata={"unassigned_voxel_count": 0},
    )

    with pytest.raises(ValueError, match="Missing material definitions"):
        build_calculated_spr_volume(volume, make_materials())


def test_build_calculated_spr_volume_rejects_unassigned_voxels():
    volume = MaterialVolume(
        material_ids=np.array([[[1]]], dtype=np.uint16),
        density_g_cm3=np.array([[[1.0]]], dtype=np.float32),
        metadata={"unassigned_voxel_count": 1},
    )

    with pytest.raises(ValueError, match="unassigned"):
        build_calculated_spr_volume(volume, make_materials())


def test_build_calculated_spr_volume_rejects_duplicate_material_ids():
    materials = make_materials()
    materials.append(
        DoseRADMaterial(
            material_id=1,
            name="Duplicate",
            hu_min=0,
            hu_max=0,
            nominal_density_g_cm3=1.0,
            elemental_mass_fractions=WATER_COMPOSITION,
            mean_excitation_energy_eV=78.0,
            source_variable="Duplicate",
        )
    )

    with pytest.raises(ValueError, match="Duplicate material"):
        build_calculated_spr_volume(make_volume(), materials)


def test_build_calculated_spr_volume_rejects_invalid_density():
    volume = MaterialVolume(
        material_ids=np.array([[[1]]], dtype=np.uint16),
        density_g_cm3=np.array([[[0.0]]], dtype=np.float32),
        metadata={"unassigned_voxel_count": 0},
    )

    with pytest.raises(ValueError, match="non-positive"):
        build_calculated_spr_volume(volume, make_materials())


def test_build_calculated_spr_volume_rejects_non_3d_input():
    volume = MaterialVolume(
        material_ids=np.array([[1]], dtype=np.uint16),
        density_g_cm3=np.array([[1.0]], dtype=np.float32),
        metadata={"unassigned_voxel_count": 0},
    )

    with pytest.raises(ValueError, match="3D"):
        build_calculated_spr_volume(volume, make_materials())


def test_build_calculated_spr_volume_records_energy():
    result = build_calculated_spr_volume(
        make_volume(),
        make_materials(),
        kinetic_energy_mev=100.0,
    )

    assert result.metadata["reference_energy_mev"] == 100.0



def test_build_calculated_spr_volume_passes_density_effect_corrections():
    result = build_calculated_spr_volume(
        make_volume(),
        make_materials(),
        density_effect_correction=0.05,
        water_density_effect_correction=0.02,
    )

    assert np.all(np.isfinite(result.array))
    assert np.all(result.array > 0.0)
    assert result.metadata["density_effect_correction"] == pytest.approx(0.05)
    assert result.metadata["water_density_effect_correction"] == pytest.approx(0.02)
