
import json

import numpy as np
import pytest

from synthqa_core.calibration.doserad_materials import MaterialVolume
from synthqa_core.calibration.spr import (
    SPRReference,
    SPRReferenceEntry,
    build_spr_volume,
    load_spr_reference,
)


def make_reference():
    water_dedx = 4.5

    return SPRReference(
        schema_version=1,
        reference_energy_mev=150.0,
        reference_particle="proton",
        reference_material="G4_WATER",
        water_dedx_mev_per_mm=water_dedx,
        geant4_version="11.0.3",
        physics_configuration="QGSP_BIC_EMV",
        entries=(
            SPRReferenceEntry(
                material_id=1,
                material_name="MaterialA",
                density_g_cm3=1.0,
                dedx_mev_per_mm=4.5,
                spr=1.0,
            ),
            SPRReferenceEntry(
                material_id=2,
                material_name="MaterialB",
                density_g_cm3=1.2,
                dedx_mev_per_mm=5.4,
                spr=1.2,
            ),
        ),
    )


def make_material_volume():
    return MaterialVolume(
        material_ids=np.array(
            [[[1, 1], [2, 2]]],
            dtype=np.uint16,
        ),
        density_g_cm3=np.array(
            [[[1.0, 1.0], [1.2, 1.2]]],
            dtype=np.float32,
        ),
        metadata={
            "unassigned_voxel_count": 0,
        },
    )


def test_build_spr_volume():
    material_volume = make_material_volume()
    reference = make_reference()

    result = build_spr_volume(material_volume, reference)

    expected = np.array(
        [[[1.0, 1.0], [1.2, 1.2]]],
        dtype=np.float32,
    )

    np.testing.assert_allclose(result.array, expected)
    assert result.array.dtype == np.float32
    assert result.metadata["reference_energy_mev"] == 150.0
    assert result.metadata["n_unique_material_density_pairs"] == 2


def test_build_spr_volume_rejects_missing_combination():
    material_volume = make_material_volume()
    reference = make_reference()

    material_volume = MaterialVolume(
        material_ids=np.array([[[1, 3]]], dtype=np.uint16),
        density_g_cm3=np.array([[[1.0, 1.0]]], dtype=np.float32),
        metadata={"unassigned_voxel_count": 0},
    )

    with pytest.raises(ValueError, match="Missing"):
        build_spr_volume(material_volume, reference)


def test_build_spr_volume_rejects_unassigned_voxels():
    material_volume = MaterialVolume(
        material_ids=np.array([[[1]]], dtype=np.uint16),
        density_g_cm3=np.array([[[1.0]]], dtype=np.float32),
        metadata={"unassigned_voxel_count": 1},
    )

    with pytest.raises(ValueError, match="unassigned"):
        build_spr_volume(material_volume, make_reference())


def test_build_spr_volume_rejects_invalid_density():
    material_volume = MaterialVolume(
        material_ids=np.array([[[1]]], dtype=np.uint16),
        density_g_cm3=np.array([[[0.0]]], dtype=np.float32),
        metadata={"unassigned_voxel_count": 0},
    )

    with pytest.raises(ValueError, match="non-positive"):
        build_spr_volume(material_volume, make_reference())


def test_build_spr_volume_rejects_ambiguous_lookup():
    reference = SPRReference(
        schema_version=1,
        reference_energy_mev=150.0,
        reference_particle="proton",
        reference_material="G4_WATER",
        water_dedx_mev_per_mm=4.5,
        geant4_version="11.0.3",
        physics_configuration="QGSP_BIC_EMV",
        entries=(
            SPRReferenceEntry(1, "MaterialA", 1.0, 4.5, 1.0),
            SPRReferenceEntry(1, "MaterialA", 1.0000005, 4.6, 4.6 / 4.5),
        ),
    )

    with pytest.raises(ValueError, match="Ambiguous"):
        build_spr_volume(
            make_material_volume(),
            reference,
            density_tolerance_g_cm3=1e-6,
        )


def test_load_spr_reference(tmp_path):
    data = {
        "schema_version": 1,
        "reference_energy_mev": 150.0,
        "reference_particle": "proton",
        "reference_material": "G4_WATER",
        "water_dedx_mev_per_mm": 4.5,
        "geant4_version": "11.0.3",
        "physics_configuration": "QGSP_BIC_EMV",
        "entries": [
            {
                "material_id": 1,
                "material_name": "MaterialA",
                "density_g_cm3": 1.0,
                "dedx_mev_per_mm": 4.5,
                "spr": 1.0,
            }
        ],
    }

    path = tmp_path / "spr_reference.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    reference = load_spr_reference(path)

    assert reference.reference_energy_mev == 150.0
    assert reference.water_dedx_mev_per_mm == 4.5
    assert len(reference.entries) == 1


def test_load_spr_reference_rejects_wrong_energy(tmp_path):
    data = {
        "schema_version": 1,
        "reference_energy_mev": 100.0,
        "reference_particle": "proton",
        "reference_material": "G4_WATER",
        "water_dedx_mev_per_mm": 4.5,
        "geant4_version": "11.0.3",
        "physics_configuration": "QGSP_BIC_EMV",
        "entries": [
            {
                "material_id": 1,
                "material_name": "MaterialA",
                "density_g_cm3": 1.0,
                "dedx_mev_per_mm": 4.5,
                "spr": 1.0,
            }
        ],
    }

    path = tmp_path / "wrong_energy.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="expected 150"):
        load_spr_reference(path)


def test_load_spr_reference_rejects_inconsistent_spr(tmp_path):
    data = {
        "schema_version": 1,
        "reference_energy_mev": 150.0,
        "reference_particle": "proton",
        "reference_material": "G4_WATER",
        "water_dedx_mev_per_mm": 4.5,
        "geant4_version": "11.0.3",
        "physics_configuration": "QGSP_BIC_EMV",
        "entries": [
            {
                "material_id": 1,
                "material_name": "MaterialA",
                "density_g_cm3": 1.0,
                "dedx_mev_per_mm": 5.0,
                "spr": 1.0,
            }
        ],
    }

    path = tmp_path / "inconsistent_spr.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="Inconsistent SPR"):
        load_spr_reference(path)
