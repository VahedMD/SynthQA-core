import json

import numpy as np
import pytest

from synthqa_core.calibration.doserad_materials import (
    HIGH_HU_MAX,
    HIGH_HU_REFERENCE_NAME,
    HIGH_HU_TEMPLATE_NAME,
    HIGH_HU_THRESHOLD,
    UNASSIGNED_MATERIAL_ID,
    DoseRADMaterial,
    assign_material_ids,
    build_material_volume,
    load_doserad_materials,
    quantize_doserad_density,
)


def _material(
    material_id,
    name,
    hu_min,
    hu_max,
    *,
    density=1.0,
    fractions=None,
    i_value=75.0,
    source_variable=None,
):
    if fractions is None:
        fractions = {"H": 0.5, "O": 0.5}

    return DoseRADMaterial(
        material_id=material_id,
        name=name,
        hu_min=float(hu_min),
        hu_max=float(hu_max),
        nominal_density_g_cm3=float(density),
        elemental_mass_fractions=dict(fractions),
        mean_excitation_energy_eV=float(i_value),
        source_variable=source_variable or name,
    )


@pytest.fixture
def materials():
    """Minimal contiguous material table including the high-HU pair."""

    cortical_fractions = {
        "H": 0.02704,
        "C": 0.12078,
        "N": 0.04395,
        "O": 0.44402,
        "Na": 0.00105,
        "Mg": 0.00218,
        "P": 0.11234,
        "S": 0.00314,
        "Ca": 0.24550,
    }

    return [
        _material(0, "MaterialA", -1024, 0, density=0.5),
        _material(1, "MaterialB", 0, 1000, density=1.0),
        _material(
            84,
            HIGH_HU_TEMPLATE_NAME,
            1600,
            1620,
            density=2.1,
            fractions=cortical_fractions,
            i_value=117.9222,
        ),
        _material(
            85,
            HIGH_HU_REFERENCE_NAME,
            4000,
            4000,
            density=3.708,
            fractions=cortical_fractions,
            i_value=117.9222,
        ),
    ]


def _json_material(
    material_id,
    name,
    hu_min,
    hu_max,
    fractions,
    *,
    density=1.0,
    i_value=75.0,
):
    return {
        "material_id": material_id,
        "name": name,
        "hu_min": hu_min,
        "hu_max": hu_max,
        "nominal_density_g_cm3": density,
        "declared_element_count": len(fractions),
        "elemental_mass_fractions": fractions,
        "fraction_sum": float(sum(fractions.values())),
        "mean_excitation_energy_eV": i_value,
        "source_variable": name,
    }


def test_material_assignment_and_half_open_endpoints(materials):
    hu = np.array(
        [[[-1024.0, -0.001, 0.0, 500.0, 999.999]]],
        dtype=np.float64,
    )

    ids = assign_material_ids(hu, materials)

    np.testing.assert_array_equal(
        ids,
        np.array([[[0, 0, 1, 1, 1]]], dtype=np.uint16),
    )


def test_shared_boundary_belongs_to_interval_that_starts_there():
    table = [
        _material(0, "Lower", -100, -90),
        _material(1, "Upper", -90, -80),
        _material(2, HIGH_HU_TEMPLATE_NAME, 1600, 1620),
        _material(
            3,
            HIGH_HU_REFERENCE_NAME,
            4000,
            4000,
            fractions={
                "H": 0.5,
                "O": 0.5,
            },
        ),
    ]

    hu = np.array([[[-90.0, -89.0, -91.0]]])
    ids = assign_material_ids(hu, table)

    np.testing.assert_array_equal(
        ids,
        np.array([[[1, 1, 0]]], dtype=np.uint16),
    )


def test_high_hu_values_use_cortical_bone_template(materials):
    hu = np.array(
        [[[1619.999, 1620.0, 1620.001, 2963.561, 3999.999, 4000.0]]],
        dtype=np.float64,
    )

    ids = assign_material_ids(hu, materials)

    expected = np.full(
        hu.shape,
        84,
        dtype=np.uint16,
    )
    np.testing.assert_array_equal(ids, expected)
    assert np.all(ids != 85)


def test_hu_4000_is_assigned_to_template_not_singleton_reference(materials):
    hu = np.array([[[4000.0]]])
    ids = assign_material_ids(hu, materials)

    assert int(ids[0, 0, 0]) == 84
    assert int(ids[0, 0, 0]) != 85


def test_high_hu_template_and_reference_must_match():
    cortical_fractions = {"H": 0.5, "O": 0.5}
    mismatched_fractions = {"H": 0.4, "O": 0.6}

    table = [
        _material(
            84,
            HIGH_HU_TEMPLATE_NAME,
            1600,
            1620,
            fractions=cortical_fractions,
            i_value=117.9,
        ),
        _material(
            85,
            HIGH_HU_REFERENCE_NAME,
            4000,
            4000,
            fractions=mismatched_fractions,
            i_value=117.9,
        ),
    ]

    with pytest.raises(ValueError, match="composition mismatch"):
        assign_material_ids(np.array([[[1621.0]]]), table)


def test_missing_high_hu_template_raises():
    table = [
        _material(0, "MaterialA", -1024, 0),
    ]

    with pytest.raises(ValueError, match=HIGH_HU_TEMPLATE_NAME):
        assign_material_ids(np.array([[[-100.0]]]), table)


def test_overlapping_intervals_raise(materials):
    overlapping = [
        materials[0],
        _material(
            2,
            "Overlap",
            -10,
            100,
            density=1.0,
            i_value=70.0,
        ),
        *materials[1:],
    ]

    hu = np.array([[[-5.0]]])

    with pytest.raises(ValueError, match="Overlapping material HU intervals"):
        assign_material_ids(hu, overlapping)


def test_unsupported_hu_raises(materials):
    hu = np.array([[[-1025.0]]])

    with pytest.raises(ValueError, match="no matching DoseRAD material"):
        assign_material_ids(hu, materials)


def test_incomplete_coverage_can_be_allowed(materials):
    hu = np.array([[[-1025.0, -100.0]]])

    ids = assign_material_ids(
        hu,
        materials,
        require_complete_coverage=False,
    )

    assert int(ids[0, 0, 0]) == int(UNASSIGNED_MATERIAL_ID)
    assert int(ids[0, 0, 1]) == 0


def test_nonfinite_hu_raises(materials):
    hu = np.array([[[np.nan]]])

    with pytest.raises(ValueError, match="non-finite"):
        assign_material_ids(hu, materials)


def test_duplicate_material_ids_raise(materials):
    duplicate = [
        materials[0],
        _material(
            materials[0].material_id,
            "DuplicateID",
            10,
            20,
        ),
        *materials[1:],
    ]

    with pytest.raises(ValueError, match="Duplicate material IDs"):
        assign_material_ids(np.array([[[-100.0]]]), duplicate)


def test_load_material_reference(tmp_path):
    fractions = {"H": 0.5, "O": 0.5}
    reference = {
        "materials": [
            _json_material(
                85,
                HIGH_HU_REFERENCE_NAME,
                4000,
                4000,
                fractions,
                density=3.708,
                i_value=117.9222,
            )
        ]
    }

    path = tmp_path / "materials.json"
    path.write_text(json.dumps(reference), encoding="utf-8")

    loaded = load_doserad_materials(path)

    assert len(loaded) == 1
    assert loaded[0].material_id == 85
    assert loaded[0].hu_min == 4000
    assert loaded[0].hu_max == 4000


def test_load_material_reference_rejects_fraction_sum_mismatch(tmp_path):
    reference = {
        "materials": [
            _json_material(
                0,
                "BadMaterial",
                -1024,
                0,
                {"H": 0.4, "O": 0.5},
            )
        ]
    }

    path = tmp_path / "bad_materials.json"
    path.write_text(json.dumps(reference), encoding="utf-8")

    with pytest.raises(ValueError, match="fraction sum mismatch"):
        load_doserad_materials(path)


def test_load_material_reference_rejects_duplicate_ids(tmp_path):
    fractions = {"H": 0.5, "O": 0.5}
    reference = {
        "materials": [
            _json_material(0, "A", -1024, 0, fractions),
            _json_material(0, "B", 0, 1000, fractions),
        ]
    }

    path = tmp_path / "duplicate_ids.json"
    path.write_text(json.dumps(reference), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate material IDs"):
        load_doserad_materials(path)


def test_build_material_volume(materials):
    hu = np.array(
        [[[-1000.0, 0.0, 500.0]]],
        dtype=np.float32,
    )

    result = build_material_volume(hu, materials)

    assert result.material_ids.shape == hu.shape
    assert result.density_g_cm3.shape == hu.shape
    assert result.raw_density_g_cm3 is not None
    assert result.raw_density_g_cm3.shape == hu.shape
    assert result.material_ids.dtype == np.uint16
    assert result.density_g_cm3.dtype == np.float32

    assert result.metadata["assigned_voxels"] == 3
    assert result.metadata["unassigned_voxels"] == 0
    assert result.metadata["assigned_voxel_count"] == 3
    assert result.metadata["unassigned_voxel_count"] == 0
    assert result.metadata["hu_clipping_applied"] is False
    assert (
        result.metadata["material_assignment"]["interval_convention"]
        == "left_closed_right_open"
    )


def test_build_material_volume_reports_high_hu_voxels(materials):
    hu = np.array([[[1619.0, 1620.0, 1621.0, 4000.0]]])

    result = build_material_volume(hu, materials)

    high_hu = result.metadata["high_hu_extrapolation"]
    assert high_hu["voxel_count"] == 3
    assert high_hu["material_id"] == 84
    assert high_hu["material_name"] == HIGH_HU_TEMPLATE_NAME


def test_build_material_volume_incomplete_coverage_metadata(materials):
    # HU=1500 is within the calibrated density range but intentionally
    # falls in a gap in this minimal material table (1000 to 1600).
    # This tests incomplete material coverage without asking the density
    # calibration to extrapolate beyond its supported HU range.
    hu = np.array([[[1500.0, -100.0]]])

    result = build_material_volume(
        hu,
        materials,
        require_complete_coverage=False,
    )

    assert result.metadata["assigned_voxels"] == 1
    assert result.metadata["unassigned_voxels"] == 1
    assert int(result.material_ids[0, 0, 0]) == int(UNASSIGNED_MATERIAL_ID)


def test_build_material_volume_still_rejects_hu_outside_density_calibration(
    materials,
):
    # Allowing incomplete material assignment must not silently extrapolate
    # the independently defined DoseRAD HU-to-density calibration.
    hu = np.array([[[-1025.0, -100.0]]])

    with pytest.raises(ValueError, match="DoseRAD calibration range"):
        build_material_volume(
            hu,
            materials,
            require_complete_coverage=False,
        )


def test_quantize_doserad_density():
    raw = np.array(
        [[[0.0012, 1.005735, 3.698428]]],
        dtype=np.float64,
    )

    result = quantize_doserad_density(raw)

    expected = np.array(
        [[[0.0015, 1.0055, 3.6985]]],
        dtype=np.float32,
    )

    np.testing.assert_allclose(result, expected, atol=1e-7)


def test_quantize_doserad_density_does_not_modify_input():
    raw = np.array([[[1.005735]]], dtype=np.float64)
    original = raw.copy()

    quantize_doserad_density(raw)

    np.testing.assert_array_equal(raw, original)


def test_density_quantization_rejects_invalid_bin_width():
    with pytest.raises(ValueError, match="bin width"):
        quantize_doserad_density(
            np.ones((1, 1, 1)),
            bin_width_g_cm3=0.0,
        )


def test_density_quantization_rejects_nonpositive_density():
    with pytest.raises(ValueError, match="non-positive"):
        quantize_doserad_density(np.array([[[0.0]]]))


def test_density_quantization_rejects_nonfinite_density():
    with pytest.raises(ValueError, match="non-finite"):
        quantize_doserad_density(np.array([[[np.inf]]]))


def test_constants_retain_expected_high_hu_policy():
    assert HIGH_HU_THRESHOLD == 1620.0
    assert HIGH_HU_MAX == 4000.0
    assert HIGH_HU_TEMPLATE_NAME == "HU1600to1620"
    assert HIGH_HU_REFERENCE_NAME == "HU4000to4000"
