
from synthqa_core.io.plan_parser import (
    parse_doserad_plan,
    validate_doserad_layout,DoseRADPlan
)

def test_dose_filename_mapping():
    assert DoseRADPlan.dose_filename(0, 0, 0) == "Dose_B0_R0_L0.mha"

def test_parse_plan_structure():
    sample = {
        "iso_center": [-16.1283, -62.0295, 73.9938],
        "beams": [
            {
                "beam_idx": 0,
                "gantry_angle": 0.0,
                "rays": [
                    {
                        "ray_idx": 0,
                        "ray_source": [-16.13, -1062.03, 33.99],
                        "ray_target": [-16.13, -62.03, 33.99],
                        "beamlets": [
                            {"beamlet_idx": 0, "energy": 45.5978},
                            {"beamlet_idx": 1, "energy": 126.1016},
                        ],
                    }
                ],
            }
        ],
    }

    plan = parse_doserad_plan(sample)

    assert plan.iso_center == (-16.1283, -62.0295, 73.9938)
    assert len(plan.beams) == 1

    beam, ray, beamlet = next(plan.iter_beamlets())

    assert beam.beam_idx == 0
    assert ray.ray_idx == 0
    assert beamlet.beamlet_idx == 0
    assert beamlet.energy_mev == 45.5978


def test_dose_filename_mapping():
    assert DoseRADPlan.dose_filename(0, 0, 0) == "Dose_B0_R0_L0.mha"


def test_plan_layout_validation():
    sample = {
        "iso_center": [0, 0, 0],
        "beams": [
            {
                "beam_idx": 0,
                "gantry_angle": 0,
                "rays": [
                    {
                        "ray_idx": 0,
                        "ray_source": [0, 0, 0],
                        "ray_target": [0, 0, 10],
                        "beamlets": [
                            {"beamlet_idx": 0, "energy": 100},
                            {"beamlet_idx": 1, "energy": 150},
                        ],
                    }
                ],
            }
        ],
    }

    plan = parse_doserad_plan(sample)

    validate_doserad_layout(
        plan,
        expected_beams=1,
        expected_rays_per_beam=1,
        expected_beamlets_per_ray=2,
    )
