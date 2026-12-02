
from pathlib import Path

import numpy as np

from synthqa_core.io.image_loader import load_image
from synthqa_core.io.plan_parser import parse_doserad_plan
from synthqa_core.surrogates.siddon import SiddonGeometry
from synthqa_core.surrogates.ray_wepl import process_plan_rays


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PATIENT_ID = "1ABB006"

PATIENT_DIR = (
    PROJECT_ROOT
    / "data"
    / "cache"
    / "huggingface"
    / "proton"
    / "training"
    / PATIENT_ID
)

CT_PATH = PATIENT_DIR / "image" / "ct.mha"
PLAN_PATH = PATIENT_DIR / f"{PATIENT_ID}.json"


# ---------------------------------------------------------
# Load image and plan
# ---------------------------------------------------------

print("=" * 65)
print("SynthQA-Core: Ray-level WEPL integration test")
print("=" * 65)

if not CT_PATH.exists():
    raise FileNotFoundError(CT_PATH)

if not PLAN_PATH.exists():
    raise FileNotFoundError(PLAN_PATH)

ct_image = load_image(CT_PATH)
plan = parse_doserad_plan(PLAN_PATH)

geometry = SiddonGeometry.from_metadata(ct_image)

image_shape = ct_image["array"].shape

print(f"Patient:       {PATIENT_ID}")
print(f"Image shape:   {image_shape}")
print(f"Image spacing: {ct_image['spacing_xyz']}")
print(f"Number beams:  {len(plan.beams)}")


# ---------------------------------------------------------
# Construct synthetic SPR volumes
# ---------------------------------------------------------
# These are deliberately constant SPR fields.
# This test validates geometry and integration, NOT physical
# HU-to-SPR calibration.

ct_spr = np.broadcast_to(
    np.float32(1.0),
    image_shape,
)

sct_spr = np.broadcast_to(
    np.float32(1.01),
    image_shape,
)


# ---------------------------------------------------------
# Process all physical rays
# ---------------------------------------------------------

results = process_plan_rays(
    plan=plan,
    ct_spr=ct_spr,
    sct_spr=sct_spr,
    geometry=geometry,
    include_cumulative=True,
)


# ---------------------------------------------------------
# Validate output
# ---------------------------------------------------------

expected_rays = 540
expected_beamlets = 1080

total_beamlets = sum(
    result.n_beamlets
    for result in results
)

total_segments = sum(
    result.n_segments
    for result in results
)

empty_rays = sum(
    result.n_segments == 0
    for result in results
)

print("\nResults")
print("-" * 65)
print(f"Processed rays:       {len(results)}")
print(f"Associated beamlets:  {total_beamlets}")
print(f"Total segments:       {total_segments}")
print(f"Empty rays:           {empty_rays}")

assert len(results) == expected_rays
assert total_beamlets == expected_beamlets
assert total_segments > 0

# All rays for this previously audited patient intersect the CT.
assert empty_rays == 0

# Verify the constant SPR relationship for every ray.
for result in results:
    assert result.n_segments > 0

    # CT SPR = 1.0, sCT SPR = 1.01.
    # Therefore, delta WEPL must equal 0.01 * ray path length.
    assert np.isclose(
        result.delta_wepl_mm,
        0.01 * result.segments.total_length_mm,
        rtol=1e-6,
        atol=1e-6,
    )

    assert np.isclose(
        result.ct_wepl_mm,
        result.segments.total_length_mm,
        rtol=1e-6,
        atol=1e-6,
    )

    assert np.isclose(
        result.sct_wepl_mm,
        1.01 * result.segments.total_length_mm,
        rtol=1e-6,
        atol=1e-6,
    )

print("\nFirst ray:")
print(results[0])

print("\nAll integration checks passed.")
