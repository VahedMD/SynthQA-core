"""Digital bone-slab phantom for spatial-localization tests.

Geometry (manuscript Section 2.1 / evaluation set a):
- 100 × 100 × 100 voxels at 2 mm isotropic (20 cm cube)
- Water-equivalent background (0 HU)
- Rectangular bone slab 1000 HU, 20 × 80 × 40 mm³
  at Z = 40–50, Y = 30–70, X = 40–60 (voxel indices)
- Uniform beam along +Z
- Analytical Bragg peak at Z = 75 (150 mm), distal to the slab

The analytical dose uses an asymmetric profile: flat entrance, rising proximal
shoulder, and a sharp distal fall-off (~4 mm) so that the first-order risk
map and the reconstructed |ΔD| overlap well under Model B.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from synthqa_core.surrogates.perturbation import apply_model_b
from synthqa_core.surrogates.siddon import SiddonGeometry


@dataclass(frozen=True)
class DigitalBoneSlab:
    hu: NDArray[np.float64]
    dose_ref: NDArray[np.float64]
    geometry: SiddonGeometry
    slab_mask: NDArray[np.bool_]


def _analytical_bragg_profile(
    n_z: int,
    peak_z: int,
    spacing_mm: float,
    falloff_mm: float = 4.0,
) -> NDArray[np.float64]:
    """Asymmetric analytical depth-dose.

    Entrance plateau, soft proximal rise, sharp distal fall-off.
    Peak is normalized to 1.0.
    """
    z_mm = np.arange(n_z, dtype=np.float64) * spacing_mm
    peak_mm = peak_z * spacing_mm
    # Proximal: slow rise over ~40 mm before the peak.
    proximal = np.exp(-0.5 * ((np.maximum(peak_mm - z_mm, 0.0)) / 25.0) ** 2)
    # Distal: sharp fall-off.
    distal = np.exp(-0.5 * ((np.maximum(z_mm - peak_mm, 0.0)) / falloff_mm) ** 2)
    profile = proximal * distal
    # Flatten the far entrance (z << peak) so gradient is near zero there.
    entrance = z_mm < (peak_mm - 40.0)
    if np.any(entrance):
        profile[entrance] = profile[entrance].max() * 0.15
    profile /= profile.max()
    return profile


def create_digital_bone_slab(
    shape: tuple[int, int, int] = (100, 100, 100),
    spacing_mm: float = 2.0,
    slab_z: tuple[int, int] = (40, 50),
    slab_y: tuple[int, int] = (30, 70),
    slab_x: tuple[int, int] = (40, 60),
    bone_hu: float = 1000.0,
    peak_z: int = 75,
    falloff_mm: float = 4.0,
) -> DigitalBoneSlab:
    """Build the phantom, reference dose and geometry."""
    z, y, x = shape
    hu = np.zeros(shape, dtype=np.float64)
    hu[slab_z[0]:slab_z[1], slab_y[0]:slab_y[1], slab_x[0]:slab_x[1]] = bone_hu
    slab_mask = hu > 300

    profile = _analytical_bragg_profile(z, peak_z, spacing_mm, falloff_mm)
    dose_ref = np.broadcast_to(profile[:, None, None], shape).copy()

    geometry = SiddonGeometry(
        shape_zyx=shape,
        spacing_xyz=(spacing_mm, spacing_mm, spacing_mm),
        origin_xyz=(0.0, 0.0, 0.0),
        direction=(1, 0, 0, 0, 1, 0, 0, 0, 1),
    )
    return DigitalBoneSlab(
        hu=hu, dose_ref=dose_ref, geometry=geometry, slab_mask=slab_mask
    )


def apply_model_b_to_phantom(phantom: DigitalBoneSlab) -> NDArray[np.float64]:
    """Return the Model-B perturbed HU volume (slab only)."""
    return apply_model_b(phantom.hu)
