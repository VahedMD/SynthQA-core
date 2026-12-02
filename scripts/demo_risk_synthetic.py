#!/usr/bin/env python3
"""Synthetic demonstration of the WEPL–dose-gradient risk metric.

Constructs a simple axial ray through a linear dose ramp and a constant
ΔWEPL, then prints the resulting risk profile. No patient data required.

  PYTHONPATH=src python scripts/demo_risk_synthetic.py
"""
from __future__ import annotations

import numpy as np

from synthqa_core.risk.wepl_dose_gradient import compute_risk_profile
from synthqa_core.surrogates.ray_wepl_on_demand import OnDemandRayWEPLResult
from synthqa_core.surrogates.siddon import SiddonGeometry, SiddonSegments


def main() -> None:
    # 16³ volume, 1 mm isotropic, identity orientation.
    shape = (16, 16, 16)
    geom = SiddonGeometry(
        shape_zyx=shape,
        spacing_xyz=(1.0, 1.0, 1.0),
        origin_xyz=(0.0, 0.0, 0.0),
        direction=(1, 0, 0, 0, 1, 0, 0, 0, 1),
    )

    # Dose increases linearly with x (index 0 in XYZ → last axis in ZYX).
    x = np.arange(16, dtype=np.float64)
    dose = np.broadcast_to(x, shape).copy()

    # Ray along x through the center of the volume.
    n = 10
    lengths = np.ones(n)
    # Constant 1.5 mm cumulative ΔWEPL (sCT longer than CT).
    cum_delta = np.full(n, 1.5)
    segments = SiddonSegments(
        indices_zyx=np.zeros((n, 3), dtype=np.int64),
        lengths_mm=lengths,
        t_enter=0.0,
        t_exit=1.0,
    )
    result = OnDemandRayWEPLResult(
        beam_idx=0,
        gantry_angle=0.0,
        ray_idx=0,
        beamlet_idx=0,
        energy_mev=150.0,
        source_xyz_mm=(1.0, 8.0, 8.0),
        target_xyz_mm=(11.0, 8.0, 8.0),
        segments=segments,
        ct_wepl_mm=10.0,
        sct_wepl_mm=11.5,
        delta_wepl_mm=1.5,
        cumulative_ct_wepl_mm=np.cumsum(lengths),
        cumulative_sct_wepl_mm=np.cumsum(lengths) + cum_delta,
        cumulative_delta_wepl_mm=cum_delta,
        ct_spr=np.ones(n),
        sct_spr=np.ones(n),
    )

    profile = compute_risk_profile(result, dose, geom, smooth_sigma_mm=None)

    print("Synthetic risk profile")
    print("-" * 60)
    print(f"{'path_mm':>10} {'|ΔWEPL|':>10} {'dose':>10} {'|grad|':>10} {'risk':>10}")
    for i in range(profile.n_samples):
        print(
            f"{profile.path_mm[i]:10.2f} "
            f"{abs(profile.cumulative_delta_wepl_mm[i]):10.3f} "
            f"{profile.dose[i]:10.3f} "
            f"{abs(profile.dose_gradient[i]):10.3f} "
            f"{profile.risk[i]:10.3f}"
        )
    print()
    print(f"max risk: {profile.max_risk:.4f} at path {profile.argmax_path_mm:.2f} mm")


if __name__ == "__main__":
    main()
