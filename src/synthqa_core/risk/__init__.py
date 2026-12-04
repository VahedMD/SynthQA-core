"""Risk localization metrics for proton/sCT QA."""

from synthqa_core.risk.wepl_dose_gradient import (
    RiskProfile,
    along_ray_gradient,
    compute_plan_risk_profiles,
    compute_risk_profile,
    sample_volume_at_points,
)

__all__ = [
    "RiskProfile",
    "along_ray_gradient",
    "compute_plan_risk_profiles",
    "compute_risk_profile",
    "sample_volume_at_points",
]

from synthqa_core.risk.spatial_map import SparseRiskMap, aggregate_segment_risks

__all__ += ["SparseRiskMap", "aggregate_segment_risks"]
