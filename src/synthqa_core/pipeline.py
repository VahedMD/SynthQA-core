"""High-level entry point for ray-centric proton/sCT QA.

Typical use:

    from synthqa_core.pipeline import QAPipeline

    qa = QAPipeline.from_patient_dir(
        patient_dir="/path/to/1ABB006",
        patient_id="1ABB006",
        materials_path="data/reference/doserad2026_geant4_materials.json",
    )
    results = qa.run(model="B")          # or "A", or a custom HU array
    for r in results:
        print(r.summary())
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from synthqa_core.calibration.doserad_materials import (
    DoseRADMaterial,
    load_doserad_materials,
)
from synthqa_core.io.image_loader import load_image
from synthqa_core.io.plan_parser import DoseRADPlan, parse_doserad_plan
from synthqa_core.risk.wepl_dose_gradient import (
    RiskProfile,
    actual_range_shift_mm,
    classify_risk_tier,
    compute_risk_profile,
    predicted_range_shift_mm,
)
from synthqa_core.surrogates.perturbation import apply_model_a, apply_model_b
from synthqa_core.surrogates.ray_spr import SPRCache
from synthqa_core.surrogates.ray_wepl_on_demand import (
    OnDemandRayWEPLResult,
    process_plan_rays_on_demand,
)
from synthqa_core.surrogates.siddon import SiddonGeometry


@dataclass
class BeamletQAResult:
    """QA summary for one beamlet."""

    beam_idx: int
    ray_idx: int
    beamlet_idx: int
    energy_mev: float
    delta_wepl_max_mm: float
    delta_r_pred_mm: float
    delta_r_act_mm: float
    risk_max: float
    highest_tier: int
    wepl_result: OnDemandRayWEPLResult
    risk_profile: RiskProfile | None = None

    def summary(self) -> str:
        return (
            f"B{self.beam_idx}_R{self.ray_idx}_L{self.beamlet_idx} "
            f"E={self.energy_mev:.1f} MeV  "
            f"|ΔWEPL|={self.delta_wepl_max_mm:.2f} mm  "
            f"ΔR_pred={self.delta_r_pred_mm:+.2f} mm  "
            f"tier={self.highest_tier}"
        )


class QAPipeline:
    """Load a patient once, then run Model A/B or custom sCT perturbations."""

    def __init__(
        self,
        ct_hu: NDArray,
        plan: DoseRADPlan,
        geometry: SiddonGeometry,
        materials: list[DoseRADMaterial],
        patient_id: str = "",
    ) -> None:
        self.ct_hu = np.asarray(ct_hu)
        self.plan = plan
        self.geometry = geometry
        self.materials = materials
        self.patient_id = patient_id
        self.cache = SPRCache()

    @classmethod
    def from_patient_dir(
        cls,
        patient_dir: str | Path,
        patient_id: str,
        materials_path: str | Path,
    ) -> "QAPipeline":
        patient_dir = Path(patient_dir)
        ct_path = patient_dir / "image" / "ct.mha"
        plan_path = patient_dir / f"{patient_id}.json"
        ct_image = load_image(ct_path)
        plan = parse_doserad_plan(plan_path)
        materials = load_doserad_materials(materials_path)
        geometry = SiddonGeometry.from_metadata(ct_image)
        return cls(
            ct_hu=ct_image["array"],
            plan=plan,
            geometry=geometry,
            materials=materials,
            patient_id=patient_id,
        )

    def _make_sct(
        self,
        model: Literal["A", "B"] | None,
        sct_hu: NDArray | None,
    ) -> NDArray:
        if model is not None and sct_hu is not None:
            raise ValueError("Provide either model or sct_hu, not both.")
        if model == "A":
            return apply_model_a(self.ct_hu)
        if model == "B":
            return apply_model_b(self.ct_hu)
        if sct_hu is not None:
            return np.asarray(sct_hu)
        return np.array(self.ct_hu, copy=True)

    def run(
        self,
        model: Literal["A", "B"] | None = None,
        sct_hu: NDArray | None = None,
        dose_dir: str | Path | None = None,
        include_risk: bool = True,
    ) -> list[BeamletQAResult]:
        """Run the on-demand pathway and, if dose_dir is given, the risk metrics.

        Parameters
        ----------
        model:
            "A" (+50 HU) or "B" (−200 HU on bone). Mutually exclusive with sct_hu.
        sct_hu:
            Explicit sCT volume (ZYX). If omitted and model is None, CT is used.
        dose_dir:
            Directory of Dose_B*_R*_L*.mha files. When provided, risk, R80 and
            tier are computed for every available beamlet.
        include_risk:
            If False, only WEPL results are returned (risk_profile stays None).
        """
        sct = self._make_sct(model, sct_hu)
        wepl_results = process_plan_rays_on_demand(
            self.plan,
            self.ct_hu,
            sct,
            self.geometry,
            self.materials,
            cache=self.cache,
            include_cumulative=True,
            include_spr_samples=False,
        )

        out: list[BeamletQAResult] = []
        dose_dir_path = Path(dose_dir) if dose_dir is not None else None

        for wr in wepl_results:
            risk_profile = None
            delta_r_pred = float("nan")
            delta_r_act = float("nan")
            risk_max = float("nan")
            highest_tier = 0

            if include_risk and dose_dir_path is not None:
                fname = f"Dose_B{wr.beam_idx}_R{wr.ray_idx}_L{wr.beamlet_idx}.mha"
                dose_path = dose_dir_path / fname
                if dose_path.is_file():
                    dose_image = load_image(dose_path)
                    dose_geom = SiddonGeometry.from_metadata(dose_image)
                    risk_profile = compute_risk_profile(
                        wr, dose_image["array"], dose_geom
                    )
                    delta_r_pred = predicted_range_shift_mm(risk_profile)
                    delta_r_act = actual_range_shift_mm(risk_profile)
                    risk_max = float(risk_profile.max_risk)
                    max_g = (
                        float(np.nanmax(np.abs(risk_profile.dose_gradient)))
                        if risk_profile.dose_gradient.size
                        else 0.0
                    )
                    tiers = [
                        classify_risk_tier(
                            abs(float(risk_profile.cumulative_delta_wepl_mm[i])),
                            abs(float(risk_profile.dose_gradient[i])),
                            max_g,
                        )
                        for i in range(risk_profile.n_samples)
                        if np.isfinite(risk_profile.dose_gradient[i])
                    ]
                    highest_tier = max(tiers) if tiers else 0

            out.append(
                BeamletQAResult(
                    beam_idx=wr.beam_idx,
                    ray_idx=wr.ray_idx,
                    beamlet_idx=wr.beamlet_idx,
                    energy_mev=wr.energy_mev,
                    delta_wepl_max_mm=float(np.max(np.abs(wr.cumulative_delta_wepl_mm)))
                    if wr.cumulative_delta_wepl_mm is not None
                    else abs(wr.delta_wepl_mm),
                    delta_r_pred_mm=delta_r_pred,
                    delta_r_act_mm=delta_r_act,
                    risk_max=risk_max,
                    highest_tier=highest_tier,
                    wepl_result=wr,
                    risk_profile=risk_profile,
                )
            )
        return out
