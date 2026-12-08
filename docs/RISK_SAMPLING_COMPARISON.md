# Balanced 120-beamlet risk-map comparison

## Purpose

Compare a deterministic angularly distributed 120-beamlet subset with the
complete 1,080-beamlet reference for one patient and perturbation model.
The comparison evaluates spatial localization, not clinical plan dose
reconstruction. The risk maps remain unweighted sampled-beamlet maps.

## Frozen sampling pattern

- Beams: `0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33`
- Rays per beam: `0, 3, 7, 11, 14`
- Beamlets per ray: `0, 1`
- Total: `12 × 5 × 2 = 120`

The runner verifies that all selected beamlets exist in the parsed plan. It
then resolves each required dose filename independently: an exact local cache
file is used when present; otherwise only that specific file is downloaded
from the DoseRAD2026 Hugging Face dataset. It does not enumerate the local dose
directory to decide which beamlets to process, and it does not download the
patient's complete dose inventory unless `--sampling all` explicitly requests
all planned beamlets.

For `balanced120`, only the 120 selected dose files are checked and potentially
downloaded. Existing non-selected dose files in the same directory are ignored.
For the full-reference run, only the single reference patient's missing planned
beamlet files are fetched. Downloads are retained in the normal Hugging Face
local cache, so rerunning the same command reuses them. Use `--offline` to
prohibit downloads and fail with a list of missing requested files.

## Run the reference and balanced subset

Run from the repository root, using the local DoseRAD patient cache and
material reference file. The patient must be a selected member of the v2
expansion manifest.

```powershell
$common = @(
  "--cache-dir", "data/cache/huggingface",
  "--cohort-manifest", "outputs/reproducibility/expansion_cohort_manifest_v2.csv",
  "--patient-id", "1THB143",
  "--model", "A"
)

python scripts/run_expansion_risk.py @common `
  --sampling all `
  --output-dir outputs/risk_maps_1080

python scripts/run_expansion_risk.py @common `
  --sampling balanced120 `
  --output-dir outputs/risk_maps_balanced120
```

Each run writes a ray-level CSV, patient-level CSV, metadata JSON, and sparse
NPZ map. The patient CSV records `n_dose_cached` and `n_dose_downloaded` so
local reuse and network retrieval are auditable. Keep the output directories
separate so the runs cannot overwrite one another.

## Compare the results

```powershell
python scripts/compare_risk_sampling.py `
  --full-ray-csv outputs/risk_maps_1080/expansion_ray_risk_A.csv `
  --sampled-ray-csv outputs/risk_maps_balanced120/expansion_ray_risk_A.csv `
  --full-map outputs/risk_maps_1080/model_A/1THB143_risk_map.npz `
  --sampled-map outputs/risk_maps_balanced120/model_A/1THB143_risk_map.npz `
  --output-json outputs/manuscript/risk_maps/balanced120_comparison_A.json
```

The comparison checks exact balanced-key membership and subset integrity,
paired beamlet-level outputs, ray risk distributions, spatial coverage,
common-voxel correlation, maximum-risk location displacement, and capture of
the highest-risk reference voxels. High-risk capture is defined against the
full-map ranking, not separately calculated thresholds in each map.

## First-order SPR validity outputs

The ray-level CSV retains `delta_r_pred_mm` as a backward-compatible alias
for the raw first-order estimate and adds:

- `SPR_ref_R80`
- `first_order_validity_category`
- `delta_r_first_order_raw_mm`
- `delta_r_first_order_valid_mm`

The validity-qualified estimate is reported only when `SPR_ref_R80 >= 0.5`.
All raw estimates and observations remain in the output. This is a
study-defined estimator-validity qualification, not a clinical acceptance
threshold. The analytical finite-remapping estimate remains separate and is
not an independent perturbed-sCT Monte Carlo recalculation.
