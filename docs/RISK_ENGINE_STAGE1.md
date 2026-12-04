# Risk engine: first spatial-map implementation

## Scope

This stage extends the existing ray-wise metric

\[
R(s)=|\Delta WEPL(s)|\left|\frac{\partial D_{\mathrm{ref}}(s)}{\partial s}\right|
\]

from per-beamlet profiles to a sparse CT-grid representation. It does not
change Siddon traversal, WEPL calculation, dose sampling, or the existing
range-shift estimators.

## Spatial aggregation

For each sampled beamlet, each Siddon segment contributes its finite risk
value to the corresponding CT voxel. The sparse map stores:

- `risk_max`: maximum contribution among sampled beamlet segments in that voxel;
- `risk_mean`: arithmetic mean of those contributions;
- `n_contributors`: number of finite segment contributions.

The maximum is a conservative sampled-beamlet envelope. The mean describes
the average among sampled contributions. Neither is fluence- or
monitor-unit-weighted. Voxels not traversed by any valid sampled segment are
not stored and become NaN if the sparse map is expanded to a dense array.

## Interpretation limits

The DoseRAD ray/beamlet set is not a complete clinical treatment plan.
Accordingly, these maps must be described as **sampled-beamlet risk
localization maps**, not patient treatment-plan dose-risk maps. The current
risk quantity is a localization/sensitivity proxy; it is not a calibrated
prediction of absolute dose error. The finite dose-profile remapping used
elsewhere in the project is analytical and is not an independent perturbed-sCT
Monte Carlo recalculation.

No final clinical risk tiers are introduced in this stage. Existing
\(\Delta WEPL\) and relative-gradient tier thresholds are exploratory and
should not be described as clinically validated. Clinical classification
requires a pre-specified acceptable dose/range tolerance and a suitable
validation endpoint.

## Run

From the repository root, after generating the v2 expansion manifest:

```powershell
python scripts/run_expansion_risk.py --model A
python scripts/run_expansion_risk.py --model B
python scripts/run_expansion_risk.py --model C
```

For a short smoke test:

```powershell
python scripts/run_expansion_risk.py --model A --max-patients 1
```

Optional dose-profile smoothing can be requested with `--smooth-sigma-mm`.
The default is no smoothing. A smoothing-sensitivity analysis should be
performed before selecting a final setting.

## Outputs

For each model, the script writes:

- `outputs/risk_maps/expansion_ray_risk_<MODEL>.csv`: one row per matched
  ray–beamlet, including maximum risk, its path location, ΔWEPL and dose
  gradient at that location, and range-shift diagnostics when R80 exists;
- `outputs/risk_maps/expansion_patient_risk_<MODEL>.csv`: per-patient
  processing and map-coverage summary;
- `outputs/risk_maps/model_<MODEL>/<PATIENT>_risk_map.npz`: sparse spatial
  map and CT geometry;
- `outputs/risk_maps/risk_map_metadata_<MODEL>.json`: metric and aggregation
  metadata.

The NPZ stores `shape_zyx`, `flat_indices`, `risk_max`, `risk_mean`,
`n_contributors`, `origin_xyz`, `spacing_xyz`, and `direction`. Use
`SparseRiskMap.to_dense()` when a dense array is needed for visualization.

## Runtime measurement

`elapsed_patient_ms` in the new risk outputs measures the full patient
processing performed by this script, including CT loading, perturbation,
ray-WEPL calculation, dose loading, risk-profile calculation, and map
aggregation. It is distinct from the earlier expansion case-level `Time_ms`,
which was captured before dose-profile processing.
