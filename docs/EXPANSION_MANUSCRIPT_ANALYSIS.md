# Expansion-arm manuscript analysis workflow

## Scope

The 30-patient expansion arm characterizes the proposed fast proton sCT-QA
surrogate under the three predefined synthetic perturbation models. It is not
a patient-specific clinical model-validation study and it does not establish
clinical acceptance thresholds.

The manuscript analysis is organized around:

1. gradient-weighted WEPL risk localization;
2. first-order versus finite analytical WEPL-mapping range estimates;
3. local SPR validity at reference R80;
4. Model-B anatomical exposure and negative controls; and
5. computational coverage of the sparse sampled-beamlet maps.

Beamlet observations are nested within patients. Pooled ray statistics are
reported descriptively, with patient-level summaries and patient-cluster
bootstrap intervals for the primary patient-level MAE summary. Do not treat
3,600 beamlet records as 3,600 independent patients.

## Step 1 — Regenerate balanced case-level estimator outputs

The case-level CSVs in earlier archives may have been produced with the old
unbalanced design (beams 0,3,...,21 and even rays). Those files must not be
combined with the current balanced risk-map CSVs.

The updated `scripts/run_expansion_cohort.py` uses the same frozen balanced
selection as `run_expansion_risk.py`:

- beams: `0,3,6,9,12,15,18,21,24,27,30,33`;
- rays per beam: `0,3,7,11,14`;
- beamlets per ray: `0,1`;
- 120 beamlets per patient.

For each patient, the runner calculates WEPL only for those selected beamlet
keys. It checks each exact requested dose filename in the local cache and
downloads only missing selected files from Hugging Face. It does not use
`dose_dir.glob()` or any other local directory listing to decide which
beamlets to process. `--sampling all` is an explicit opt-in and should only be
used for the one full-reference patient, not the 30-patient expansion arm.

Run from the repository root:

```powershell
$common = @(
  "--cache-dir", "data/cache/huggingface",
  "--cohort-manifest", "outputs/reproducibility/expansion_cohort_manifest_v2.csv",
  "--sampling", "balanced120"
)

python scripts/run_expansion_cohort.py @common `
  --model A `
  --output outputs/reproducibility/expansion_case_level_A.csv

python scripts/run_expansion_cohort.py @common `
  --model B `
  --output outputs/reproducibility/expansion_case_level_B.csv

python scripts/run_expansion_cohort.py @common `
  --model C `
  --output outputs/reproducibility/expansion_case_level_C.csv
```

The runner writes a companion patient summary beside each case-level CSV:
`expansion_case_level_<MODEL>_patient_summary.csv`. It records selected,
cached, downloaded and processed beamlet counts. Add `--offline` to prohibit
network downloads and fail if a selected dose file is missing.

The current balanced risk-map CSVs in
`outputs/risk_maps_balanced120/` do not need to be regenerated if they
correspond to the current frozen manifest and source version.

## Step 2 — Install figure/table dependencies

```bash
pip install -e ".[figures]"
```

The optional `figures` extra installs Matplotlib and pandas.

## Step 3 — Generate all expansion-arm manuscript figures and tables

```powershell
python scripts/manuscript/generate_expansion_manuscript.py `
  --manifest outputs/reproducibility/expansion_cohort_manifest_v2.csv `
  --case-dir outputs/reproducibility `
  --risk-dir outputs/risk_maps_balanced120 `
  --output-dir outputs/manuscript/expansion `
  --representative-patient 1THB143
```

The generator strictly checks:

- exactly 30 selected manifest patients;
- 120 balanced beamlet keys per patient and model;
- no duplicate beamlet keys;
- exact patient/beam/ray/beamlet key equality between case-level and risk CSVs;
- matching reference-CT SPR at R80 across perturbation models; and
- successful patient-level risk-map summaries.

It will intentionally stop if old unbalanced case-level CSVs are supplied.

## Generated tables

The script writes CSV and LaTeX versions under `outputs/manuscript/expansion/tables/`:

| File | Content |
|---|---|
| `table1_cohort` | Expansion cohort composition and beamlet sampling |
| `table2_risk_distribution` | Risk distributions by model and anatomical region, including patient-level summaries |
| `table3_estimator_performance` | First-order versus finite-map error for SPR-qualified observations |
| `table3b_patient_estimator_errors` | Per-patient estimator error summaries |
| `table4_spr_validity` | Reference-CT SPR validity distribution at reference R80; all classes retained |
| `table4b_r80_availability` | Distal R80 availability/status distribution |
| `table5_model_b_exposure` | Model-B bone-affected, negative-control and unclassifiable exposure groups |
| `table6_sparse_map_computation` | Patient-level sparse map voxel counts and processing time |

## Generated figures

The script writes PNG and PDF versions under
`outputs/manuscript/expansion/figures/`:

1. Patient-level P95 ray-risk distribution by model and region.
2. First-order versus finite analytical range mapping for `SPR_ref_R80 >= 0.5`.
3. Patient-clustered estimator absolute error by model and region.
4. Reference-CT SPR validity distribution at reference R80.
5. Model-B estimator discrepancy by anatomical exposure class.
6. Representative 1THB143 sparse risk-map maximum projections for Models A/B/C.

Figure 6 is a projection of sparse risk-map values and has no CT anatomy
overlay. Unmapped voxels are blank, not zero. Risk maps are not fluence/MU
weighted full-plan maps.

## Interpretation and reporting rules

- The first-order primary comparison uses the study-defined qualification
  `SPR_ref_R80 >= 0.5`; low-SPR and unclassifiable observations remain in
  validity and availability tables, and raw estimates remain in the source
  CSVs.
- The validity category is based on reference-CT SPR at reference R80. It is
  therefore a reference-path property and should not be counted as three
  independent model-specific distributions.
- The finite mapping is analytical remapping of the reference dose profile,
  not an independent Monte Carlo dose recalculation on a perturbed sCT.
- The risk score is `|cumulative ΔWEPL| × |dose gradient|`. It is a
  gradient-weighted localization/sensitivity measure, not calibrated absolute
  dose error.
- The risk maps are unweighted sampled-beamlet sparse maps. They do not
  incorporate clinical fluence or monitor-unit weighting.
- Do not create post-hoc patient exclusions, clinical risk tiers, or
  patient-level pass/fail validation claims from this analysis.
