# SPR-validity and Model-B exposure analysis stage

This stage adds the agreed validity classification and anatomical bookkeeping without changing the existing manuscript tables or legacy analysis scripts.

## Definitions implemented

### Primary local validity class

Classification is based on `SPR_ref_R80`, because this is the local reference SPR in the denominator of the first-order estimator:

| `SPR_ref_R80` | `SPR_validity_regime` |
|---|---|
| `< 0.5` | `low_spr_outside_validity` |
| `0.5` through `0.9`, inclusive | `intermediate` |
| `> 0.9` and `< 1.1` | `soft_tissue` |
| `>= 1.1` | `bone` |
| unavailable/non-finite | `unclassifiable` |

The full-path diagnostics are kept separate:

- `SPR_ref_min_path`: minimum sampled reference SPR along the complete Siddon path.
- `Low_SPR_path_flag`: whether any sampled reference-CT segment along the complete path has SPR `< 0.5`.

A ray may therefore have a soft-tissue or bone local R80 class and still have `Low_SPR_path_flag=true`. These are different diagnostics and must not be conflated.

### Model B anatomical exposure

Model B modifies the reference-CT voxels with `HU > 300`. For each beamlet, the code tests whether any Siddon voxel segment entering before the reference R80 depth intersects that mask. It writes:

- `ModelB_modified_voxel_intersection_to_R80`
- `ModelB_modified_segment_count_to_R80`
- `ModelB_exposure_class`: `bone_affected`, `negative_control`, or `unclassifiable`.

A segment beginning exactly at R80 is excluded; a segment containing R80 is included because it was entered before the evaluation depth. Models A and C are marked `not_applicable` for this Model-B-specific field.

The exposure flag is anatomical (mask intersection), not inferred from the resulting ΔWEPL. This avoids using the outcome to define the exposure group.

### First-order estimator behavior

The previous fallback that silently substituted `SPR=1.0` when local SPR was unavailable has been removed. In such cases, `FirstOrder_mm` is blank/NaN and the validity class is `unclassifiable`.

## Rerun commands

Run these from the repository root in the user's local environment, where the DoseRAD patient cache and material JSON are available:

```powershell
python scripts/run_stratified_cohort.py --cache-dir data/cache/huggingface --model A --output outputs/reproducibility/stratified_case_level_A.csv
python scripts/run_stratified_cohort.py --cache-dir data/cache/huggingface --model B --output outputs/reproducibility/stratified_case_level.csv
python scripts/run_stratified_cohort.py --cache-dir data/cache/huggingface --model C --output outputs/reproducibility/stratified_case_level_C.csv
```

Then generate the summaries:

```powershell
python scripts/generate_validity_summaries.py `
  --model-a outputs/reproducibility/stratified_case_level_A.csv `
  --model-b outputs/reproducibility/stratified_case_level.csv `
  --model-c outputs/reproducibility/stratified_case_level_C.csv
```

The summary script writes four new files under `outputs/reproducibility/`:

- `spr_validity_performance_summary.csv`: descriptive pooled statistics by model, region, validity regime, and Model-B exposure class.
- `spr_validity_patient_summary.csv`: separate per-patient summaries, preserving patient as the clustering unit.
- `spr_validity_primary_analysis.csv`: excludes low-SPR/unclassifiable observations; for Model B it includes only bone-affected observations.
- `model_b_negative_control_summary.csv`: reports Model-B negative controls separately.

Do not treat beamlet records as independent patients. The patient-level output is descriptive; formal uncertainty estimation should resample or model patients as clusters.

## Important reproducibility note

The supplied ZIP does not contain the local DoseRAD patient image cache or the material JSON required to regenerate the three 12-patient CSVs. The code changes are therefore supplied, but the enriched A/B/C CSVs and new summaries must be generated in the user's local environment using the commands above. Existing CSVs and manuscript tables are retained unchanged in this ZIP.
