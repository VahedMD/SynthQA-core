# SynthQA-Core

Physics-informed surrogates for synthetic CT quality assurance in proton therapy.

## Overview

SynthQA-Core estimates proton range displacement caused by differences between a reference CT and a synthetic CT (sCT) without requiring a full Monte Carlo dose recalculation for every evaluation.

The framework computes:

- Proton stopping-power ratio (SPR) and water-equivalent path length (WEPL) along treatment rays
- First-order and finite WEPL-mapping range-shift estimates
- Gradient-weighted risk localization

## Installation

```bash
git clone https://github.com/VahedMD/SynthQA-core.git
cd SynthQA-core
pip install -e .
```

Python 3.10 or later is required.

## Quick start

```python
from synthqa_core.pipeline import QAPipeline

qa = QAPipeline(
    patient_dir="data/cache/huggingface/proton/training/1ABB006",
    patient_id="1ABB006",
)
results = qa.run(model="C")
```

## Reproducing cohort analyses

### Frozen 12-patient stratified cohort

The 12-patient stratified cohort is retained as a completed exploratory analysis.
Its manifest and case-level outputs are historical and are not the primary
development cohort going forward.

### 30-patient expansion cohort (primary)

The current expansion protocol selects 30 technically eligible patients from
the full DoseRAD2026 proton training inventory using NumPy `RandomState(42)`.
The only patient-level exclusions are:
- the frozen 12-patient stratified cohort;
- known metal-artifact patients.

Low-SPR paths, unusual range shifts, pencil-beam comparison membership, and
previous holdout status do not exclude a patient. The old
`expansion_cohort_manifest_v1.csv` is retained for historical traceability and
must not be used as the current cohort definition.

First build or refresh the full local patient inventory:

```bash
PYTHONPATH=src python scripts/build_dataset_manifest.py
```

Then build the v2 expansion manifest:

```bash
PYTHONPATH=src python scripts/build_cohort_manifests.py \
  --inventory data/manifests/doserad2026_proton_patients.csv \
  --output-dir outputs/reproducibility \
  --refresh-expansion
```

Generate case-level outputs separately for each perturbation model:

```bash
PYTHONPATH=src python scripts/run_expansion_cohort.py \
  --cache-dir data/cache/huggingface \
  --cohort-manifest outputs/reproducibility/expansion_cohort_manifest_v2.csv \
  --model A \
  --sampling balanced120 \
  --output outputs/reproducibility/expansion_case_level_A.csv

PYTHONPATH=src python scripts/run_expansion_cohort.py \
  --cache-dir data/cache/huggingface \
  --cohort-manifest outputs/reproducibility/expansion_cohort_manifest_v2.csv \
  --model B \
  --sampling balanced120 \
  --output outputs/reproducibility/expansion_case_level_B.csv

PYTHONPATH=src python scripts/run_expansion_cohort.py \
  --cache-dir data/cache/huggingface \
  --cohort-manifest outputs/reproducibility/expansion_cohort_manifest_v2.csv \
  --model C \
  --sampling balanced120 \
  --output outputs/reproducibility/expansion_case_level_C.csv
```

The expansion runner validates the 30 unique selected IDs, verifies no overlap
with the frozen stratified cohort or known metal-artifact cases, and retains
patients with incomplete local files using explicit status records.

## Data

The analysis uses the [DoseRAD2026](https://huggingface.co/datasets/LMUK-RADONC-PHYS-RES/DoseRAD2026) dataset. Patient data are not included in this repository.

## Citation

If you use this code, please cite the associated manuscript. See `CITATION.cff`.

## License

MIT License. See `LICENSE`.


## Risk engine: Stage 1

See [`docs/RISK_ENGINE_STAGE1.md`](docs/RISK_ENGINE_STAGE1.md) for the sampled-beamlet risk profile and sparse CT-grid map workflow. Run `python scripts/run_expansion_risk.py --model A|B|C` after generating the v2 expansion cohort manifest. The resulting maps are unweighted sampled-beamlet risk localization maps, not complete treatment-plan dose maps or calibrated absolute dose-error predictions.
\n\nSee [`docs/RISK_SAMPLING_COMPARISON.md`](docs/RISK_SAMPLING_COMPARISON.md) for the balanced 120-beamlet sampling comparison and SPR-at-R80 validity outputs.\n
## Expansion-arm manuscript figures and tables

The case-level estimator runner now uses the same balanced 120-beamlet design
as the risk-map workflow and downloads only the selected dose files missing
from the local cache. See
[`docs/EXPANSION_MANUSCRIPT_ANALYSIS.md`](docs/EXPANSION_MANUSCRIPT_ANALYSIS.md)
for the three-model commands and the manuscript figure/table generator.

## Pencil-beam comparison and dose-profile reconstruction

See [`docs/PENCILBEAM_DOSE_RECONSTRUCTION.md`](docs/PENCILBEAM_DOSE_RECONSTRUCTION.md) for the optional pyRadPlan HongPB benchmark and the WEPL-remapped dose-profile comparison. This is a 1-D beamlet-level method benchmark, not a fluence/MU-weighted clinical plan dose calculation.
