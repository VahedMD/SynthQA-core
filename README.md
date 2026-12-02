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

## Reproducing the manuscript analysis

```bash
# Generate case-level results
PYTHONPATH=src python scripts/run_stratified_cohort.py \
  --cache-dir data/cache/huggingface \
  --model C \
  --output outputs/reproducibility/stratified_case_level_C.csv

# Generate tables and figures
python scripts/manuscript/generate_tables.py \
  --model-b outputs/reproducibility/stratified_case_level.csv \
  --model-c outputs/reproducibility/stratified_case_level_C.csv \
  --model-a outputs/reproducibility/stratified_case_level_A.csv \
  --output-dir outputs/manuscript/tables
```

## Data

The analysis uses the [DoseRAD2026](https://huggingface.co/datasets/LMUK-RADONC-PHYS-RES/DoseRAD2026) dataset. Patient data are not included in this repository.

## Citation

If you use this code, please cite the associated manuscript. See `CITATION.cff`.

## License

MIT License. See `LICENSE`.
