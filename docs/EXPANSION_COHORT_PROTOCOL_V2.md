# 30-patient expansion cohort — protocol v2

## Purpose

The expansion cohort is the principal patient cohort for development and evaluation
of the fast ray-based SynthQA surrogate.

## Selection

- Source: DoseRAD2026 proton training-split patient inventory.
- Candidate ordering: NumPy `RandomState(42).permutation`, applied to the full
  candidate inventory in its recorded order.
- Target: first 30 technically eligible candidates after applying only the
  exclusions below.
- Required technical availability: CT, plan JSON, and at least one dose file.
- Exclude the frozen 12-patient stratified cohort.
- Exclude metal-artifact patients (`KNOWN_METAL` in the cohort module, plus
  any `metal` annotation provided by the inventory).

## Explicit non-exclusions

- Low-SPR paths or low local SPR.
- Unusual or large range-shift estimates.
- First-order estimator failure or poor agreement with finite mapping.
- Prior exclusion or holdout status.
- Pencil-beam comparison membership.
- Any post-hoc performance-based criterion.

In particular, `1ABB143` and `1THB121` are not specially excluded. They are
eligible for selection if they occur within the seeded candidate order and meet
the technical file-availability requirement.

## Reproducibility and output

The new manifest is written to:

- `outputs/reproducibility/expansion_cohort_manifest_v2.csv`
- `outputs/reproducibility/expansion_cohort_summary_v2.json`

The previous `expansion_cohort_manifest_v1.csv` and its summary are retained as
historical records and must not be used as the v2 cohort definition.

Case-level results are generated separately for A, B, and C using
`scripts/run_expansion_cohort.py`. No Monte Carlo or C++ code is run or modified.
