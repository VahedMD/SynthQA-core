> **Historical draft:** This document summarizes the completed 12-patient stratified cohort only. It is not the 30-patient expansion-arm analysis and must not be used as the current expansion results.

# Results draft — stratified cohort

## Cohort

The stratified cohort comprised 12 non-metal patients (6 thorax, 6 abdomen) from the DoseRAD2026 proton training set. Metal-artifact patients were excluded because the abdominal metal stratum contained only two cases and metal artifacts are outside the scope of the sCT range-QA question.

## Estimator agreement

On rays with tissue-like local SPR (0.5 < SPR_ref < 1.5), the first-order approximation agreed with the finite WEPL mapping as follows:

| Model | Typical shift | MedAE | Pearson r |
|-------|---------------|-------|-----------|
| B (bone −200 HU) | ~0.4 mm | 0.03 mm | 0.97 |
| C (realistic noise) | ~0.5 mm | 0.03 mm | 0.86–0.96 |
| A (global +50 HU) | ~6 mm | 0.14 mm | 0.84–0.97 |

Model B and Model C, which represent typical sCT error magnitudes, showed median absolute errors of approximately 0.03 mm. Model A, which probes the edge of the first-order validity regime, showed larger but still sub-millimetre median error.

## Physical interpretation

The first-order approximation ΔR ≈ −ΔWEPL(R80) / SPR_ref(R80) assumes that the local SPR represents the SPR over the displacement interval. This assumption holds for tissue-like SPR. It fails when the local SPR is very low (air or streak artifact), because the denominator approaches zero and the predicted shift diverges. These failures are ray-level, not patient-level, and are identifiable from the local SPR.

## Limitations

The finite mapping is an analytical remapping of the reference dose profile. It is not an independent Monte Carlo dose recalculation. Agreement with the finite mapping demonstrates internal consistency of the WEPL-based estimators, not independent dose validation.

The cohort is small (n = 12) and deliberately stratified. Results should not be interpreted as representative of the broader clinical population without further validation on the expansion cohort.
