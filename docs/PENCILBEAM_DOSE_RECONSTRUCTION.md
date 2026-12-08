# Pencil-beam comparison and WEPL dose-profile reconstruction

## Purpose and scope

This stage tests the SynthQA WEPL-based dose-profile reconstruction against an
independent analytical proton pencil-beam calculation. It is a beamlet-level
method benchmark, not a clinical treatment-plan recalculation or a patient
acceptance/validation study.

The initial benchmark uses patient `1THB143`, the frozen balanced 120-beamlet
sample, and the three predefined perturbation models. The full 1,080-beamlet
MC inventory is not required. Only the 120 selected MC reference dose files are
resolved; exact local files are reused and only missing selected files are
downloaded.

## Independent pencil-beam baseline

The optional adapter follows the DoseRAD2026 pyRadPlan proton baseline:

- pyRadPlan 0.3.5;
- Generic proton machine and HongPB engine;
- single-beamlet steering information reconstructed from the DoseRAD plan;
- machine SAD and the plan ray target as the beamlet isocentre;
- air-offset correction enabled;
- 25 mm geometric lateral cutoff;
- CT-native dose grid;
- the dataset HU-to-density lookup table from `beam_params.json`.

The requested DoseRAD energy is snapped to the nearest energy in the Generic
machine model. Both requested and matched energies and their difference are
recorded. This is a known model mismatch, not hidden or silently corrected.

The HU-to-density LUT must come from the DoseRAD `beam_params.json` file. The
Geant4 material JSON used by SynthQA for SPR is not a substitute for this LUT.

## Reconstruction comparison

For each selected beamlet and perturbation model, the runner calculates:

1. MC reference profile on the original CT (`D_MC,CT`), sampled from the
   supplied DoseRAD beamlet dose volume along the SynthQA ray;
2. HongPB dose on CT (`D_PB,CT`);
3. HongPB dose on the perturbed sCT (`D_PB,sCT`);
4. WEPL-remapped reconstruction from the MC reference profile:
   `D_WEPL,sCT(z) = D_MC,CT(z + ΔWEPL(z))`.

A single least-squares scale factor is fitted between the CT HongPB and MC
reference profiles in the region above 10% of the MC profile maximum. That
same factor is applied unchanged to the sCT HongPB profile. No separate sCT
renormalization is allowed, because it would conceal perturbation-induced dose
changes.

The primary response comparison is:

`ΔD_PB(z) = scale × [D_PB,sCT(z) − D_PB,CT(z)]`

versus

`ΔD_WEPL(z) = D_WEPL,sCT(z) − D_MC,CT(z)`.

The runner reports baseline PB-versus-MC discrepancy separately from the
perturbation-response discrepancy. It also compares PB and WEPL-derived R80
shifts, and records the requested/matched beam energies.

## Interpretation boundaries

- HongPB-versus-MC baseline discrepancy is not an error of SynthQA; it is the
  intrinsic difference between the analytical PB model and the MC reference.
- The response comparison is designed to isolate the additional change caused
  by CT-to-sCT perturbation.
- The current WEPL reconstruction is a 1-D central-ray dose-profile
  reconstruction. It is not a 3-D volumetric dose reconstruction.
- DoseRAD supplies per-beamlet dose distributions but this workflow does not
  have clinical monitor-unit/fluence weights. Do not sum beamlets and call the
  result a clinical plan dose.
- The single scalar CT PB-to-MC normalization is a comparison convention. It
  must be reported and applied identically to CT and sCT PB profiles.
- The benchmark does not alter the DoseRAD Geant4 project and does not run C++.

## Install

```powershell
pip install -e ".[pencilbeam]"
```

The extra pins pyRadPlan 0.3.5 to match the DoseRAD2026 baseline implementation.

## Run

Supply the path to the DoseRAD dataset-level `beam_params.json` file:

```powershell
$common = @(
  "--cache-dir", "data/cache/huggingface",
  "--patient-id", "1THB143",
  "--sampling", "balanced120",
  "--beam-params", "K:/doserad2026/beam_params.json",
  "--output-dir", "outputs/pencilbeam"
)

python scripts/run_pencilbeam_comparison.py @common --model A
python scripts/run_pencilbeam_comparison.py @common --model B
python scripts/run_pencilbeam_comparison.py @common --model C
```

For an initial software smoke test, add `--max-beamlets 2`. This only tests
execution and is not a representative scientific sample. Omit it for the full
balanced 120-beamlet benchmark. Add `--offline` to fail if any selected MC dose
file is absent from the local cache rather than downloading it.

## Outputs

For each model, the script writes one beamlet-level CSV and one JSON metadata
file. Important columns include:

- baseline PB-versus-MC MAE and NRMSE;
- CT PB-to-MC scale factor;
- requested and matched machine energy;
- MC/WEPL reconstructed range shift;
- PB CT-to-sCT range shift;
- range-shift difference;
- dose-response MAE, NRMSE and correlation;
- number of valid profile samples and runtime.

## Next step after the benchmark

Inspect energy snapping and baseline PB-versus-MC discrepancies first. If the
PB baseline is sufficiently interpretable, aggregate the 120 beamlet-level
response metrics across directions and energy bands. Do not extend to a
fluence-weighted 3-D plan dose unless valid beamlet weights and a transverse
WEPL/lateral-kernel reconstruction are explicitly available.
