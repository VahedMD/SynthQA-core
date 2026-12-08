# Supplied reference and manifest files

- `manifests/doserad2026_proton_patients.csv` and
  `manifests/doserad2026_photon_patients.csv` are the inventory manifests
  supplied alongside this project.
- `reference/doserad2026_geant4_materials.json` is the HU-dependent material
  reference used by the risk runner's default materials path.
- `supplied_reference/doserad2026_spr_150MeV.json` is preserved as supplied,
  but its `water_dedx_mev_per_mm` and material `dedx_mev_per_mm` values are
  zero and its only entry is labelled `example`. It is a placeholder/example,
  not a usable Geant4 SPR reference. Do not use it for physics calculations.

The patient CT, plan and dose cache is not included in these archives. It must
remain in the local `data/cache/huggingface` directory (or be passed through
`--cache-dir`).
