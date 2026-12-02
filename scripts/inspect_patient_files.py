
from huggingface_hub import HfApi

REPO_ID = "LMUK-RADONC-PHYS-RES/DoseRAD2026"
PATIENT_ID = "1ABB006"

api = HfApi()

files = api.list_repo_files(
    repo_id=REPO_ID,
    repo_type="dataset",
)

for modality in ("proton", "photon"):
    prefix = f"{modality}/training/{PATIENT_ID}/"

    print(f"\n{'=' * 70}")
    print(f"{modality.upper()} / {PATIENT_ID}")
    print("=" * 70)

    patient_files = [
        path for path in files
        if path.startswith(prefix)
    ]

    for path in patient_files:
        print(path)

    print(f"\nTotal files: {len(patient_files)}")

    print("\nImage files:")
    for path in patient_files:
        if path.lower().endswith((".mha", ".nii.gz", ".nii")):
            if "/dose/" not in path.lower():
                print(path)

    print("\nPlan files:")
    for path in patient_files:
        if path.lower().endswith(".json"):
            print(path)
