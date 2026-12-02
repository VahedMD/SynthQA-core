
from huggingface_hub import HfApi

REPO_ID = "LMUK-RADONC-PHYS-RES/DoseRAD2026"

api = HfApi()

files = api.list_repo_files(
    repo_id=REPO_ID,
    repo_type="dataset",
)

print(f"Repository: {REPO_ID}")
print(f"Total files: {len(files)}")

for path in files:
    if path.lower().endswith((".mha", ".json")):
        print(path)
