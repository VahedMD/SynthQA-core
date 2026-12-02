
from pathlib import Path
import json

from synthqa_core.io.huggingface_manager import DoseRADManager
from synthqa_core.io.image_loader import load_image


ROOT = Path(__file__).resolve().parents[1]

manager = DoseRADManager(
    cache_dir=ROOT / "data/cache/huggingface"
)

patient_id = "1ABB006"

files = manager.download_patient_imaging(
    patient_id=patient_id,
    modality="proton",
)

print("\nDownloaded files:")

for name, path in files.items():
    print(f"{name}: {path}")

print("\nCT metadata:")

ct = load_image(files["ct"])

for key, value in ct.items():
    if key != "array":
        print(f"{key}: {value}")

print("\nMRI metadata:")

mr = load_image(files["mr"])

for key, value in mr.items():
    if key != "array":
        print(f"{key}: {value}")

print("\nPlan JSON:")

with open(files["plan"], encoding="utf-8") as f:
    plan = json.load(f)

print(json.dumps(plan, indent=2)[:12000])
