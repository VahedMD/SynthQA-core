
from pathlib import Path

from synthqa_core.io.huggingface_manager import DoseRADManager
from synthqa_core.io.dataset_manifest import build_doserad_manifest


ROOT = Path(__file__).resolve().parents[1]

manager = DoseRADManager(
    cache_dir=ROOT / "data/cache/huggingface"
)

for modality in ("proton", "photon"):

    output = (
        ROOT
        / "data/manifests"
        / f"doserad2026_{modality}_patients.csv"
    )

    records = build_doserad_manifest(
        manager=manager,
        modality=modality,
        output_path=output,
    )

    complete = sum(
        record["complete"]
        for record in records
    )

    print(f"\n{modality.upper()}")
    print(f"Patients: {len(records)}")
    print(f"Complete patients: {complete}")
    print(f"Manifest: {output}")
