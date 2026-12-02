
import csv
from pathlib import Path
from collections import defaultdict

from synthqa_core.io.huggingface_manager import DoseRADManager


def build_doserad_manifest(
    manager: DoseRADManager,
    modality: str = "proton",
    output_path: str | Path | None = None,
) -> list[dict]:

    if modality not in ("proton", "photon"):
        raise ValueError("Invalid modality")

    files = manager.list_files()

    patients = defaultdict(
        lambda: {
            "patient_id": None,
            "modality": modality,
            "ct_path": None,
            "mr_path": None,
            "plan_path": None,
            "dose_files": [],
            "dose_count": 0,
        }
    )

    prefix = f"{modality}/training/"

    for repo_path in files:

        if not repo_path.startswith(prefix):
            continue

        relative = repo_path[len(prefix):]
        parts = relative.split("/")

        if len(parts) < 2:
            continue

        patient_id = parts[0]
        record = patients[patient_id]

        record["patient_id"] = patient_id

        filename = parts[-1]

        if filename == "ct.mha":
            record["ct_path"] = repo_path

        elif filename == "mr.mha":
            record["mr_path"] = repo_path

        elif filename == f"{patient_id}.json":
            record["plan_path"] = repo_path

        elif "dose" in parts and filename.endswith(".mha"):
            record["dose_files"].append(repo_path)
            record["dose_count"] += 1

    records = []

    for patient_id in sorted(patients):

        record = patients[patient_id]

        record["dose_files"].sort()

        record["has_ct"] = record["ct_path"] is not None
        record["has_mr"] = record["mr_path"] is not None
        record["has_plan"] = record["plan_path"] is not None

        record["complete"] = all([
            record["has_ct"],
            record["has_mr"],
            record["has_plan"],
            record["dose_count"] > 0,
        ])

        records.append(record)

    if output_path is not None:

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fields = [
            "patient_id",
            "modality",
            "ct_path",
            "mr_path",
            "plan_path",
            "dose_count",
            "has_ct",
            "has_mr",
            "has_plan",
            "complete",
        ]

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fields,
            )

            writer.writeheader()

            for record in records:
                writer.writerow({
                    key: record[key]
                    for key in fields
                })

    return records
