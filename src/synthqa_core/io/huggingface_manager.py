
from pathlib import Path
from typing import Iterable

from huggingface_hub import HfApi, hf_hub_download


DEFAULT_REPO_ID = "LMUK-RADONC-PHYS-RES/DoseRAD2026"


class DoseRADManager:
    """
    Selective access to the public DoseRAD2026 dataset.

    Supports:
        - Repository inventory
        - Patient-level file discovery
        - Selective image/plan downloading
        - Selected beamlet downloading
        - Complete patient downloading
        - Persistent local caching
    """

    def __init__(
        self,
        cache_dir: str | Path = "data/cache/huggingface",
        repo_id: str = DEFAULT_REPO_ID,
        revision: str = "main",
    ):
        self.repo_id = repo_id
        self.repo_type = "dataset"
        self.cache_dir = Path(cache_dir)

        self.cache_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.api = HfApi()

        info = self.api.repo_info(
            repo_id=self.repo_id,
            repo_type=self.repo_type,
            revision=revision,
        )

        self.revision = info.sha

    def list_files(self, refresh: bool = False) -> list[str]:
        """
        Retrieve repository file inventory.

        Inventory is cached locally and reused.
        """
        manifest_path = (
            self.cache_dir / "repository_files.txt"
        )

        if manifest_path.exists() and not refresh:
            return manifest_path.read_text(
                encoding="utf-8"
            ).splitlines()

        files = self.api.list_repo_files(
            repo_id=self.repo_id,
            repo_type=self.repo_type,
            revision=self.revision,
        )

        manifest_path.write_text(
            "\n".join(files),
            encoding="utf-8",
        )

        return files

    def get_patient_files(
        self,
        patient_id: str,
        modality: str = "proton",
    ) -> list[str]:

        if modality not in ("proton", "photon"):
            raise ValueError(
                "modality must be proton or photon"
            )

        prefix = (
            f"{modality}/training/{patient_id}/"
        )

        return [
            path
            for path in self.list_files()
            if path.startswith(prefix)
        ]

    def download_file(self, repo_path: str) -> Path:
        """
        Download one repository file.
        """
        return Path(
            hf_hub_download(
                repo_id=self.repo_id,
                repo_type=self.repo_type,
                filename=repo_path,
                revision=self.revision,
                local_dir=self.cache_dir,
            )
        )

    def download_patient_imaging(
        self,
        patient_id: str,
        modality: str = "proton",
    ) -> dict[str, Path]:

        prefix = (
            f"{modality}/training/{patient_id}/"
        )

        files = self.get_patient_files(
            patient_id,
            modality,
        )

        required = {
            "ct": f"{prefix}image/ct.mha",
            "mr": f"{prefix}image/mr.mha",
            "plan": f"{prefix}{patient_id}.json",
        }

        available = set(files)

        missing = [
            name
            for name, path in required.items()
            if path not in available
        ]

        if missing:
            raise FileNotFoundError(
                f"Missing patient files: {missing}"
            )

        return {
            name: self.download_file(path)
            for name, path in required.items()
        }

    def ensure_selected_doses(
        self,
        patient_id: str,
        dose_files: Iterable[str],
        modality: str = "proton",
    ) -> dict[str, Path]:
        """Return exactly the requested dose files, downloading only cache misses.

        Unlike :meth:`download_selected_doses`, this method does not enumerate
        the repository's complete patient inventory. Each requested filename is
        checked at its expected local cache path first; only absent files are
        fetched from the corresponding Hugging Face repository path.
        """
        if modality not in ("proton", "photon"):
            raise ValueError("modality must be proton or photon")

        prefix = f"{modality}/training/{patient_id}/dose/"
        results: dict[str, Path] = {}
        seen: set[str] = set()

        for filename in dose_files:
            if not isinstance(filename, str) or not filename:
                raise ValueError("Dose filenames must be non-empty strings.")
            if filename in seen:
                continue
            if "/" in filename or "\\" in filename:
                raise ValueError("Provide dose filenames, not paths.")
            seen.add(filename)

            repo_path = prefix + filename
            local_path = self.cache_dir / repo_path
            if local_path.is_file():
                results[filename] = local_path
                continue

            downloaded_path = self.download_file(repo_path)
            downloaded_path = Path(downloaded_path)
            if not downloaded_path.is_file():
                raise FileNotFoundError(
                    f"Hugging Face download did not produce the requested file: {repo_path}"
                )
            results[filename] = downloaded_path

        return results

    def download_selected_doses(
        self,
        patient_id: str,
        dose_files: Iterable[str],
        modality: str = "proton",
    ) -> dict[str, Path]:

        prefix = (
            f"{modality}/training/{patient_id}/dose/"
        )

        available = set(
            self.get_patient_files(
                patient_id,
                modality,
            )
        )

        results = {}

        for filename in dose_files:
            if "/" in filename or "\\" in filename:
                raise ValueError(
                    "Provide dose filenames, not paths."
                )

            repo_path = prefix + filename

            if repo_path not in available:
                raise FileNotFoundError(repo_path)

            results[filename] = self.download_file(
                repo_path
            )

        return results

    def download_complete_patient(
        self,
        patient_id: str,
        modality: str = "proton",
    ) -> dict[str, Path]:

        files = self.get_patient_files(
            patient_id,
            modality,
        )

        return {
            path: self.download_file(path)
            for path in files
        }
