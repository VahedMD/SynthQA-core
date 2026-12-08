from pathlib import Path

import pytest

from synthqa_core.io.huggingface_manager import DoseRADManager


def _manager(tmp_path: Path) -> DoseRADManager:
    manager = object.__new__(DoseRADManager)
    manager.cache_dir = tmp_path
    manager.repo_id = "LMUK-RADONC-PHYS-RES/DoseRAD2026"
    manager.repo_type = "dataset"
    manager.revision = "test-revision"
    return manager


def test_ensure_selected_doses_uses_local_files_and_downloads_only_missing(
    tmp_path, monkeypatch
):
    manager = _manager(tmp_path)
    patient = "1THB143"
    dose_dir = tmp_path / "proton" / "training" / patient / "dose"
    dose_dir.mkdir(parents=True)

    cached_name = "Dose_B0_R0_L0.mha"
    missing_name = "Dose_B3_R7_L1.mha"
    cached_path = dose_dir / cached_name
    cached_path.write_bytes(b"cached")
    calls = []

    def fake_download(repo_path):
        calls.append(repo_path)
        path = tmp_path / repo_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"downloaded")
        return path

    monkeypatch.setattr(manager, "download_file", fake_download)
    result = manager.ensure_selected_doses(
        patient, [cached_name, missing_name], modality="proton"
    )

    assert result[cached_name] == cached_path
    assert result[missing_name] == dose_dir / missing_name
    assert calls == [
        f"proton/training/{patient}/dose/{missing_name}"
    ]


def test_ensure_selected_doses_does_not_enumerate_patient_inventory(
    tmp_path, monkeypatch
):
    manager = _manager(tmp_path)
    patient = "1ABB143"
    requested = "Dose_B33_R14_L1.mha"
    calls = []

    def fake_download(repo_path):
        calls.append(repo_path)
        path = tmp_path / repo_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"one-file-only")
        return path

    monkeypatch.setattr(manager, "download_file", fake_download)
    monkeypatch.setattr(
        manager, "get_patient_files",
        lambda *args, **kwargs: pytest.fail("must not enumerate patient inventory"),
    )

    result = manager.ensure_selected_doses(patient, [requested])

    assert list(result) == [requested]
    assert calls == [
        f"proton/training/{patient}/dose/{requested}"
    ]


def test_ensure_selected_doses_rejects_paths(tmp_path):
    manager = _manager(tmp_path)
    with pytest.raises(ValueError, match="filenames, not paths"):
        manager.ensure_selected_doses("1THB143", ["dose/Dose_B0_R0_L0.mha"])
