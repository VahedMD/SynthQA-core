#!/usr/bin/env python3
"""Compare a balanced 120-beamlet risk map with its 1080-beamlet reference."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from synthqa_core.risk.sampling import validate_balanced_120_keys


KEY_FIELDS = ("beam", "ray", "beamlet")
PAIRED_FIELDS = (
    "energy_mev",
    "risk_max",
    "max_abs_delta_wepl_mm",
    "max_abs_dose_gradient",
    "risk_argmax_path_mm",
    "delta_wepl_at_risk_max_mm",
    "dose_gradient_at_risk_max",
    "SPR_ref_R80",
    "delta_r_first_order_raw_mm",
    "delta_r_first_order_valid_mm",
    "delta_r_finite_map_mm",
    "r80_ref_mm",
)


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _key(row: dict) -> tuple[int, int, int]:
    return tuple(int(row[name]) for name in KEY_FIELDS)


def _float(row: dict, field: str) -> float:
    try:
        value = float(row.get(field, "nan"))
    except (TypeError, ValueError):
        return float("nan")
    return value


def _distribution(values: np.ndarray) -> dict:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return {"n": 0}
    return {
        "n": int(finite.size),
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "p90": float(np.quantile(finite, 0.90)),
        "p95": float(np.quantile(finite, 0.95)),
        "p99": float(np.quantile(finite, 0.99)),
        "max": float(np.max(finite)),
    }


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    if np.count_nonzero(valid) < 2:
        return float("nan")
    x, y = a[valid], b[valid]
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _load_sparse(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {
            name: np.array(data[name])
            for name in (
                "shape_zyx", "flat_indices", "risk_max", "risk_mean",
                "n_contributors", "origin_xyz", "spacing_xyz", "direction",
                "patient_id", "model",
            )
        }


def _max_position_mm(sparse: dict) -> np.ndarray:
    idx = int(np.nanargmax(sparse["risk_max"]))
    flat = int(sparse["flat_indices"][idx])
    zyx = np.unravel_index(flat, tuple(int(v) for v in sparse["shape_zyx"]))
    xyz = np.asarray([zyx[2], zyx[1], zyx[0]], dtype=np.float64)
    direction = np.asarray(sparse["direction"], dtype=np.float64).reshape(3, 3)
    return (
        np.asarray(sparse["origin_xyz"], dtype=np.float64)
        + direction @ (xyz * np.asarray(sparse["spacing_xyz"], dtype=np.float64))
    )


def _map_metrics(full: dict, sample: dict) -> dict:
    if tuple(full["shape_zyx"]) != tuple(sample["shape_zyx"]):
        raise ValueError("Full and sampled risk maps have different CT shapes.")
    for field in ("origin_xyz", "spacing_xyz", "direction"):
        if not np.allclose(full[field], sample[field], rtol=0, atol=1e-8):
            raise ValueError(f"Full and sampled map geometry mismatch: {field}")

    fi = np.asarray(full["flat_indices"], dtype=np.int64)
    si = np.asarray(sample["flat_indices"], dtype=np.int64)
    if fi.size == 0 or si.size == 0:
        raise ValueError("Both risk maps must contain at least one mapped voxel.")
    fmax = np.asarray(full["risk_max"], dtype=np.float64)
    smax = np.asarray(sample["risk_max"], dtype=np.float64)
    fmean = np.asarray(full["risk_mean"], dtype=np.float64)
    smean = np.asarray(sample["risk_mean"], dtype=np.float64)
    full_lookup = {int(k): i for i, k in enumerate(fi)}
    sample_lookup = {int(k): i for i, k in enumerate(si)}
    common = sorted(set(full_lookup) & set(sample_lookup))
    full_only = len(set(fi) - set(si))
    sample_only = len(set(si) - set(fi))
    if sample_only:
        raise ValueError(
            f"Sampled map contains {sample_only} voxels absent from the full reference."
        )
    fcommon = np.asarray([fmax[full_lookup[k]] for k in common])
    scommon = np.asarray([smax[sample_lookup[k]] for k in common])
    fmcommon = np.asarray([fmean[full_lookup[k]] for k in common])
    smcommon = np.asarray([smean[sample_lookup[k]] for k in common])

    tails = {}
    for label, fraction in (("top_5pct", 0.05), ("top_1pct", 0.01)):
        k = max(1, int(math.ceil(len(fmax) * fraction)))
        top_indices = np.argpartition(fmax, len(fmax) - k)[-k:]
        top_voxels = set(int(fi[i]) for i in top_indices)
        captured = len(top_voxels & set(sample_lookup))
        tails[label] = {
            "reference_voxels": int(k),
            "captured_voxels": int(captured),
            "capture_fraction": float(captured / k),
        }

    fmax_idx = int(np.nanargmax(fmax))
    smax_idx = int(np.nanargmax(smax))
    fpos = _max_position_mm(full)
    spos = _max_position_mm(sample)
    return {
        "n_reference_voxels": int(len(fi)),
        "n_sampled_voxels": int(len(si)),
        "spatial_coverage_fraction": float(len(common) / len(fi)) if len(fi) else float("nan"),
        "reference_only_voxels": int(full_only),
        "sample_only_voxels": int(sample_only),
        "n_common_voxels": int(len(common)),
        "risk_max_correlation_common_voxels": _corr(fcommon, scommon),
        "risk_mean_correlation_common_voxels": _corr(fmcommon, smcommon),
        "risk_max_identical_fraction_common_voxels": (
            float(np.mean(np.isclose(fcommon, scommon, rtol=0, atol=1e-12)))
            if len(common) else float("nan")
        ),
        "reference_risk_max_higher_fraction_common_voxels": (
            float(np.mean(fcommon > scommon + 1e-12))
            if len(common) else float("nan")
        ),
        "sampled_risk_max_higher_fraction_common_voxels": (
            float(np.mean(scommon > fcommon + 1e-12))
            if len(common) else float("nan")
        ),
        "reference_max_risk": float(fmax[fmax_idx]),
        "sampled_max_risk": float(smax[smax_idx]),
        "reference_max_position_xyz_mm": fpos.tolist(),
        "sampled_max_position_xyz_mm": spos.tolist(),
        "max_location_distance_mm": float(np.linalg.norm(fpos - spos)),
        "high_risk_capture": tails,
    }


def compare(full_rows: list[dict], sample_rows: list[dict], full_map: dict, sample_map: dict) -> dict:
    full_by_key = {_key(row): row for row in full_rows}
    sample_by_key = {_key(row): row for row in sample_rows}
    if len(full_by_key) != len(full_rows) or len(sample_by_key) != len(sample_rows):
        raise ValueError("Duplicate beam/ray/beamlet keys in one of the CSV files.")
    if len(full_by_key) != 1080:
        raise ValueError(f"Full reference must contain 1080 unique beamlets; found {len(full_by_key)}.")
    validate_balanced_120_keys(sample_by_key)
    full_patients = {str(row.get("patient_id", "")) for row in full_rows}
    sample_patients = {str(row.get("patient_id", "")) for row in sample_rows}
    full_models = {str(row.get("model", "")) for row in full_rows}
    sample_models = {str(row.get("model", "")) for row in sample_rows}
    if len(full_patients) != 1 or full_patients != sample_patients:
        raise ValueError("Full and sampled CSVs must refer to the same single patient.")
    if len(full_models) != 1 or full_models != sample_models:
        raise ValueError("Full and sampled CSVs must refer to the same single model.")
    map_patient = str(np.asarray(full_map["patient_id"]).item())
    sample_map_patient = str(np.asarray(sample_map["patient_id"]).item())
    map_model = str(np.asarray(full_map["model"]).item())
    sample_map_model = str(np.asarray(sample_map["model"]).item())
    if map_patient != next(iter(full_patients)) or sample_map_patient != map_patient:
        raise ValueError("Risk-map patient metadata do not match the ray-level CSVs.")
    if map_model != next(iter(full_models)) or sample_map_model != map_model:
        raise ValueError("Risk-map model metadata do not match the ray-level CSVs.")
    missing_from_full = set(sample_by_key) - set(full_by_key)
    if missing_from_full:
        raise ValueError(f"{len(missing_from_full)} sampled beamlets are absent from full reference.")

    paired = {}
    for field in PAIRED_FIELDS:
        differences = []
        both_finite = 0
        both_nonfinite = 0
        one_finite = 0
        for key, srow in sample_by_key.items():
            a = _float(srow, field)
            b = _float(full_by_key[key], field)
            if np.isfinite(a) and np.isfinite(b):
                differences.append(abs(a - b))
                both_finite += 1
            elif not np.isfinite(a) and not np.isfinite(b):
                both_nonfinite += 1
            else:
                differences.append(float("inf"))
                one_finite += 1
        arr = np.asarray(differences, dtype=np.float64)
        paired[field] = {
            "n_both_finite": both_finite,
            "n_both_nonfinite": both_nonfinite,
            "n_one_finite": one_finite,
            "max_abs_difference": float(np.max(arr)) if arr.size else 0.0,
            "n_exact_matches": int(np.count_nonzero(arr == 0.0)),
        }

    return {
        "sampling_design": {
            "beams": [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33],
            "rays_per_beam": [0, 3, 7, 11, 14],
            "beamlets_per_ray": [0, 1],
            "n_selected": len(sample_by_key),
            "n_full_reference_records": len(full_by_key),
            "sample_is_subset_of_full": True,
        },
        "ray_risk_distribution": {
            "full_1080": _distribution(np.asarray([_float(r, "risk_max") for r in full_rows])),
            "balanced_120": _distribution(np.asarray([_float(r, "risk_max") for r in sample_rows])),
        },
        "paired_beamlet_agreement": paired,
        "validity_category_agreement": {
            "n_compared": len(sample_by_key),
            "n_equal": sum(
                str(sample_by_key[key].get("first_order_validity_category", ""))
                == str(full_by_key[key].get("first_order_validity_category", ""))
                for key in sample_by_key
            ),
        },
        "spatial_map_comparison": _map_metrics(full_map, sample_map),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-ray-csv", type=Path, required=True)
    parser.add_argument("--sampled-ray-csv", type=Path, required=True)
    parser.add_argument("--full-map", type=Path, required=True)
    parser.add_argument("--sampled-map", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    result = compare(
        _read_csv(args.full_ray_csv),
        _read_csv(args.sampled_ray_csv),
        _load_sparse(args.full_map),
        _load_sparse(args.sampled_map),
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Sampling comparison written: {args.output_json}")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
