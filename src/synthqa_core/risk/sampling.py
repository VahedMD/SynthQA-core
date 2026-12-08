"""Deterministic beamlet sampling designs for risk-map comparisons."""
from __future__ import annotations

from collections import Counter
from typing import Iterable

BALANCED_120_BEAMS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33)
BALANCED_120_RAYS = (0, 3, 7, 11, 14)
BALANCED_120_BEAMLETS = (0, 1)
BALANCED_120_EXPECTED_COUNT = 120


def balanced_120_keys() -> set[tuple[int, int, int]]:
    """Return the frozen 12-beam × 5-ray × 2-beamlet key set."""
    return {
        (beam, ray, beamlet)
        for beam in BALANCED_120_BEAMS
        for ray in BALANCED_120_RAYS
        for beamlet in BALANCED_120_BEAMLETS
    }


def select_balanced_120(keys: Iterable[tuple[int, int, int]]) -> set[tuple[int, int, int]]:
    """Select balanced keys and require the complete design in the source plan.

    The function rejects incomplete or unexpected selected ray/beamlet layouts
    rather than silently returning a smaller, biased subset.
    """
    available = {(int(b), int(r), int(l)) for b, r, l in keys}
    selected = balanced_120_keys()
    missing = selected - available
    if missing:
        preview = sorted(missing)[:8]
        raise ValueError(
            f"Plan is missing {len(missing)} required balanced-120 beamlets; "
            f"examples: {preview}"
        )
    return selected


def validate_balanced_120_keys(keys: Iterable[tuple[int, int, int]]) -> None:
    """Validate exact membership and the 12 × 5 × 2 sampling structure."""
    selected = {(int(b), int(r), int(l)) for b, r, l in keys}
    expected = balanced_120_keys()
    if selected != expected:
        missing = expected - selected
        extra = selected - expected
        raise ValueError(
            f"Balanced-120 selection mismatch: {len(missing)} missing, "
            f"{len(extra)} unexpected."
        )
    counts = Counter(b for b, _, _ in selected)
    if len(counts) != 12 or set(counts.values()) != {10}:
        raise ValueError("Balanced-120 design must contain 12 beams × 10 beamlets.")
