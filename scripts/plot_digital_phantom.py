#!/usr/bin/env python3
"""Visualize the digital phantom and Bragg-peak depth-dose profiles.

Top row: phantom geometry and ray paths.
Bottom row: depth-dose (Bragg peak) profiles for a ray through the bone
slab and a ray through water only, reference vs Model B.

Example:
  PYTHONPATH=src python scripts/plot_digital_phantom.py \\
      --output phantom_overview.png
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from eval_digital_phantom_axis import (
    create_analytical_dose,
    create_synthetic_ct,
    create_synthetic_sct,
    _hu_to_density,
)


def _r80(profile: np.ndarray, z_mm: np.ndarray) -> float:
    peak = profile.max()
    thr = 0.8 * peak
    idx = int(np.argmax(profile))
    for i in range(idx, len(profile) - 1):
        if profile[i] >= thr and profile[i + 1] < thr:
            frac = (thr - profile[i]) / (profile[i + 1] - profile[i])
            return float(z_mm[i] + frac * (z_mm[i + 1] - z_mm[i]))
    return float("nan")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("phantom_overview.png"))
    args = parser.parse_args()

    ct_ref = create_synthetic_ct()
    ct_sct = create_synthetic_sct(ct_ref, 200.0)
    spacing_z = 2.0
    z_mm = (np.arange(ct_ref.shape[0]) + 0.5) * spacing_z

    spr_ref = _hu_to_density(ct_ref)
    spr_sct = _hu_to_density(ct_sct)
    dose_ref = create_analytical_dose(spr_ref, spacing_z)
    dose_sct = create_analytical_dose(spr_sct, spacing_z)
    phantom_hu = ct_ref  # for the geometry panels

    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(12, 8))

    # --- Top: geometry ---
    ax1 = fig.add_subplot(2, 2, 1)
    coronal = phantom_hu[:, 50, :]  # Z vs X at Y=50
    extent = [0, 200, 200, 0]
    ax1.imshow(coronal, cmap="bone", vmin=-200, vmax=1200, extent=extent, aspect="auto")
    # Slab outline: Z=80-100 mm, X=80-120 mm (indices 40-50, 40-60)
    ax1.add_patch(Rectangle((80, 80), 40, 20, linewidth=1.5,
                            edgecolor="yellow", facecolor="none"))
    ax1.axvline(100, color="red", ls="--", lw=1.2, label="Through slab")
    ax1.axvline(20, color="cyan", ls="--", lw=1.2, label="Water only")
    ax1.set_title("Phantom geometry (coronal)")
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Z — beam direction (mm)")
    ax1.legend(fontsize=8, loc="upper right")

    ax2 = fig.add_subplot(2, 2, 2)
    axial = phantom_hu[45, :, :]  # Y vs X at Z=45 (slab)
    ax2.imshow(axial, cmap="bone", vmin=-200, vmax=1200,
               extent=[0, 200, 0, 200], origin="lower", aspect="auto")
    ax2.add_patch(Rectangle((80, 60), 40, 80, linewidth=1.5,
                            edgecolor="yellow", facecolor="none"))
    ax2.plot(100, 100, "ro", ms=6, label="Through slab")
    ax2.plot(20, 20, "co", ms=6, label="Water only")
    ax2.set_title("Axial slice at slab (Z = 90 mm)")
    ax2.set_xlabel("X (mm)")
    ax2.set_ylabel("Y (mm)")
    ax2.legend(fontsize=8)

    # --- Bottom: Bragg peak profiles ---
    # Through slab: X=50, Y=50 (physical 100 mm)
    # Water only: X=10, Y=10 (physical 20 mm)
    profiles = [
        (fig.add_subplot(2, 2, 3), 50, 50, "(a) Ray through bone slab"),
        (fig.add_subplot(2, 2, 4), 10, 10, "(b) Ray through water only"),
    ]
    for ax, ix, iy, title in profiles:
        ref = dose_ref[:, iy, ix]
        sct = dose_sct[:, iy, ix]
        ax.plot(z_mm, ref, "b-", lw=2, label="Reference CT")
        ax.plot(z_mm, sct, "r--", lw=2, label="Model B")
        r80_ref = _r80(ref, z_mm)
        r80_sct = _r80(sct, z_mm)
        if np.isfinite(r80_ref) and np.isfinite(r80_sct):
            shift = r80_sct - r80_ref
            print(f"  {title}: R80_ref={r80_ref:.2f}  R80_sct={r80_sct:.2f}  "
                  f"ΔR80={shift:+.2f} mm")
            ax.axvline(r80_ref, color="b", ls=":", alpha=0.5)
            ax.axvline(r80_sct, color="r", ls=":", alpha=0.5)
            y_ann = 0.55 * ref.max()
            ax.annotate(
                "", xy=(r80_sct, y_ann), xytext=(r80_ref, y_ann),
                arrowprops=dict(arrowstyle="<->", color="k", lw=1.2),
            )
            ax.text(
                (r80_ref + r80_sct) / 2, y_ann + 0.4,
                f"ΔR80 = {shift:+.2f} mm", ha="center", fontsize=9,
            )
        ax.set_title(title)
        ax.set_xlabel("Depth Z (mm)")
        ax.set_ylabel("Dose")
        ax.grid(True, ls="--", alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("Digital bone-slab phantom — Model B", fontsize=12)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=120)
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
