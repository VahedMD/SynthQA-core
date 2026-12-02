"""Plot along-ray risk profiles.

Requires matplotlib. The function is intentionally dependency-light so it
can be called from scripts or notebooks.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from synthqa_core.risk.wepl_dose_gradient import RiskProfile


def plot_risk_profile(
    profile: RiskProfile,
    output: str | Path | None = None,
    title: str | None = None,
):
    """Plot dose, |ΔWEPL|, |gradient| and risk along the ray.

    Parameters
    ----------
    profile:
        RiskProfile from compute_risk_profile.
    output:
        If given, the figure is saved to this path (PNG recommended).
        If None, the figure is returned and not closed.
    title:
        Optional figure title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    path = profile.path_mm
    fig, axes = plt.subplots(4, 1, figsize=(8, 8), sharex=True)

    axes[0].plot(path, profile.dose, color="C0")
    axes[0].set_ylabel("Dose")
    axes[0].set_title(title or "Risk profile")

    axes[1].plot(path, np.abs(profile.cumulative_delta_wepl_mm), color="C1")
    axes[1].set_ylabel("|ΔWEPL| (mm)")

    axes[2].plot(path, np.abs(profile.dose_gradient), color="C2")
    axes[2].set_ylabel("|∂D/∂s|")

    axes[3].plot(path, profile.risk, color="C3")
    axes[3].set_ylabel("Risk")
    axes[3].set_xlabel("Path (mm)")

    # Mark the risk peak if finite.
    if np.isfinite(profile.argmax_path_mm):
        for ax in axes:
            ax.axvline(profile.argmax_path_mm, color="k", ls="--", lw=0.8, alpha=0.6)

    fig.tight_layout()
    if output is not None:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=120)
        plt.close(fig)
    return fig
