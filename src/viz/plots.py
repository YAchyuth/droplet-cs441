"""Summary plots (histograms, bar counts). Styling shared across phases.

    counts │  ▇
           │  ▇ ▇          every plot: axis labels, units (degrees / px), a title,
           │▇ ▇ ▇ ▇ ▁      colours from src.viz (SERIES, INK, GRID)
           └──────────── θ (degrees)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import viz


def style_axes(ax: plt.Axes) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(viz.INK_MUTED)
    ax.tick_params(colors=viz.INK_MUTED, labelsize=8)
    ax.grid(axis="y", color=viz.GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _hist_by_family(ax: plt.Axes, df: pd.DataFrame, col: str, bins: np.ndarray, families: list[str]) -> None:
    for i, fam in enumerate(families):
        v = df.loc[df.family == fam, col].dropna()
        ax.hist(v, bins=bins, color=viz.SERIES[i], alpha=0.75, label=f"{fam} (n={len(v)})",
                edgecolor="white", linewidth=0.5)
    ax.legend(fontsize=8, frameon=False)
    style_axes(ax)


def d0_dataset_stats(df: pd.DataFrame, fig_path: Path | str) -> Path:
    """2×3 panel of D0 audit statistics. ``df`` is the p1 audit table."""
    families = sorted(df.family.unique(), key=lambda f: f != "plain")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))

    ax = axes[0, 0]
    counts = df.groupby(["src_split", "family"]).size().unstack(fill_value=0).reindex(columns=families)
    x = np.arange(len(counts.index))
    w = 0.8 / len(families)
    for i, fam in enumerate(families):
        bars = ax.bar(x + i * w, counts[fam], w * 0.92, color=viz.SERIES[i], label=fam)
        ax.bar_label(bars, fontsize=8, color=viz.INK)
    ax.set_xticks(x + w * (len(families) - 1) / 2, counts.index)
    ax.set_ylabel("images")
    ax.set_title("Images per source folder and family")
    ax.legend(fontsize=8, frameon=False)
    style_axes(ax)

    ax = axes[0, 1]
    res = df.groupby(["H", "W"]).size()
    ax.bar([f"{h}×{w}" for h, w in res.index], res.values, color=viz.SERIES[0], width=0.5)
    ax.set_ylabel("images")
    ax.set_xlabel("resolution H×W (px)")
    ax.set_title("Image resolution")
    style_axes(ax)

    ax = axes[0, 2]
    _hist_by_family(ax, df, "n_components", np.arange(0.5, df.n_components.max() + 1.5), families)
    ax.set_xlabel("mask components per image (≥ min_component_px)")
    ax.set_ylabel("images")
    ax.set_title("Drops per image")

    ax = axes[1, 0]
    _hist_by_family(ax, df, "fill", np.linspace(0.5, 1.0, 51), families)
    ax.axvline(np.pi / 4, color=viz.INK_MUTED, ls="--", lw=1)
    ax.text(np.pi / 4, ax.get_ylim()[1] * 0.95, " π/4 (half-disc)", fontsize=8, color=viz.INK_MUTED, va="top")
    ax.axvline(1.0, color=viz.INK, ls=":", lw=1)
    ax.text(0.995, ax.get_ylim()[1] * 0.75, "box →", fontsize=8, color=viz.INK, ha="right")
    ax.set_xlabel("area / bbox area of largest component")
    ax.set_ylabel("images")
    ax.set_title("Silhouette vs ROI box test")

    ax = axes[1, 1]
    _hist_by_family(ax, df, "base_ratio", np.linspace(0, 1.0, 41), families)
    ax.set_xlabel("lowest-row width / bbox width (small = θ > 90° OR tilted base)")
    ax.set_ylabel("images")
    ax.set_title("Base width ratio (not a θ proxy: tilt-confounded)")

    ax = axes[1, 2]
    _hist_by_family(ax, df, "area_frac_pct", np.linspace(0, df.area_frac_pct.quantile(0.995), 41), families)
    ax.set_xlabel("mask area (% of image)")
    ax.set_ylabel("images")
    ax.set_title("Droplet size")

    fig.suptitle(f"D0 audit (n={len(df)} images). θ histograms pending mask-fit GT", fontsize=13, color=viz.INK)
    fig.tight_layout()
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=viz.DPI)
    plt.close(fig)
    return fig_path
