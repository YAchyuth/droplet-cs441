"""Figures for Phase 3 (conditioning maps and B0 renders). Image coords for display.

    conditioning_panel:
    ┌─────────┬─────────┬─────────┬─────────┬─────────┐
    │ contour │  edge   │  mask   │ reflect │ B0      │   red = true contour on every panel,
    │ + θ     │         │         │ + base  │ render  │   yellow = baseline
    └─────────┴─────────┴─────────┴─────────┴─────────┘
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import viz
from src.geometry import to_image_coords


def _overlay(ax, contour, meta, *, lw=0.8):
    H = meta["image_H"]
    c = to_image_coords(np.vstack([contour, contour[:1]]), H)
    ax.plot(c[:, 0], c[:, 1], color=viz.TRUE_CONTOUR, lw=lw)
    b = to_image_coords(np.array(meta["baseline"]), H)
    ax.plot(b[:, 0], b[:, 1], color=viz.BASELINE, lw=0.6, alpha=0.7)


def _zoom(ax, contour, meta, pad=0.35):
    H = meta["image_H"]
    c = to_image_coords(contour, H)
    lo, hi = c.min(0), c.max(0)
    span = max(hi - lo) * (1 + 2 * pad) / 2 + 10
    mid = (lo + hi) / 2 + np.array([0, 0.15 * span])  # leave room for the reflection
    ax.set_xlim(mid[0] - span, mid[0] + span)
    ax.set_ylim(mid[1] + span, mid[1] - span)


def conditioning_panel(contour, meta, maps, render, fig_path: Path | str) -> Path:
    panels = [("edge map", maps.edge), ("filled mask", maps.mask),
              ("reflection + baseline", np.clip(maps.reflection + maps.baseline, 0, 1))]
    n = 2 + len(panels) - (render is None)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.4))
    ax = axes[0]
    ax.imshow(np.zeros_like(maps.mask), cmap="gray", vmin=0, vmax=1)
    _overlay(ax, contour, meta, lw=1.2)
    ax.set_title(f"contour  θ_L {meta['theta_L']:.1f}°  θ_R {meta['theta_R']:.1f}°", fontsize=9)
    for ax, (t, m) in zip(axes[1:], panels):
        ax.imshow(m, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        _overlay(ax, contour, meta, lw=0.5)
        ax.set_title(t, fontsize=9)
    if render is not None:
        axes[-1].imshow(render, interpolation="nearest")
        _overlay(axes[-1], contour, meta, lw=0.5)
        axes[-1].set_title("B0 classic render", fontsize=9)
    for ax in axes:
        _zoom(ax, contour, meta)
        ax.set_xlabel("x (px)", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("y (px, image coords)", fontsize=8)
    fig.suptitle(f"{meta['sample_id']} ({meta['family']}, α {meta['tilt_deg']:+.1f}°): conditioning maps, "
                 "red = true contour", fontsize=11)
    fig.tight_layout()
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=viz.DPI)
    plt.close(fig)
    return fig_path
