"""Contact sheets: grids of images with mask outlines.

    ┌─────┬─────┬─────┐
    │ img │ img │ img │   each tile: photo + red outline of the GT mask
    │ ◠── │ ◠── │ ◠── │   title: file name (+ optional note)
    ├─────┼─────┼─────┤
    │ ... │     │     │
    └─────┴─────┴─────┘
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import viz


def contact_sheet(
    images: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    titles: Sequence[str],
    fig_path: Path | str,
    *,
    ncols: int = 5,
    suptitle: str = "",
    tile_in: float = 2.6,
) -> Path:
    """Save a grid of images with their boolean masks outlined in red."""
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * tile_in, nrows * tile_in + 0.6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, img, m, t in zip(axes.flat, images, masks, titles):
        ax.imshow(img)
        if m.any():
            ax.contour(m.astype(float), levels=[0.5], colors=viz.TRUE_CONTOUR, linewidths=1.2)
        ax.set_title(t, fontsize=8, color=viz.INK)
    if suptitle:
        fig.suptitle(suptitle, fontsize=12, color=viz.INK)
    fig.tight_layout()
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=viz.DPI)
    plt.close(fig)
    return fig_path
