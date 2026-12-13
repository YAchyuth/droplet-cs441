r"""Mask audit: is a mask a droplet silhouette or a rectangular ROI box?

For each connected component we compare its area to its bounding box::

    silhouette (sessile cap)          ROI box
    ┌──────────────┐                  ┌──────────────┐
    │   .-''''-.   │ ← bbox           │██████████████│
    │ .'████████'. │                  │██████████████│
    │/████████████\│                  │██████████████│
    └──────────────┘                  └──────────────┘
    fill = area / bbox_area           fill ≈ 1
    θ=90° half-disc:  fill = π/4 ≈ 0.785
    θ→0 thin cap:     fill → 2/3  (parabolic segment)
    θ→180° sphere:    fill → π/4

    base_ratio = width of the lowest mask row / bbox width
        ≈ sin θ for θ > 90° (base narrower than the drop)
        ≈ 1     for θ ≤ 90°, and for a box
        CAVEAT: a tilted baseline also shrinks the lowest row, so on real
        images this is a tilt/obtuseness flag, not an angle estimate.

A component touching the image border is a truncated drop: at least one
contact point is missing, so it cannot give both θ_L and θ_R.

Also reports `gray_frac`: share of mask pixels in the ambiguous JPEG band
(lo, hi) — how much compression ringing the threshold has to resolve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class ComponentStats:
    area: int
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1), inclusive, image coords
    fill: float
    base_ratio: float
    touches_border: bool


@dataclass(frozen=True)
class MaskStats:
    area_frac: float
    n_components: int
    n_complete: int  # components not touching the image border
    largest: ComponentStats | None
    gray_frac: float
    kind: str  # "silhouette" | "box" | "empty"


def component_stats(comp: np.ndarray) -> ComponentStats:
    """Shape statistics of one boolean component (image coords, y down)."""
    ys, xs = np.nonzero(comp)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = x1 - x0 + 1, y1 - y0 + 1
    area = int(comp.sum())
    base_w = int(comp[y1].sum())
    H, W = comp.shape
    border = bool(x0 == 0 or y0 == 0 or x1 == W - 1 or y1 == H - 1)
    return ComponentStats(area, (int(x0), int(y0), int(x1), int(y1)), area / (w * h), base_w / w, border)


def mask_stats(
    gray: np.ndarray,
    *,
    threshold: int,
    min_component_px: int,
    box_fill: float,
    gray_band: tuple[int, int],
) -> MaskStats:
    """Audit one grayscale mask. Components smaller than ``min_component_px`` are noise."""
    mask = gray > threshold
    lab, n = ndimage.label(mask)
    sizes = ndimage.sum_labels(mask, lab, index=np.arange(1, n + 1)) if n else np.array([])
    keep = [i + 1 for i, s in enumerate(sizes) if s >= min_component_px]
    comps = [component_stats(lab == k) for k in keep]
    lo, hi = gray_band
    band = ((gray > lo) & (gray < hi)).sum()
    gray_frac = float(band / max(mask.sum(), 1))
    if not comps:
        return MaskStats(0.0, 0, 0, None, gray_frac, "empty")
    largest = max(comps, key=lambda c: c.area)
    kind = "box" if largest.fill >= box_fill else "silhouette"
    return MaskStats(
        area_frac=float(sum(c.area for c in comps) / mask.size),
        n_components=len(comps),
        n_complete=sum(not c.touches_border for c in comps),
        largest=largest,
        gray_frac=gray_frac,
        kind=kind,
    )


def frame_consistency(masks: list[np.ndarray]) -> np.ndarray:
    """IoU of each frame's mask against the per-pixel majority mask of its group.

    The k = 1..6 frames of one D0 sample are the same drop with a different
    backdrop, so their masks should coincide::

        frame 1   frame 2   frame 3        majority     IoU vs majority
        ◖██◗      ◖██◗        ◖██◗   ──►   ◖██◗         1.0  1.0  0.3 ← misaligned
    """
    stack = np.stack(masks)
    ref = stack.sum(0) * 2 > len(masks)
    inter = (stack & ref).sum((1, 2))
    union = (stack | ref).sum((1, 2))
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)
