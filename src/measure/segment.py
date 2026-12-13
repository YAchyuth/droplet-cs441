"""Classical drop segmentation for back-lit (shadowgraph / B0) images.

    image (gray)                 soft darkness            drop-only soft mask
    ┌──────────────┐            ┌──────────────┐          ┌──────────────┐
    │ ░░░░░░░░░░░░ │  m = (I_bg − I)            │  cut at the baseline,    │
    │ ░░░ ▄██▄ ░░░ │  ──────────── , clipped    │   ▄██▄   │  fill holes,  │   ▄██▄   │
    │ ░░ ██○███ ░░ │   I_bg − I_drop            │  ██████  │  keep the     │  ██████  │
    │▓▓▓▓▓▓▓▓▓▓▓▓▓▓│            │▓▓▓▓▓▓▓▓▓▓▓▓▓▓│ component  │══════════════│
    └──────────────┘            └──────────────┘ on the base└──────────────┘

    I_bg   = per-column background level (high percentile above the baseline; columns a tall drop
             fills are interpolated from their neighbours), smoothed across columns
             near the baseline: min(I_bg, expected brightness at that height), the blurred
             substrate edge profile (high percentile across columns per 0.25-px height bin)
    I_drop = extreme low percentile of the 3×3-median image above the baseline (the silhouette)
    keep   = clip(height_above_baseline − cut_px + 0.5, 0, 1)   (anti-aliased cut a few px
             above the baseline: the blurred substrate edge would otherwise join the drop)
    holes from the lens highlight are filled (a wall under the cut closes notches opening onto it);
    the needle (not touching the base) is dropped.

The 0.5 iso-line of the result is the drop–air boundary; its flat bottom is the cut line,
NOT the baseline. angle.py intersects the fitted arcs with the real baseline instead.
Only valid for back-lit images (dark drop on a bright background). Front-lit D0 photos
need the learned segmenter (Phase 7).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from src.geometry import to_math_coords


def to_gray(img: np.ndarray) -> np.ndarray:
    a = np.asarray(img, np.float32)
    if a.ndim == 3:
        a = a[..., :3].mean(-1)
    return a / 255.0 if a.max() > 1.0 else a


def drop_soft_mask(img: np.ndarray, origin: np.ndarray, alpha_deg: float, cfg: dict) -> np.ndarray:
    """Soft (0..1) mask of the drop sitting on the given baseline (math coords). Image row order."""
    g = to_gray(img)
    H, W = g.shape
    height = height_above((H, W), origin, alpha_deg)
    above = height > cfg["bg_margin_px"]
    # background per column: a high percentile of that column above the baseline (the drop
    # never fills a whole column), median-smoothed across columns to remove drop/needle dips
    if not above.any():
        return np.zeros_like(g)
    bg = np.nanpercentile(np.where(above, g, np.nan), cfg["bg_percentile"], axis=0)
    # silhouette level: darkest pixels after a 3×3 median (noise-robust and independent of how
    # much of the frame the drop covers; a plain percentile fails for small drops)
    dark = np.percentile(ndimage.median_filter(g, size=3)[above], cfg["drop_percentile"])
    # columns a tall drop fills almost entirely report the drop itself as "background":
    # replace any column clearly darker than the overall bright level by interpolation
    bright = np.percentile(g[above], 90)
    good = np.isfinite(bg) & (bg > bright - cfg["bg_col_drop_frac"] * (bright - dark))
    cols = np.arange(W)
    bg = np.interp(cols, cols[good], bg[good]) if good.any() else np.full(W, bright)
    bg = ndimage.median_filter(bg, size=cfg["bg_smooth_cols"], mode="nearest")
    # near the baseline the background itself darkens (blurred substrate edge): expected level
    # vs height = high percentile across columns at that height (drop columns are the dark ones)
    near = (height > -1) & (height < cfg["edge_profile_px"])
    bins = np.round(height[near] / 0.25).astype(int)
    prof = {}
    for k in np.unique(bins):
        v = g[near][bins == k]
        if len(v) >= 8:
            prof[k] = np.percentile(v, cfg["edge_profile_percentile"])
    ref = bg[None, :].repeat(H, 0)
    if prof:
        ks = np.array(sorted(prof))
        hp = np.interp(height[near] / 0.25, ks, [prof[k] for k in ks])
        ref[near] = np.minimum(ref[near], hp)
    soft = np.clip((ref - g) / np.maximum(ref - dark, cfg["min_contrast"]), 0, 1)
    return keep_drop_on_base(soft, height, cfg)


def height_above(shape: tuple[int, int], origin: np.ndarray, alpha_deg: float) -> np.ndarray:
    """Signed height (px) of every pixel center above the substrate line (origin, α), image row order."""
    H, W = shape
    rows, cols = np.mgrid[0:H, 0:W]
    q = to_math_coords(np.c_[cols.ravel(), rows.ravel()].astype(float), H)
    a = np.radians(alpha_deg)
    return ((q - origin) @ np.array([-np.sin(a), np.cos(a)])).reshape(H, W)


def keep_drop_on_base(soft: np.ndarray, height: np.ndarray, cfg: dict) -> np.ndarray:
    """Any soft drop mask → the drop sitting on the substrate: cut cut_px above the baseline,
    fill holes, keep the largest component touching the cut. Used by the classical back-end
    and by learned (U-Net) masks alike."""
    soft = np.asarray(soft, np.float32).copy()
    soft *= np.clip(height - cfg["cut_px"] + 0.5, 0, 1)  # small cut just above the substrate edge
    binary = soft > 0.5
    # fill holes with a temporary wall just below the cut, so notches that open downward into the
    # cut (e.g. a lens highlight reaching the base) are enclosed and filled; the gap under an
    # overhanging drop stays open to the sides and is untouched
    wall = (height > cfg["cut_px"] - 2.0) & (height <= cfg["cut_px"] + 0.5)  # covers the cut ramp
    filled = ndimage.binary_fill_holes(binary | wall) & ~wall
    soft[filled & ~binary] = 1.0
    lab, k = ndimage.label(soft > 0.5)
    if k > 1:
        near_base = (np.abs(height - cfg["cut_px"]) < cfg["base_touch_px"]) & (lab > 0)
        keep = np.unique(lab[near_base])
        keep = keep[keep > 0]
        if len(keep):
            sizes = ndimage.sum_labels(np.ones_like(lab), lab, keep)
            best = keep[np.argmax(sizes)]
            region = ndimage.binary_dilation(lab == best, iterations=3)
            soft = np.where(region, soft, 0.0)
    return soft.astype(np.float32)
