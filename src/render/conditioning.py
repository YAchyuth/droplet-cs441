r"""Conditioning maps from an exact contour (Phase 3).

Every map is rasterised from a distance field evaluated at pixel centers, so all
maps share one sub-pixel geometry and anti-alias the same way::

    pixel (col c, row r) center ──to_math_coords──► p = (c, H−1−r)

    contour (math) ──► d(p) = distance to the curve (KD-tree on a 0.05-px resampling)
                       sd(p) = ± d, negative inside the closed polygon

    mask       = clip(0.5 − sd, 0, 1)                filled drop, boundary at value 0.5
    edge       = clip(w/2 + 0.5 − d_arc, 0, 1)       drop–gas arc only (not the base), width w
    baseline   = clip(w/2 + 0.5 − |n·(p − O)|, 0, 1) substrate line across the image
    reflection = mask of the contour mirrored in the baseline, × gain · exp(−depth / (fade · H_drop))
    needle     = vertical stub above the apex (optional)

    ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
    │   .--.   │ │   ████   │ │          │ │          │
    │  /    \  │ │  ██████  │ │──────────│ │  ▓▓▓▓▓▓  │   edge | mask | baseline | reflection
    │──      ──│ │          │ │          │ │   ▒▒▒▒   │
    └──────────┘ └──────────┘ └──────────┘ └──────────┘

All outputs are float32 (H, W) in [0, 1], image row order (row 0 at the top).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath
from scipy.spatial import cKDTree

from src.geometry import to_math_coords


@dataclass
class ConditioningMaps:
    mask: np.ndarray
    edge: np.ndarray
    baseline: np.ndarray
    reflection: np.ndarray
    needle: np.ndarray | None

    def as_dict(self) -> dict[str, np.ndarray]:
        d = {"mask": self.mask, "edge": self.edge, "baseline": self.baseline, "reflection": self.reflection}
        if self.needle is not None:
            d["needle"] = self.needle
        return d


def pixel_centers(W: int, H: int) -> np.ndarray:
    """(H·W, 2) math coords of pixel centers, in image row-major order."""
    rows, cols = np.mgrid[0:H, 0:W]
    return to_math_coords(np.c_[cols.ravel(), rows.ravel()].astype(float), H)


def densify(poly: np.ndarray, step: float, closed: bool) -> np.ndarray:
    """Resample a polyline so consecutive points are ≤ step apart (keeps the vertices)."""
    p = np.vstack([poly, poly[:1]]) if closed else np.asarray(poly, float)
    seg = np.diff(p, axis=0)
    n = np.maximum(1, np.ceil(np.hypot(*seg.T) / step).astype(int))
    t = np.concatenate([np.arange(k) / k for k in n])
    i = np.repeat(np.arange(len(seg)), n)
    out = p[i] + t[:, None] * seg[i]
    return out if closed else np.vstack([out, p[-1:]])


def curve_distance(q: np.ndarray, curve: np.ndarray, *, closed: bool, step: float, band: float) -> np.ndarray:
    """Distance from points q to the curve, capped at ``band`` (beyond it the value is ``band``)."""
    d, _ = cKDTree(densify(curve, step, closed)).query(q, distance_upper_bound=band)
    return np.minimum(d, band)


def signed_distance(q: np.ndarray, poly: np.ndarray, *, step: float, band: float) -> np.ndarray:
    d = curve_distance(q, poly, closed=True, step=step, band=band)
    inside = MplPath(poly).contains_points(q)
    return np.where(inside, -d, d)


def mirror(pts: np.ndarray, origin: np.ndarray, alpha_deg: float) -> np.ndarray:
    """Reflect points in the substrate line through ``origin`` at angle α."""
    a = np.radians(alpha_deg)
    n = np.array([-np.sin(a), np.cos(a)])
    d = (np.asarray(pts, float) - origin) @ n
    return pts - 2 * d[:, None] * n


def make_conditioning(contour: np.ndarray, meta: dict, cfg: dict, *, needle: bool = False,
                      fig_path: Path | str | None = None) -> ConditioningMaps:
    """All conditioning maps for one drop. ``cfg`` = the `conditioning` block of the Phase 3 config."""
    W, H = meta["image_W"], meta["image_H"]
    q = pixel_centers(W, H)
    step, band, w = cfg["resample_step_px"], cfg["band_px"], cfg["edge_width_px"]
    origin, alpha = np.asarray(meta["origin"], float), meta["tilt_deg"]
    shape = (H, W)

    mask = np.clip(0.5 - signed_distance(q, contour, step=step, band=band), 0, 1).reshape(shape)
    arc = contour[: meta["n_arc"]]
    edge = np.clip(w / 2 + 0.5 - curve_distance(q, arc, closed=False, step=step, band=band), 0, 1).reshape(shape)
    a = np.radians(alpha)
    n = np.array([-np.sin(a), np.cos(a)])
    depth = (q - origin) @ n  # signed height above the substrate
    baseline = np.clip(w / 2 + 0.5 - np.abs(depth), 0, 1).reshape(shape)
    refl_mask = np.clip(0.5 - signed_distance(q, mirror(contour, origin, alpha), step=step, band=band), 0, 1)
    fade = np.exp(-np.maximum(-depth, 0) / (cfg["reflection_fade"] * max(meta["height_px"], 1.0)))
    reflection = (cfg["reflection_gain"] * refl_mask * fade).reshape(shape)

    needle_map = None
    if needle:
        apex = arc[np.argmax(arc @ n)]
        top = apex[1] + cfg["needle_gap_px"]
        x, y = q[:, 0], q[:, 1]
        half = cfg["needle_width_px"] / 2
        inside_x = np.clip(half + 0.5 - np.abs(x - apex[0]), 0, 1)
        needle_map = (inside_x * np.clip(y - top + 0.5, 0, 1)).reshape(shape)

    maps = ConditioningMaps(mask.astype(np.float32), edge.astype(np.float32), baseline.astype(np.float32),
                            reflection.astype(np.float32), None if needle_map is None else needle_map.astype(np.float32))
    if fig_path is not None:
        from src.viz.render_plots import conditioning_panel

        conditioning_panel(contour, meta, maps, None, fig_path)
    return maps


def mask_boundary_error(mask: np.ndarray, contour: np.ndarray, *, step: float = 0.02) -> float:
    """Max distance (px) from the mask's 0.5 iso-line to the true contour (PLAN Phase 3 check)."""
    from skimage.measure import find_contours

    H = mask.shape[0]
    iso = np.vstack([c[:, ::-1] for c in find_contours(mask, 0.5)])  # (row, col) → (x, y) image
    d, _ = cKDTree(densify(contour, step, closed=True)).query(to_math_coords(iso, H))
    return float(d.max())


def to_uint8(m: np.ndarray) -> np.ndarray:
    return np.round(np.clip(m, 0, 1) * 255).astype(np.uint8)
