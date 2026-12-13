"""Mask-derived ground-truth contact angles (gt_source = mask_fit).

One grayscale JPEG mask can hold several drops. Per drop (connected component)::

    gray mask ──► sub-pixel contour ──► baseline ──► baseline frame ──► fits
    ┌──────────┐   (marching squares     (baseline.py)   y'=0 substrate
    │  ▄███▄   │    at level=threshold,                   ┌─ local circle, lower local_frac of the side arc → θ (GT)
    │ ███████  │    then to math coords)                  ├─ same, half window → θ_half (stability)
    │──┴───┴───│                                          ├─ full side circle → θ_circle (reference)
                                                          ├─ parametric x(s),y(s) → θ_poly (reference)
                                                          └─ whole circle → θ_whole (reference)

    Why local and not circle (WORKLOG 2026-10-27): on real D0 drops θ_circle
    reads 4–6° low above ~105° for large drops (gravity flattening); the local
    tangent measures the angle at the contact point itself.

    left / right split at the apex x' (highest point of the arc)
    a side is INVALID if its arc touches the image border (truncated drop)
    or has < min_side_pts points.
    a side is CONFIDENT if valid, |θ − θ_half| ≤ stab_tol_deg and local-circle rms ≤ rms_max_px.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from skimage.measure import find_contours

from src.geometry import to_math_coords
from src.measure.baseline import Baseline, baseline_from_silhouette
from src.measure.fit import (
    CircleFit,
    PolyFit,
    arc_length,
    circle_contact_angle,
    circle_contact_x,
    fit_circle,
    lower_arc,
    poly_contact_angle,
)


@dataclass
class SideFit:
    valid: bool
    reason: str = ""
    theta: float = float("nan")  # local tangent θ, degrees (the GT)
    theta_half: float = float("nan")  # local tangent θ with the window halved
    theta_circle: float = float("nan")  # full side-circle θ (reference)
    theta_poly: float = float("nan")  # parametric polynomial tangent (reference)
    local: CircleFit | None = None
    circle: CircleFit | None = None
    poly: PolyFit | None = None
    contact_x: float = float("nan")  # baseline-frame x of the local-circle contact point
    contact_x_circle: float = float("nan")
    confident: bool = False


@dataclass
class DropFit:
    comp_idx: int
    bbox: tuple[int, int, int, int]  # image coords (x0, y0, x1, y1)
    area_px: int
    contour: np.ndarray  # (N, 2) math coords
    baseline: Baseline
    height_px: float  # apex height above the baseline
    theta_whole: float
    whole: CircleFit
    L: SideFit = field(default_factory=lambda: SideFit(False))
    R: SideFit = field(default_factory=lambda: SideFit(False))

    @property
    def tilt_deg(self) -> float:
        return float(np.degrees(self.baseline.alpha))


def component_contour(gray: np.ndarray, comp: np.ndarray, threshold: float, dilate_px: int) -> np.ndarray:
    """Closed sub-pixel contour (N, 2) of one component in image coords (x, y)."""
    region = ndimage.binary_dilation(comp, iterations=dilate_px)
    g = np.pad(np.where(region, gray.astype(float), 0.0), 1)
    cs = find_contours(g, level=threshold)
    c = max(cs, key=len)[:-1] - 1.0  # drop the repeated closing point, undo pad
    return c[:, ::-1]  # (row, col) → (x, y)


def _side_fit(side_pts: np.ndarray, side: str, height: float, touches: bool, cfg: dict) -> SideFit:
    if touches:
        return SideFit(False, "border")
    if len(side_pts) < cfg["min_side_pts"]:
        return SideFit(False, "few_pts")
    circ = fit_circle(side_pts)
    L_arc = arc_length(side_pts)
    s_win = max(cfg["local_min_px"], cfg["local_frac"] * L_arc)
    near, near_half = lower_arc(side_pts, s_win), lower_arc(side_pts, max(cfg["local_min_px"], 0.5 * s_win))
    if len(near_half) < 5:  # too short an arc to fit a circle (and its half-window check)
        return SideFit(False, "few_pts_local", circle=circ)
    local, half = fit_circle(near), fit_circle(near_half)
    theta, theta_half = circle_contact_angle(local), circle_contact_angle(half)
    if not np.isfinite(theta):
        return SideFit(False, "local_circle_misses_base", circle=circ)
    poly = poly_contact_angle(side_pts, side, cfg["poly_deg"], max(cfg["poly_min_px"], cfg["poly_frac"] * L_arc))
    confident = bool(abs(theta - theta_half) <= cfg["stab_tol_deg"] and local.rms <= cfg["rms_max_px"])
    return SideFit(
        valid=True, theta=theta, theta_half=theta_half, theta_circle=circle_contact_angle(circ),
        theta_poly=poly.theta, local=local, circle=circ, poly=poly,
        contact_x=circle_contact_x(local, side), contact_x_circle=circle_contact_x(circ, side),
        confident=confident,
    )


def fit_drop(contour_img: np.ndarray, H: int, W: int, cfg: dict) -> tuple[Baseline, dict]:
    """Fit one drop; returns its baseline and the DropFit fields (except comp bookkeeping)."""
    pts = to_math_coords(contour_img, H)
    bl = baseline_from_silhouette(
        pts, tilt_max_deg=cfg["tilt_max_deg"], tilt_step_deg=cfg["tilt_step_deg"], tol_px=cfg["base_tol_px"]
    )
    fr = bl.to_frame(pts)
    arc = (~bl.run) & (fr[:, 1] > cfg["skip_px"])
    height = float(fr[:, 1].max())
    top = fr[:, 1] >= height - cfg["apex_band_px"]
    x_apex = float(fr[top, 0].mean())
    edge = (
        (contour_img[:, 0] < cfg["border_px"])
        | (contour_img[:, 0] > W - 1 - cfg["border_px"])
        | (contour_img[:, 1] < cfg["border_px"])
        | (contour_img[:, 1] > H - 1 - cfg["border_px"])
    )
    out = {"contour": pts, "baseline": bl, "height_px": height}
    whole = fit_circle(fr[arc]) if arc.sum() >= 3 else CircleFit(np.nan, np.nan, np.nan, np.nan)
    out["whole"], out["theta_whole"] = whole, circle_contact_angle(whole)
    for side, sel in (("L", fr[:, 0] < x_apex), ("R", fr[:, 0] > x_apex)):
        m = arc & sel
        # border contact anywhere on this side's arc, or on the base run's end beyond it
        touches = bool((edge & sel).any())
        out[side] = _side_fit(fr[m], side, height, touches, cfg)
    return bl, out


def fit_mask(gray: np.ndarray, cfg: dict) -> list[DropFit]:
    """All drops in one grayscale mask. Components below ``min_component_px`` are skipped."""
    H, W = gray.shape
    lab, n = ndimage.label(gray > cfg["mask_threshold"])
    fits: list[DropFit] = []
    for k in range(1, n + 1):
        comp = lab == k
        area = int(comp.sum())
        if area < cfg["min_component_px"]:
            continue
        ys, xs = np.nonzero(comp)
        contour = component_contour(gray, comp, cfg["mask_threshold"], cfg["dilate_px"])
        bl, f = fit_drop(contour, H, W, cfg)
        fits.append(
            DropFit(
                comp_idx=len(fits),
                bbox=(int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())),
                area_px=area,
                contour=f["contour"],
                baseline=bl,
                height_px=f["height_px"],
                theta_whole=f["theta_whole"],
                whole=f["whole"],
                L=f["L"],
                R=f["R"],
            )
        )
    fits.sort(key=lambda d: d.bbox[0])
    for i, d in enumerate(fits):
        d.comp_idx = i
    return fits
