r"""Measure θ̂_L, θ̂_R on an image — the instrument used by every later phase.

    image ──► baseline ──────────► drop soft mask ──► sub-pixel contour ──► local-circle tangents
              (from the image,      (segment.py,      (data/mask_fit: the same fitter that
               or a known line       cut at the        produced the D0 mask-fit GT)
               from meta.json)       baseline)

             ┌──────────────────────────────┐
             │ θ̂_L 41.8°  θ̂_R 42.3°         │   cyan  = detected contour
             │          .-''''-.            │   white = fitted tangents
             │       ╱'          '╲         │   yellow = detected baseline
             │ ═════●══════════════●═══════ │   red   = true contour (when known)
             └──────────────────────────────┘

    Δθ ≈ κ_c · Δb / sin θ  (WORKFLOW §4): a baseline error Δb shows up as an angle error
    that grows near 0° and 180°, so the baseline is located to sub-pixel precision.

    Per side, hybrid fit (tuned on synthetic B0 only, Phase 4 log):
        local circle (lowest local_frac of the arc) → θ_c
        θ_c ≤ switch_deg : keep θ_c            (stable on short, flat arcs)
        θ_c >  switch_deg : conic on the whole side arc, tangent at the baseline
                            (captures varying curvature: ellipse / flattened drops)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.measure.mask_fit import DropFit, fit_mask
from src.measure.baseline import baseline_from_image
from src.measure.fit import conic_contact_angle
from src.measure.segment import drop_soft_mask, height_above, keep_drop_on_base


@dataclass
class AngleResult:
    theta_L: float  # degrees; NaN when that side could not be measured
    theta_R: float
    contact_L: list[float]  # math coords
    contact_R: list[float]
    tilt_deg: float
    confident_L: bool
    confident_R: bool
    rms_L: float
    rms_R: float
    baseline_source: str  # "image" | "given"
    n_drops: int
    ok: bool
    error: str = ""  # why no measurement was possible ("" when ok or a side is merely invalid)
    fits: list[DropFit] = field(default_factory=list, repr=False)


def _frame(origin: np.ndarray, alpha_deg: float) -> tuple[np.ndarray, np.ndarray]:
    a = np.radians(alpha_deg)
    return np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])


def _side(f: DropFit, s: str, origin: np.ndarray, alpha_deg: float) -> tuple[float, list[float], bool, float]:
    """Intersect the side's local circle with the image baseline (origin, α), not the cut line.

        local circle (fitted above the cut)
              ╲
         ─ ─ ─ ●─ ─ ─ ─   cut line (cut_px above): the silhouette's flat bottom
               ●───────   image baseline: θ = arccos(b / R) in this frame
    """
    sf = getattr(f, s)
    if not sf.valid:
        return float("nan"), [float("nan")] * 2, False, float("nan")
    c = f.baseline.from_frame(np.array([[sf.local.xc, sf.local.yc]]))[0]
    u, n = _frame(origin, alpha_deg)
    cx, cy = (c - origin) @ u, (c - origin) @ n
    R = sf.local.R
    b = -cy
    if abs(b) >= R:
        return float("nan"), [float("nan")] * 2, False, float("nan")
    x = cx - np.sqrt(R**2 - b**2) if s == "L" else cx + np.sqrt(R**2 - b**2)
    return float(np.degrees(np.arccos(b / R))), (origin + x * u).tolist(), sf.confident, sf.local.rms


def _side_conic(f: DropFit, s: str, origin: np.ndarray, alpha_deg: float, min_y: float):
    """Conic on the side's arc in the image-baseline frame → (θ, contact, rms) or None."""
    u, n = _frame(origin, alpha_deg)
    fr = np.c_[(f.contour - origin) @ u, (f.contour - origin) @ n]
    arc = fr[fr[:, 1] > min_y]
    if len(arc) < 10:
        return None
    xa = arc[np.argmax(arc[:, 1]), 0]
    pts = arc[arc[:, 0] < xa] if s == "L" else arc[arc[:, 0] > xa]
    if len(pts) < 10:
        return None
    cf = conic_contact_angle(pts, s)
    low = pts[np.argmin(pts[:, 1])]
    # the conic must meet the baseline next to the arc's foot; a far intersection means the
    # fitted conic missed the substrate there (other branch) → caller falls back to the circle
    if not np.isfinite(cf.theta) or abs(cf.x0 - low[0]) > max(3.0, 2.0 * low[1]):
        return None
    return cf.theta, (origin + cf.x0 * u).tolist(), cf.rms


def measure_angles(img: np.ndarray, cfg: dict, *, baseline: tuple[np.ndarray, float] | None = None,
                   fig_path: Path | str | None = None, true_contour: np.ndarray | None = None,
                   true_theta: tuple[float, float] | None = None) -> AngleResult:
    """θ̂_L, θ̂_R of the largest drop on the substrate. ``baseline`` = (origin, α°) to skip detection.

    Never raises on a bad image: returns ok=False with ``error`` set, so failures are counted.
    """
    try:
        res = _measure(img, cfg, baseline)
    except Exception as e:  # an instrument reports "no reading" instead of crashing a 20k-image run
        res = AngleResult(np.nan, np.nan, [np.nan] * 2, [np.nan] * 2, np.nan, False, False, np.nan, np.nan,
                          "image" if baseline is None else "given", 0, False, error=f"{type(e).__name__}: {e}")
    if fig_path is not None:
        from src.viz.overlays import measure_overlay

        measure_overlay(img, res, fig_path, true_contour=true_contour, true_theta=true_theta)
    return res


def measure_angles_soft(soft: np.ndarray, cfg: dict, baseline: tuple[np.ndarray, float], *,
                        img: np.ndarray | None = None, fig_path: Path | str | None = None,
                        true_contour: np.ndarray | None = None,
                        true_theta: tuple[float, float] | None = None) -> AngleResult:
    """θ̂ from a soft drop mask from any segmenter (e.g. the U-Net) and a known baseline.

        soft mask ──► cut at baseline + cut_px, fill, keep drop on base ──► same fit as measure_angles
    """
    origin, alpha = np.asarray(baseline[0], float), float(baseline[1])
    try:
        drop = keep_drop_on_base(soft, height_above(soft.shape, origin, alpha), cfg["segment"])
        res = _fit(drop, cfg, origin, alpha, "given")
    except Exception as e:
        res = AngleResult(np.nan, np.nan, [np.nan] * 2, [np.nan] * 2, alpha, False, False, np.nan, np.nan, "given",
                          0, False, error=f"{type(e).__name__}: {e}")
    if fig_path is not None:
        from src.viz.overlays import measure_overlay

        measure_overlay(img if img is not None else np.repeat(soft[..., None], 3, 2), res, fig_path,
                        true_contour=true_contour, true_theta=true_theta)
    return res


def _measure(img: np.ndarray, cfg: dict, baseline: tuple[np.ndarray, float] | None) -> AngleResult:
    if baseline is None:
        origin, alpha = baseline_from_image(img, cfg["baseline"])
        src = "image"
    else:
        origin, alpha = np.asarray(baseline[0], float), float(baseline[1])
        src = "given"
    return _fit(drop_soft_mask(img, origin, alpha, cfg["segment"]), cfg, origin, alpha, src)


def _fit(soft: np.ndarray, cfg: dict, origin: np.ndarray, alpha: float, src: str) -> AngleResult:
    fits = fit_mask(np.round(soft * 255).astype(np.uint8), cfg["fit"])
    if not fits:
        res = AngleResult(np.nan, np.nan, [np.nan] * 2, [np.nan] * 2, alpha, False, False, np.nan, np.nan, src, 0,
                          False, error="no drop segmented")
    else:
        f = max(fits, key=lambda d: d.area_px)
        sides = {}
        for sd in ("L", "R"):
            t, c, ok, r = _side(f, sd, origin, alpha)
            if np.isfinite(t) and t > cfg["fit_switch_deg"]:
                cc = _side_conic(f, sd, origin, alpha, cfg["segment"]["cut_px"] + cfg["fit"]["skip_px"])
                if cc is not None:
                    t, c, r = cc
            sides[sd] = (t, c, ok, r)
        (tL, cL, okL, rL), (tR, cR, okR, rR) = sides["L"], sides["R"]
        tall = f.height_px >= cfg["min_confident_height_px"]  # tiny drops: too few pixels for < 1°
        okL, okR = okL and tall, okR and tall
        res = AngleResult(tL, tR, cL, cR, alpha, okL, okR, rL, rR, src, len(fits),
                          bool(np.isfinite(tL) and np.isfinite(tR)), fits=[f])
    return res
