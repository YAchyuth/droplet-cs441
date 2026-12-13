"""Contact-angle fits in the baseline frame (substrate = x axis, y up).

All functions here take points already rotated into the baseline frame::

          y ↑        apex
            │     .-''●''-.
            │   .'         '.         liquid inside
            │  /             \
     ───────●─┼───────────────●───── substrate y = 0 ──► x
          CP_L                CP_R

Circle (per side or whole arc), center (x_c, y_c), radius R:
    b = 0 - y_c                θ = arccos(b / R)       (WORKFLOW §4)
    a = sqrt(R² - b²)          CP_L = x_c - a,  CP_R = x_c + a

Local circle near a contact point (the D0 GT): fit_circle on the lowest part
of one side's arc (arc length s ≤ s_win from the contact), then θ as above.
3 parameters with a built-in curvature model: on synthetic pixel masks it is
~3× less noisy than the parametric polynomial below (MAE 0.25° vs 0.87°).

Local parametric polynomial near a contact point (reference only):
    each side's arc rises monotonically from contact to apex, so sorting by y
    gives contour order; s = arc length from the lowest point.
    fit x(s), y(s) on s ≤ s_win, solve y(s*) = 0, tangent t = (x'(s*), y'(s*))
    θ_L = atan2(t_y,  t_x)    angle from +x (into the liquid) to t
    θ_R = atan2(t_y, −t_x)    mirror image
    Parametric in s, so it stays well-conditioned at every θ in (0°, 180°)
    (x = p(y) breaks for flat drops, y = f(x) breaks at 90°).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class CircleFit:
    xc: float
    yc: float
    R: float
    rms: float  # RMS geometric residual (px)


def fit_circle(pts: np.ndarray) -> CircleFit:
    """Least-squares circle: algebraic (Kåsa) start, geometric refinement.

        minimise Σ (‖p_i − c‖ − R)²
    """
    x, y = np.asarray(pts, float).T
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    (xc, yc, c), *_ = np.linalg.lstsq(A, x**2 + y**2, rcond=None)
    R0 = np.sqrt(max(c + xc**2 + yc**2, 1e-12))

    def resid(p: np.ndarray) -> np.ndarray:
        return np.hypot(x - p[0], y - p[1]) - p[2]

    sol = least_squares(resid, [xc, yc, R0], method="lm")
    xc, yc, R = sol.x
    return CircleFit(float(xc), float(yc), float(abs(R)), float(np.sqrt(np.mean(sol.fun**2))))


def circle_contact_angle(fit: CircleFit) -> float:
    """θ (degrees) where the circle meets the substrate y = 0. NaN if it does not reach it."""
    b = -fit.yc
    if abs(b) >= fit.R:
        return float("nan")
    return float(np.degrees(np.arccos(b / fit.R)))


def circle_contact_x(fit: CircleFit, side: str) -> float:
    """x of the left ('L') or right ('R') circle–substrate intersection."""
    b = -fit.yc
    a = np.sqrt(max(fit.R**2 - b**2, 0.0))
    return fit.xc - a if side == "L" else fit.xc + a


@dataclass(frozen=True)
class PolyFit:
    theta: float  # degrees
    x0: float  # contact x = x(s*)
    cx: np.ndarray  # np.polyfit coefficients of x(s)
    cy: np.ndarray  # np.polyfit coefficients of y(s)
    s_star: float  # arc-length parameter where y(s*) = 0
    rms: float


def poly_contact_angle(pts: np.ndarray, side: str, deg: int, s_win: float) -> PolyFit:
    """Fit x(s), y(s) to one side's arc within ``s_win`` px of its lowest point; θ at y = 0."""
    p = np.asarray(pts, float)
    p = p[np.argsort(p[:, 1])]
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    k = s <= s_win
    cx, cy = np.polyfit(s[k], p[k, 0], deg), np.polyfit(s[k], p[k, 1], deg)
    roots = np.roots(cy)
    roots = roots[np.isreal(roots)].real
    s_star = float(roots[np.argmin(np.abs(roots))]) if len(roots) else 0.0
    tx, ty = np.polyval(np.polyder(cx), s_star), np.polyval(np.polyder(cy), s_star)
    if ty < 0:  # orient the tangent away from the substrate
        tx, ty = -tx, -ty
    theta = np.degrees(np.arctan2(ty, tx if side == "L" else -tx))
    r = np.hypot(np.polyval(cx, s[k]) - p[k, 0], np.polyval(cy, s[k]) - p[k, 1])
    return PolyFit(float(theta), float(np.polyval(cx, s_star)), cx, cy, s_star, float(np.sqrt(np.mean(r**2))))


def lower_arc(pts: np.ndarray, s_win: float) -> np.ndarray:
    """Points of one side's arc within arc length ``s_win`` of its lowest point.

    The side arc rises monotonically from the contact point to the apex,
    so sorting by y puts it in contour order.
    """
    p = np.asarray(pts, float)
    p = p[np.argsort(p[:, 1])]
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    return p[s <= s_win]


def arc_length(pts: np.ndarray) -> float:
    p = np.asarray(pts, float)
    p = p[np.argsort(p[:, 1])]
    return float(np.hypot(*np.diff(p, axis=0).T).sum())


@dataclass(frozen=True)
class ConicFit:
    coef: np.ndarray  # (A, B, C, D, E, F) of A x² + B xy + C y² + D x + E y + F = 0, in the fit frame
    theta: float  # degrees at the substrate y = 0
    x0: float  # contact x on y = 0
    rms: float  # RMS algebraic-to-geometric residual (px), |Q| / |∇Q|


def fit_conic(pts: np.ndarray) -> np.ndarray:
    """Algebraic least-squares conic through points (Bookstein-free: unit-norm SVD on normalised data).

        A x² + B xy + C y² + D x + E y + F = 0
        points are centred and scaled to unit RMS radius first (conditioning), then the
        coefficients are mapped back to the input frame.
    """
    p = np.asarray(pts, float)
    m = p.mean(0)
    s = np.sqrt(((p - m) ** 2).sum(1).mean()) or 1.0
    x, y = ((p - m) / s).T
    Dm = np.c_[x * x, x * y, y * y, x, y, np.ones_like(x)]
    a, b, c, d, e, f = np.linalg.svd(Dm, full_matrices=False)[2][-1]
    # substitute x_n = (X − mx)/s, y_n = (Y − my)/s and expand back to (X, Y)
    mx, my = m
    A, B, C = a / s**2, b / s**2, c / s**2
    D = d / s - 2 * a * mx / s**2 - b * my / s**2
    E = e / s - 2 * c * my / s**2 - b * mx / s**2
    F = (a * mx**2 + b * mx * my + c * my**2) / s**2 - (d * mx + e * my) / s + f
    return np.array([A, B, C, D, E, F])


def conic_contact_angle(pts: np.ndarray, side: str) -> ConicFit:
    """Conic through one side's arc (frame: substrate y = 0); θ from the implicit tangent at y = 0.

        on y = 0:  A x² + D x + F = 0  → root nearest the arc's lowest point = contact x0
        ∇Q(x0, 0) = (2A x0 + D, B x0 + E);  tangent t ⟂ ∇Q, oriented to rise (t_y > 0)
        θ_L = atan2(t_y, t_x),  θ_R = atan2(t_y, −t_x)
    """
    p = np.asarray(pts, float)
    A, B, C, D, E, F = coef = fit_conic(p)
    low = p[np.argmin(p[:, 1])]
    roots = np.roots([A, D, F]) if abs(A) > 1e-15 else np.array([-F / D])
    roots = roots[np.isreal(roots)].real
    if not len(roots):
        return ConicFit(coef, float("nan"), float("nan"), float("nan"))
    x0 = float(roots[np.argmin(np.abs(roots - low[0]))])
    gx, gy = 2 * A * x0 + D, B * x0 + E
    tx, ty = -gy, gx
    if ty < 0:
        tx, ty = -tx, -ty
    theta = np.degrees(np.arctan2(ty, tx if side == "L" else -tx))
    x, y = p.T
    Q = A * x * x + B * x * y + C * y * y + D * x + E * y + F
    G = np.hypot(2 * A * x + B * y + D, B * x + 2 * C * y + E)
    return ConicFit(coef, float(theta), x0, float(np.sqrt(np.mean((Q / np.where(G == 0, 1, G)) ** 2))))
