"""Elliptical-cap drop: a stand-in for gravity-flattened (k < 1) or tall (k > 1) drops.

             .-''''''-.        ellipse  x²/p² + (y − y_c)²/q² = 1,  k = q / p
          .'     ↑ q   '.      parametric  x = p cos t,  y = y_c + q sin t
         /       ●──p──►\
  ──────●────────┼───────●──── substrate y = 0, contacts at x = ±a
       CP_L   (0, y_c)  CP_R

At CP_R (t = t0) the CCW tangent is t = (−p sin t0, q cos t0) = (p·y_c/q, q·a/p), so

    θ = atan2(k·a, −y_c/k)      ⇒   y_c = −k² a cot θ
    p = a·sqrt(1 + k² cot² θ),  q = k·p,  t0 = atan2(−y_c/q, a/p)

Valid for all θ ∈ (0°, 180°). k = 1 is the secant circle. Symmetric: θ_L = θ_R.
"""

from __future__ import annotations

import numpy as np

from src.geometry.profile import DropProfile


def ellipse_profile(theta: float, a: float, k: float) -> DropProfile:
    th = np.radians(theta)
    cot = np.cos(th) / np.sin(th)
    yc = -(k**2) * a * cot
    p = a * np.sqrt(1 + k**2 * cot**2)
    q = k * p
    t0 = np.arctan2(-yc / q, a / p)

    def arc(u: np.ndarray) -> np.ndarray:
        t = t0 + np.asarray(u, float) * (np.pi - 2 * t0)
        return np.c_[p * np.cos(t), yc + q * np.sin(t)]

    return DropProfile("ellipse", theta, theta, -a, a, yc + q, {"p": p, "q": q, "yc": yc, "k": k, "a": a}, arc)
