"""Parabolic-cap drop (thin films / low angles).

          apex (0, H)
         .-''●''-.           y = H (1 − (x/a)²),   |x| ≤ a
       .'    |    '.
      /      | H    \\        slope at CP_R: dy/dx = −2H/a
  ───●───────┼───────●───    θ = atan(2H/a)  ⇒  H = (a/2) tan θ
    CP_L     0      CP_R

A parabola can never overhang its contact points, so this family only exists
for θ < 90°. Symmetric: θ_L = θ_R.
"""

from __future__ import annotations

import numpy as np

from src.geometry.profile import DropProfile

THETA_MAX = 90.0


def parabola_profile(theta: float, a: float) -> DropProfile:
    if not 0.0 < theta < THETA_MAX:
        raise ValueError(f"parabola profile needs 0 < θ < {THETA_MAX}°, got {theta}")
    H = 0.5 * a * np.tan(np.radians(theta))

    def arc(u: np.ndarray) -> np.ndarray:
        x = a * (1.0 - 2.0 * np.asarray(u, float))
        return np.c_[x, H * (1.0 - (x / a) ** 2)]

    return DropProfile("parabola", theta, theta, -a, a, H, {"a": a, "H": H}, arc)
