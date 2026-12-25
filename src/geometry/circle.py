r"""Secant-circle (spherical cap) droplet profile.

          apex
           .-'''-.
         .'   |   '.          y ↑   (math coords, y up)
        /     | R   \           │
       |      ●------|          └──► x
       |    center   |
  ─────●─────┼───────●─────  substrate  y = y_s = 0
      CP_L   │ b    CP_R
             ▼
   b = y_s - y_c         (signed: b < 0 when center is above substrate)
   θ = arccos(b / R)     (θ > 90° when center is above the substrate)
   a = sqrt(R² - b²)     contact half-width
   H = R - b             drop height

Parametrised here by (θ, a):  R = a / sin θ,  y_c = -R cos θ,  H = a tan(θ/2).
"""

from __future__ import annotations

import numpy as np

from src.geometry.profile import DropProfile


def theta_from_bR(b: float, R: float) -> float:
    """θ (degrees) of a circle of radius R whose center is b below the substrate."""
    return float(np.degrees(np.arccos(b / R)))


def circle_profile(theta: float, a: float) -> DropProfile:
    """Spherical cap with contact angle θ (deg) and contact half-width a (px)."""
    th = np.radians(theta)
    R = a / np.sin(th)
    yc = -R * np.cos(th)
    phi_R = np.arctan2(-yc, a)  # polar angle of CP_R about the center
    phi_L = np.pi - phi_R

    def arc(u: np.ndarray) -> np.ndarray:
        phi = phi_R + u * (phi_L - phi_R)
        return np.c_[R * np.cos(phi), yc + R * np.sin(phi)]

    return DropProfile("circle", theta, theta, -a, a, R - (-yc), {"R": R, "yc": yc, "a": a}, arc)
