"""Place a profile in the image: rotate drop + baseline together by α, then translate.

    profile frame                         image (math coords, y up)
         .-''-.                                    .-''-.
        /      \\          rotate α about         /      \\  ↗ baseline direction (cos α, sin α)
    ───●───┼────●───  ──►  (0,0), translate ──►  ●───┼───●
       CP_L 0   CP_R       to origin O            CP_L O  CP_R

    p_img = O + Rot(α) · p_profile
    θ_L, θ_R are measured relative to the substrate, so they are unchanged
    (never re-expressed relative to the image horizontal).

Chord angle relative to a tilted substrate (used by tests and figures), with
u = (cos α, sin α) along the substrate and n = (−sin α, cos α) into the drop:

    θ_R = atan2(d·n, −d·u),   θ_L = atan2(d·n, d·u),   d = q − c  (c contact, q nearby arc point)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def rot(alpha_deg: float) -> np.ndarray:
    a = np.radians(alpha_deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def transform(pts: np.ndarray, alpha_deg: float, origin: np.ndarray) -> np.ndarray:
    """Profile-frame points → image math coords."""
    return np.asarray(pts, float) @ rot(alpha_deg).T + np.asarray(origin, float)


@dataclass(frozen=True)
class Baseline:
    origin: np.ndarray  # contact-line midpoint, math coords
    alpha_deg: float

    @property
    def direction(self) -> np.ndarray:
        a = np.radians(self.alpha_deg)
        return np.array([np.cos(a), np.sin(a)])

    def endpoints(self, W: int) -> np.ndarray:
        """The substrate line clipped to x ∈ [0, W − 1] (assumes |α| < 90°)."""
        u = self.direction
        t = (np.array([0.0, W - 1.0]) - self.origin[0]) / u[0]
        return self.origin + t[:, None] * u


def chord_angle(c: np.ndarray, q: np.ndarray, alpha_deg: float, side: str) -> float:
    """Angle (deg) at contact c between the substrate (into the liquid) and the chord c → q."""
    a = np.radians(alpha_deg)
    u, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    d = np.asarray(q, float) - np.asarray(c, float)
    return float(np.degrees(np.arctan2(d @ n, (d @ u) if side == "L" else -(d @ u))))
