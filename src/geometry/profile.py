r"""Common drop-profile type returned by every family (circle, two_arc, ellipse, parabola).

Profile frame (math coords, y up, px): substrate is y = 0, contact-line midpoint at x = 0::

                 apex
              .-''●''-.            arc(u): u = 0 at CP_R, u = 1 at CP_L,
            .'    |    '.                  running counter-clockwise over the apex
       u=1 /      | H    \ u=0
     ─────●───────┼───────●─────   y = 0
        CP_L      0      CP_R
        x_L              x_R

    contour() = arc (CP_R → apex → CP_L) + base (CP_L → CP_R): a closed CCW polygon.

Contact angles are analytic (stored in the profile, never measured). The
numeric check uses a one-sided chord from each contact point into the arc:

    right:  θ_R = atan2(Δy, −Δx)      (angle from −x, into the liquid, to the chord)
    left:   θ_L = atan2(Δy,  Δx)      (angle from +x, into the liquid, to the chord)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class DropProfile:
    family: str
    theta_L: float  # degrees, analytic
    theta_R: float  # degrees, analytic
    x_L: float
    x_R: float
    height: float  # apex height above the substrate (px)
    params: dict
    arc_fn: Callable[[np.ndarray], np.ndarray] = field(repr=False, compare=False)

    @property
    def base_width(self) -> float:
        return self.x_R - self.x_L

    @property
    def contacts(self) -> np.ndarray:
        """[[x_L, 0], [x_R, 0]]."""
        return np.array([[self.x_L, 0.0], [self.x_R, 0.0]])

    def arc(self, n: int = 512) -> np.ndarray:
        return self.arc_fn(np.linspace(0.0, 1.0, n))

    def contour(self, n_arc: int = 1024, n_base: int = 128) -> np.ndarray:
        """Closed CCW polygon (N, 2): arc then the base segment (endpoints not repeated)."""
        xs = np.linspace(self.x_L, self.x_R, n_base)[1:-1]
        return np.vstack([self.arc(n_arc), np.c_[xs, np.zeros_like(xs)]])


def numeric_contact_angles(profile: DropProfile, eps: float = 1e-7) -> tuple[float, float]:
    """(θ_L, θ_R) in degrees from a short one-sided chord at each contact point."""
    p = profile.arc_fn(np.array([0.0, eps, 1.0 - eps, 1.0]))
    dR, dL = p[1] - p[0], p[2] - p[3]
    return float(np.degrees(np.arctan2(dL[1], dL[0]))), float(np.degrees(np.arctan2(dR[1], -dR[0])))
