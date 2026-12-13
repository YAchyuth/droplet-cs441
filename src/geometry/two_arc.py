"""Two-arc asymmetric drop (tilted plate, θ_L ≠ θ_R).

              apex (x_a, H)          both arcs have a horizontal
          .-''''●''''-.              tangent at the apex, so both
        .'      |      '.            centers lie on x = x_a
   R_L /        |        \\ R_R
      /         |         \\
 ────●──────────┼──────────●────  substrate y = 0
   CP_L                   CP_R
   R_L = H / (1 − cos θ_L)     a_L = R_L sin θ_L
   R_R = H / (1 − cos θ_R)     a_R = R_R sin θ_R

Parametrised by (θ_L, θ_R, base width w = a_L + a_R). Since sin θ/(1 − cos θ) = cot(θ/2):

   H = w / (cot(θ_L/2) + cot(θ_R/2))

and the contact-line midpoint is put at x = 0 (x_a = a_L − w/2).
θ_L = θ_R reduces exactly to the secant circle with a = w/2 (unit-tested).
"""

from __future__ import annotations

import numpy as np

from src.geometry.profile import DropProfile


def two_arc_profile(theta_L: float, theta_R: float, w: float) -> DropProfile:
    tL, tR = np.radians(theta_L), np.radians(theta_R)
    H = w / (1.0 / np.tan(tL / 2) + 1.0 / np.tan(tR / 2))
    RL, RR = H / (1 - np.cos(tL)), H / (1 - np.cos(tR))
    aL, aR = RL * np.sin(tL), RR * np.sin(tR)
    xa = aL - w / 2
    phi_R0 = np.arctan2(RR - H, aR)  # CP_R about the right center, in (−π/2, π/2)
    phi_L0 = np.arctan2(RL - H, -aL) % (2 * np.pi)  # CP_L about the left center, in (π/2, 3π/2)

    def arc(u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, float)
        right = u <= 0.5
        phi = np.where(right, phi_R0 + (u / 0.5) * (np.pi / 2 - phi_R0),
                       np.pi / 2 + ((u - 0.5) / 0.5) * (phi_L0 - np.pi / 2))
        R = np.where(right, RR, RL)
        return np.c_[xa + R * np.cos(phi), (H - R) + R * np.sin(phi)]

    params = {"H": H, "R_L": RL, "R_R": RR, "a_L": aL, "a_R": aR, "x_apex": xa, "w": w}
    return DropProfile("two_arc", theta_L, theta_R, xa - aL, xa + aR, H, params, arc)
