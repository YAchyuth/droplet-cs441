"""Plots of synthetic drop geometry, drawn directly in math coords (y up).

    ┌───────────────────────────┐   red          = true contour
    │ θ_L 40.0°  θ_R 110.0°     │   yellow       = substrate (baseline)
    │        .-''''-.           │   white dashed = analytic tangents at the contacts
    │   ╲  .'        '.  ╱      │   white arcs   = the angle θ, measured through the liquid
    │ ═══●◜════════════◝●═════  │   dark panel so the WORKFLOW overlay colors stay legible
    └───────────────────────────┘
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc

from src import viz

PANEL_BG = "#15171a"


def draw_drop(
    ax: plt.Axes,
    contour: np.ndarray,
    contact_L: np.ndarray,
    contact_R: np.ndarray,
    theta_L: float,
    theta_R: float,
    alpha_deg: float = 0.0,
    *,
    tangent_len: float | None = None,
    baseline_pad: float = 0.25,
    label: bool = True,
    fontsize: float = 8,
) -> None:
    """Contour, substrate, tangents and angle arcs for one drop (all math coords)."""
    cL, cR = np.asarray(contact_L, float), np.asarray(contact_R, float)
    u = np.array([np.cos(np.radians(alpha_deg)), np.sin(np.radians(alpha_deg))])
    span = np.linalg.norm(cR - cL)
    ext = contour.max(0) - contour.min(0)
    L = tangent_len or 0.35 * max(ext.max(), 10.0)
    ax.set_facecolor(PANEL_BG)
    b = np.array([cL - baseline_pad * span * u - 0.2 * L * u, cR + baseline_pad * span * u + 0.2 * L * u])
    ax.plot(b[:, 0], b[:, 1], color=viz.BASELINE, lw=1.2)
    c = np.vstack([contour, contour[:1]])
    ax.plot(c[:, 0], c[:, 1], color=viz.TRUE_CONTOUR, lw=1.4)
    r = 0.35 * L
    for side, p, th in (("L", cL, theta_L), ("R", cR, theta_R)):
        # θ is swept from the substrate direction pointing into the liquid to the tangent
        if side == "L":
            start, end, tdir = alpha_deg, alpha_deg + th, alpha_deg + th
        else:
            start, end, tdir = alpha_deg + 180 - th, alpha_deg + 180, alpha_deg + 180 - th
        d = np.array([np.cos(np.radians(tdir)), np.sin(np.radians(tdir))])
        ax.plot([p[0], p[0] + L * d[0]], [p[1], p[1] + L * d[1]], color="white", ls="--", lw=1.0)
        ax.add_patch(Arc(p, 2 * r, 2 * r, theta1=start, theta2=end, color="white", lw=1.0))
        ax.plot(*p, "o", ms=3.5, color=viz.BASELINE)
    if label:
        ax.text(0.03, 0.97, f"θ_L {theta_L:.1f}°  θ_R {theta_R:.1f}°", transform=ax.transAxes, va="top",
                ha="left", color="white", fontsize=fontsize, family="monospace")
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6, colors=viz.INK_MUTED)
