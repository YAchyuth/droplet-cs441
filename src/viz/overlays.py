"""Image overlays (image coords, y down). Colors are defined in viz/__init__.py.

    mask_fit_overlay:
    ┌───────────────────────────┐
    │ #0 L 72.1° R 70.4°        │ ← angle text, top-left
    │        .-''''-.           │   red    = GT mask contour
    │      ╱'        '╲         │   cyan   = local circles (GT fit), contact → drop top
    │     ╱            ╲        │   white dashed = tangent at each contact point
    │ ═══●══════════════●═════  │   yellow = baseline
    └───────────────────────────┘   ✕ = side invalid (truncated / failed fit)
                                    ? = local tangent unstable (θ vs half-window θ)
    θ text and tangents are the GT (local-circle tangent).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import viz
from src.measure.mask_fit import DropFit
from src.geometry import to_image_coords


def _side_arc(fit: DropFit, side: str) -> np.ndarray | None:
    """Local (GT) circle from its contact point up to the drop's height, baseline frame."""
    sf = getattr(fit, side)
    if not sf.valid or sf.local is None:
        return None
    c = sf.local
    # sweep by polar angle φ (the arc can overhang the contact point when θ > 90°):
    # right contact φ0 ∈ (−π/2, π/2), left contact φ0 ∈ (π/2, 3π/2); both end at the top φ = π/2
    phi0 = np.arctan2(-c.yc, sf.contact_x - c.xc)
    if side == "L":
        phi0 %= 2 * np.pi
    phis = np.linspace(phi0, np.pi / 2, 80)
    arc = np.c_[c.xc + c.R * np.cos(phis), c.yc + c.R * np.sin(phis)]
    return arc[arc[:, 1] <= fit.height_px + 2]


def draw_mask_fit(ax: plt.Axes, img: np.ndarray, fits: Sequence[DropFit], *, fontsize: float = 8) -> None:
    H = img.shape[0]
    ax.imshow(img)
    ax.set_xlim(-0.5, img.shape[1] - 0.5)
    ax.set_ylim(H - 0.5, -0.5)
    lines = []
    for f in fits:
        bl = f.baseline
        c = to_image_coords(f.contour, H)
        ax.plot(np.r_[c[:, 0], c[0, 0]], np.r_[c[:, 1], c[0, 1]], color=viz.TRUE_CONTOUR, lw=0.9)
        half = 0.5 * bl.length + 0.15 * max(bl.length, 20)
        b = to_image_coords(bl.from_frame(np.array([[-half, 0.0], [half, 0.0]])), H)
        ax.plot(b[:, 0], b[:, 1], color=viz.BASELINE, lw=1.0)
        txt = []
        for side in ("L", "R"):
            sf = getattr(f, side)
            if not sf.valid:
                txt.append(f"{side} ✕")
                continue
            arc = _side_arc(f, side)
            if arc is not None:
                a = to_image_coords(bl.from_frame(arc), H)
                ax.plot(a[:, 0], a[:, 1], color=viz.DETECTED_CONTOUR, lw=1.0)
            th = np.radians(sf.theta)
            d = np.array([np.cos(th), np.sin(th)]) if side == "L" else np.array([-np.cos(th), np.sin(th)])
            L = 0.6 * max(f.height_px, 15)
            seg = np.array([[sf.contact_x, 0.0], [sf.contact_x + L * d[0], L * d[1]]])
            s = to_image_coords(bl.from_frame(seg), H)
            ax.plot(s[:, 0], s[:, 1], color="white", ls="--", lw=1.0)
            ax.plot(s[0, 0], s[0, 1], "o", ms=3, color=viz.BASELINE)
            flag = "" if sf.confident else "?"
            txt.append(f"{side} {sf.theta:.1f}°{flag}")
        lines.append(f"#{f.comp_idx} " + "  ".join(txt))
        x0, y0 = f.bbox[0], f.bbox[1]
        ax.text(x0, y0 - 3, f"#{f.comp_idx}", color="white", fontsize=fontsize - 1, va="bottom",
                bbox=dict(fc="black", alpha=0.5, pad=1, lw=0))
    ax.text(4, 4, "\n".join(lines) if lines else "no drops", color="white", fontsize=fontsize, va="top",
            ha="left", family="monospace", bbox=dict(fc="black", alpha=0.6, pad=2, lw=0))
    ax.set_xticks([])
    ax.set_yticks([])


def mask_fit_overlay(img: np.ndarray, fits: Sequence[DropFit], fig_path: Path | str, title: str) -> Path:
    """Single-image QA overlay: GT mask contour, baseline, local circles, tangents, θ text."""
    fig, ax = plt.subplots(figsize=(5.5, 5.8))
    draw_mask_fit(ax, img, fits, fontsize=9)
    ax.set_title(title, fontsize=10, color=viz.INK)
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px, image coords)")
    fig.tight_layout()
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=viz.DPI)
    plt.close(fig)
    return fig_path


def mask_fit_grid(
    images: Sequence[np.ndarray], fits: Sequence[Sequence[DropFit]], titles: Sequence[str],
    fig_path: Path | str, *, ncols: int = 5, suptitle: str = "",
) -> Path:
    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.4, nrows * 3.5 + 0.6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, img, f, t in zip(axes.flat, images, fits, titles):
        ax.axis("on")
        draw_mask_fit(ax, img, f, fontsize=6.5)
        ax.set_title(t, fontsize=8, color=viz.INK)
    if suptitle:
        fig.suptitle(suptitle, fontsize=12, color=viz.INK)
    fig.tight_layout()
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=viz.DPI)
    plt.close(fig)
    return fig_path


def draw_measurement(ax: plt.Axes, img: np.ndarray, res, *, true_contour: np.ndarray | None = None,
                     true_theta: tuple[float, float] | None = None, fontsize: float = 8, zoom: bool = True) -> None:
    """Image + true contour (red) + detected contour (cyan) + baseline (yellow) + tangents (white)."""
    H = img.shape[0]
    ax.imshow(img)
    if true_contour is not None:
        c = to_image_coords(np.vstack([true_contour, true_contour[:1]]), H)
        ax.plot(c[:, 0], c[:, 1], color=viz.TRUE_CONTOUR, lw=1.0)
    a = np.radians(res.tilt_deg)
    u = np.array([np.cos(a), np.sin(a)])
    for f in res.fits:
        c = to_image_coords(np.vstack([f.contour, f.contour[:1]]), H)
        ax.plot(c[:, 0], c[:, 1], color=viz.DETECTED_CONTOUR, lw=0.8, ls=(0, (3, 2)))
        pts = [np.array(p) for p in (res.contact_L, res.contact_R) if np.all(np.isfinite(p))]
        if pts:  # the measured baseline through the contact points
            mid = np.mean(pts, axis=0)
            half = 0.5 * f.baseline.length + 0.3 * max(f.baseline.length, 30)
            b = to_image_coords(np.array([mid - half * u, mid + half * u]), H)
            ax.plot(b[:, 0], b[:, 1], color=viz.BASELINE, lw=1.0)
        for side, th, cp in (("L", res.theta_L, res.contact_L), ("R", res.theta_R, res.contact_R)):
            if not np.isfinite(th):
                continue
            t = np.radians(th)
            d_local = np.array([np.cos(t), np.sin(t)]) if side == "L" else np.array([-np.cos(t), np.sin(t)])
            d = np.array([u[0] * d_local[0] - u[1] * d_local[1], u[1] * d_local[0] + u[0] * d_local[1]])
            L = 0.6 * max(f.height_px, 15)
            s_ = to_image_coords(np.array([cp, np.asarray(cp) + L * d]), H)
            ax.plot(s_[:, 0], s_[:, 1], color="white", ls="--", lw=1.0)
            ax.plot(s_[0, 0], s_[0, 1], "o", ms=3, color=viz.BASELINE)
        if zoom:
            lo, hi = c.min(0), c.max(0)
            span = 0.5 * max(hi - lo) * 1.5 + 15
            mid_ = (lo + hi) / 2
            ax.set_xlim(mid_[0] - span, mid_[0] + span)
            ax.set_ylim(mid_[1] + span, mid_[1] - span)
    lines = []
    for s, t in (("L", res.theta_L), ("R", res.theta_R)):
        txt = f"θ̂_{s} {t:6.2f}°" if np.isfinite(t) else f"θ̂_{s}   ✕   "
        if true_theta is not None:
            tt = true_theta[0 if s == "L" else 1]
            txt += f"  θ {tt:6.2f}°" + (f"  Δ {t - tt:+.2f}°" if np.isfinite(t) else "")
        lines.append(txt)
    ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes, va="top", ha="left", color="white",
            fontsize=fontsize, family="monospace", bbox=dict(fc="black", alpha=0.6, pad=2, lw=0))
    ax.set_xticks([])
    ax.set_yticks([])


def measure_overlay(img: np.ndarray, res, fig_path: Path | str, *, true_contour=None, true_theta=None) -> Path:
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    draw_measurement(ax, img, res, true_contour=true_contour, true_theta=true_theta, fontsize=9)
    ttl = "measurement" if true_theta is None else f"θ true {true_theta[0]:.1f}°/{true_theta[1]:.1f}° vs θ̂"
    ax.set_title(f"{ttl} (baseline: {res.baseline_source})", fontsize=10)
    fig.tight_layout()
    fig_path = Path(fig_path)
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=viz.DPI)
    plt.close(fig)
    return fig_path
