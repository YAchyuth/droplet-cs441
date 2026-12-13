r"""Phase 3 — analytic droplet contours with exactly known contact angles (θ_L, θ_R).

Secant-circle model (CLAUDE.md §3), profile frame: substrate y = 0, y up, px::

                 apex (height H)
              ___---●---___
           .-'      |      '-.
          /         | R       \           circle centre O = (0, −b)
         |          O──────────|          b = signed distance centre → substrate,
    ─────●──────────┼──────────●─────         positive when O is BELOW the line
       CP_L  θ_L    b    θ_R  CP_R        cos θ = b / R      θ = arccos(b / R)
         x = −√(R²−b²)    x = +√(R²−b²)   H = R − b

    θ < 90°  ⇔  b > 0 (centre below the substrate)
    θ > 90°  ⇔  b < 0 (centre above the substrate, the drop overhangs its contact points)

Asymmetric drop (``two_arc``, tilted plate): two circular arcs, one per side, each with its
own (R_side, b_side = R_side·cos θ_side). Both arcs have a horizontal tangent at the shared apex
(so both centres lie on x = x_apex and both reach the same height H), the left arc ends at
CP_L and the right arc at CP_R on the substrate::

              apex (x_a, H)
          .-''''●''''-.            R_side = H / (1 − cos θ_side)
     R_L .'     |     '. R_R       a_side = R_side · sin θ_side   (contact ↔ apex, along x)
        /       |       \          H = w / (cot(θ_L/2) + cot(θ_R/2)),   w = a_L + a_R
    ───●────────┼────────●───      θ_L = θ_R  →  exactly the secant circle (unit-tested)
     CP_L               CP_R

Sampling (labels first, then nuisance parameters; θ is never redrawn, so tall high-θ drops are
not rejected more often than flat ones)::

    θ_L ~ U[10°, 170°]
    symmetric (40 %): circle, θ_R = θ_L        asymmetric (60 %): two_arc, θ_R = θ_L + U[−30°, 30°]
                                                                 reflected into [10°, 170°]
    size s = max(bbox w, bbox h) ~ log-normal fitted to real D0-train drops (×512/448), clipped p2–p98
    apex height ≥ 12 px (widen),   substrate height ~ empirical real base rows + N(0, 4 px)
    tilt α ~ N(0, 1.5°) clipped ±5° (drop + substrate rotate together; θ is relative to the substrate)
    does not fit the 512² canvas with an 8 px margin? → shrink s only (×0.9) and retry

Per contour (512² canvas, math coords y up; pixel (c, r) centre = (c, 511 − r)) it writes

    cond/<id>.png        condition = arcs (1.5 px) ∪ substrate line   ← src.phase2_controlnet.render_condition,
                                                                       the SAME function as the real pairs
    mask/<id>.png        anti-aliased filled drop (0.5 iso-line = contour)
    contour/<id>.npy     closed CCW contour: arc (CP_R → apex → CP_L) then the base
    silhouette/<id>.png  geometry-only render (no diffusion): flat background / substrate / drop
                         levels, soft highlight, blur, noise
    contours.parquet     one row per id (labels, geometry, paths)

Usage:  python -m src.phase3_contours --config configs/phase3_contours.yaml
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # one BLAS thread per pool worker
    os.environ.setdefault(_v, "1")

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from scipy.ndimage import gaussian_filter
from tqdm import tqdm

from src import viz
from src.geometry import to_image_coords
from src.geometry.circle import circle_profile
from src.geometry.profile import DropProfile
from src.geometry.tilt import transform
from src.geometry.two_arc import two_arc_profile
from src.phase2_controlnet import render_condition
from src.render.conditioning import mask_boundary_error, pixel_centers, signed_distance, to_uint8
from src.viz.plots import style_axes

FIG = Path("figures/phase3")
STATE: dict = {}


# ───────────────────────────── real-drop statistics (size / substrate height) ─────────────────────────────

def real_stats(csv: Path | str, size: int = 512, src_size: int = 448, clip_pct=(2, 98)) -> dict:
    """Log-normal size model and empirical substrate heights of complete D0-train drops, at ``size``.

        size_px   = max(bbox width, bbox height) · size/src_size
        base_y    = substrate height of the drop's lowest row, math coords (y up, from the bottom)
    """
    d = pd.read_csv(csv)
    d = d[(d.split == "train") & (~d.excluded) & d.valid_L & d.valid_R]
    s = size / src_size
    w = (d.bbox_x1 - d.bbox_x0 + 1) * s
    h = (d.bbox_y1 - d.bbox_y0 + 1) * s
    sz = np.maximum(w, h).to_numpy()
    base_row = (d.bbox_y1.to_numpy() + 0.5) * s - 0.5
    lo, hi = np.percentile(sz, clip_pct)
    return {"log_mu": float(np.log(sz).mean()), "log_sigma": float(np.log(sz).std()),
            "size_lo": float(lo), "size_hi": float(hi), "base_y": (size - 1) - base_row,
            "size_px": sz, "hw_ratio": (h / w).to_numpy(), "tilt_deg": d.tilt_deg.to_numpy(), "n": int(len(d))}


# ───────────────────────────── sampling ─────────────────────────────

def _reflect(x: float, lo: float, hi: float) -> float:
    while not lo <= x <= hi:
        x = 2 * lo - x if x < lo else 2 * hi - x
    return x


def draw_shape(rng: np.random.Generator, cfg: dict) -> dict:
    """The labels: family and (θ_L, θ_R) in degrees. Drawn once per sample, never redrawn."""
    lo, hi = cfg["theta_range"]
    th_L = float(rng.uniform(lo, hi))
    if rng.random() < cfg["symmetric_frac"]:
        return {"family": "circle", "symmetric": True, "theta_L": th_L, "theta_R": th_L}
    th_R = _reflect(th_L + float(rng.uniform(-cfg["max_asym_deg"], cfg["max_asym_deg"])), lo, hi)
    return {"family": "two_arc", "symmetric": False, "theta_L": th_L, "theta_R": th_R}


def build_profile(shape: dict, w: float) -> DropProfile:
    """Profile with base width w (contact-line midpoint at x = 0, substrate y = 0)."""
    if shape["family"] == "circle":
        return circle_profile(shape["theta_L"], w / 2)
    return two_arc_profile(shape["theta_L"], shape["theta_R"], w)


def side_params(prof: DropProfile) -> dict:
    """Per-side circle radius R and signed centre depth b = R cos θ (positive: centre below the substrate)."""
    if prof.family == "circle":
        R = prof.params["R"]
        RL = RR = R
        bL = bR = -prof.params["yc"]
    else:
        RL, RR = prof.params["R_L"], prof.params["R_R"]
        bL, bR = RL - prof.height, RR - prof.height  # centres at y = H − R_side
    return {"R_L": float(RL), "R_R": float(RR), "b_L": float(bL), "b_R": float(bR)}


def extent(prof: DropProfile, n: int = 2001) -> tuple[float, float]:
    """(bbox width, bbox height) of the drop in its profile frame (width > base width when θ > 90°)."""
    a = prof.arc(n)
    return float(a[:, 0].max() - a[:, 0].min()), float(prof.height)


def sample_contour(rng: np.random.Generator, cfg: dict, stats: dict, sample_id: str, seed: list[int]):
    """One analytic drop placed on the canvas → (closed contour (N, 2) math coords, meta dict)."""
    S, m = cfg["image_size"], cfg["margin_px"]
    shape = draw_shape(rng, cfg)
    ex, ey = extent(build_profile(shape, 1.0))           # extents scale linearly with w
    size = float(np.clip(np.exp(rng.normal(stats["log_mu"], stats["log_sigma"])), stats["size_lo"], stats["size_hi"]))
    base_y = float(stats["base_y"][rng.integers(len(stats["base_y"]))] + rng.normal(0, cfg["baseline_jitter_px"]))
    alpha = float(np.clip(rng.normal(0, cfg["tilt_sigma_deg"]), -cfg["tilt_max_deg"], cfg["tilt_max_deg"]))
    w_min = cfg["min_height_px"] / ey                       # apex height ≥ min_height_px
    w = max(size / max(ex, ey), w_min)
    n_shrink = 0
    for _ in range(cfg["max_tries"]):
        prof = build_profile(shape, w)
        local = transform(prof.contour(cfg["n_arc"], cfg["n_base"]), alpha, (0.0, 0.0))
        (x0, y0), (x1, y1) = local.min(0), local.max(0)
        oy = base_y
        ok_y = (oy + y0 >= m) and (oy + y1 <= S - 1 - m)
        ok_x = (x1 - x0) <= (S - 1 - 2 * m)
        if ok_x and ok_y:
            ox = float(rng.uniform(m - x0, S - 1 - m - x1))
            break
        if w <= w_min * (1 + 1e-9):                      # cannot shrink further: move the substrate instead
            oy_lo, oy_hi = m - y0, S - 1 - m - y1
            if oy_lo <= oy_hi and ok_x:
                base_y = float(np.clip(base_y, oy_lo, oy_hi))
                continue
            raise RuntimeError(f"{sample_id}: drop at minimum height does not fit")
        w = max(w * cfg["shrink_factor"], w_min)
        n_shrink += 1
    else:
        raise RuntimeError(f"{sample_id}: no placement in {cfg['max_tries']} tries")
    origin = np.array([ox, oy])
    contour = transform(prof.contour(cfg["n_arc"], cfg["n_base"]), alpha, origin)
    cL, cR = transform(prof.contacts, alpha, origin)
    img = to_image_coords(contour, S)
    bw, bh = extent(prof)
    meta = {"id": sample_id, "family": shape["family"], "symmetric": shape["symmetric"],
            "theta_L": float(prof.theta_L), "theta_R": float(prof.theta_R), **side_params(prof),
            "H": float(prof.height), "base_width": float(prof.base_width), "size_px": float(max(bw, bh)),
            "tilt_deg": alpha, "origin_x": float(ox), "origin_y": float(oy),
            "cpL_x": float(cL[0]), "cpL_y": float(cL[1]), "cpR_x": float(cR[0]), "cpR_y": float(cR[1]),
            "bbox_x0": float(img[:, 0].min()), "bbox_y0": float(img[:, 1].min()),
            "bbox_x1": float(img[:, 0].max()), "bbox_y1": float(img[:, 1].max()),
            "n_arc": int(cfg["n_arc"]), "n_shrink": n_shrink, "seed": json.dumps(list(seed))}
    return contour, meta


# ───────────────────────────── rendering ─────────────────────────────

def analytic_mask(contour: np.ndarray, size: int, band: float = 6.0) -> np.ndarray:
    """Anti-aliased filled drop (size, size) float in [0, 1]; 0.5 iso-line = contour.

        mask(p) = clip(½ − sd(p), 0, 1),  sd = signed distance to the closed contour (− inside)
        evaluated only in the contour's bbox ± (band + 2) px: every pixel outside it is farther
        than ``band`` from the contour and outside the drop, i.e. exactly 0 (tested).
    """
    S = size
    img = to_image_coords(contour, S)
    pad = band + 2
    c0, c1 = max(int(np.floor(img[:, 0].min() - pad)), 0), min(int(np.ceil(img[:, 0].max() + pad)), S - 1)
    r0, r1 = max(int(np.floor(img[:, 1].min() - pad)), 0), min(int(np.ceil(img[:, 1].max() + pad)), S - 1)
    rows, cols = np.mgrid[r0:r1 + 1, c0:c1 + 1]
    q = np.c_[cols.ravel(), (S - 1) - rows.ravel()].astype(float)  # pixel centres, math coords
    m = np.zeros((S, S))
    m[r0:r1 + 1, c0:c1 + 1] = np.clip(0.5 - signed_distance(q, contour, step=0.05, band=band), 0, 1).reshape(rows.shape)
    return m


def condition_image(contour: np.ndarray, meta: dict, size: int, width_px: float) -> np.ndarray:
    """(size, size) uint8 condition: the open drop–gas arc ∪ substrate line (shared Phase-2 renderer)."""
    arc = contour[: meta["n_arc"]]
    return render_condition([arc], np.array([meta["origin_x"], meta["origin_y"]]), np.radians(meta["tilt_deg"]),
                            size, width_px)


def _colour(rng: np.random.Generator, lo_hi, tint: float) -> np.ndarray:
    return np.clip(rng.uniform(*lo_hi) + rng.uniform(-tint, tint, 3), 0, 1)


def silhouette(mask: np.ndarray, meta: dict, rng: np.random.Generator, sc: dict) -> np.ndarray:
    """Geometry-only render (no diffusion), RGB uint8::

        ┌───────────────────────────┐  background colour + linear gradient (random direction)
        │          ▄████▄  ◦ highlight (optional, Gaussian, near the apex)
        │ ════════███████═════════  │  drop colour, anti-aliased by the analytic mask
        │▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓▓│  substrate colour below the (tilted) line
        └───────────────────────────┘  then Gaussian blur σ_b and Gaussian noise σ_n
    """
    S = mask.shape[0]
    q = pixel_centers(S, S)
    a = np.radians(meta["tilt_deg"])
    n = np.array([-np.sin(a), np.cos(a)])
    depth = ((q - np.array([meta["origin_x"], meta["origin_y"]])) @ n).reshape(S, S)  # + above the substrate
    c_bg = _colour(rng, sc["bg_level"], sc["tint"])
    c_sub = c_bg
    for _ in range(50):
        c_sub = _colour(rng, sc["sub_level"], sc["tint"])
        if abs(c_sub.mean() - c_bg.mean()) >= sc["min_contrast_bg_sub"]:
            break
    c_drop = c_bg
    for _ in range(50):
        c_drop = _colour(rng, sc["drop_level"], sc["tint"])
        if abs(c_drop.mean() - c_bg.mean()) >= sc["min_contrast_bg_drop"]:
            break
    g = rng.uniform(0, 2 * np.pi)
    ramp = ((q[:, 0] * np.cos(g) + q[:, 1] * np.sin(g)) / S).reshape(S, S)
    bg = c_bg[None, None] + rng.uniform(*sc["gradient"]) * (ramp - ramp.mean())[..., None]
    sub_a = np.clip(0.5 - depth, 0, 1)[..., None]
    img = bg * (1 - sub_a) + c_sub[None, None] * sub_a
    drop = np.broadcast_to(c_drop, img.shape).copy()
    if rng.random() < sc["highlight_prob"]:
        arc = np.array([[meta["cpR_x"], meta["cpR_y"]], [meta["cpL_x"], meta["cpL_y"]]])
        apex_h = meta["H"]
        cx = arc[:, 0].mean() + n[0] * 0.7 * apex_h
        cy = arc[:, 1].mean() + n[1] * 0.7 * apex_h
        sig = rng.uniform(*sc["highlight_sigma"]) * max(apex_h, 4.0)
        blob = np.exp(-((q[:, 0] - cx) ** 2 + (q[:, 1] - cy) ** 2) / (2 * sig**2)).reshape(S, S)
        drop = drop + rng.uniform(*sc["highlight_gain"]) * blob[..., None]
    mm = mask[..., None]
    img = img * (1 - mm) + drop * mm
    sb = rng.uniform(*sc["blur_sigma"])
    img = np.stack([gaussian_filter(img[..., k], sb) for k in range(3)], -1)
    img = img + rng.normal(0, rng.uniform(*sc["noise_sigma"]), img.shape)
    return to_uint8(img)


# ───────────────────────────── worker ─────────────────────────────

def _init(cfg: dict, stats: dict) -> None:
    STATE.update(cfg=cfg, stats=stats)


def _one(i: int) -> dict:
    cfg, stats = STATE["cfg"], STATE["stats"]
    out = Path(cfg["out_dir"])
    sid = f"c{i:06d}"
    seed = [cfg["seed"], i]
    contour, meta = sample_contour(np.random.default_rng(seed), cfg, stats, sid, seed)
    S = cfg["image_size"]
    cond = condition_image(contour, meta, S, cfg["edge_width_px"])
    mask = analytic_mask(contour, S, cfg["mask_band_px"])
    sil = silhouette(mask, meta, np.random.default_rng(seed + [1]), cfg["silhouette"])
    paths = {k: out / k / f"{sid}.{ext}" for k, ext in
             (("cond", "png"), ("mask", "png"), ("contour", "npy"), ("silhouette", "png"))}
    Image.fromarray(np.repeat(cond[..., None], 3, axis=2)).save(paths["cond"])
    Image.fromarray(to_uint8(mask)).save(paths["mask"])
    np.save(paths["contour"], contour)
    Image.fromarray(sil).save(paths["silhouette"])
    meta.update({f"{k}_path": str(v) for k, v in paths.items()})
    meta["mask_err_px"] = mask_boundary_error(mask, contour)
    return meta


# ───────────────────────────── figures ─────────────────────────────

def _tangent_segments(r: pd.Series, L: float) -> list[np.ndarray]:
    """White-dashed tangent at each contact point (math coords): θ measured through the liquid."""
    a = np.radians(r.tilt_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    tL, tR = np.radians(r.theta_L), np.radians(r.theta_R)
    dL = rot @ np.array([np.cos(tL), np.sin(tL)])
    dR = rot @ np.array([-np.cos(tR), np.sin(tR)])
    cL, cR = np.array([r.cpL_x, r.cpL_y]), np.array([r.cpR_x, r.cpR_y])
    return [np.array([cL, cL + L * dL]), np.array([cR, cR + L * dR])]


def _crop_box(r: pd.Series, S: int, pad: float = 0.35, min_side: float = 72) -> tuple[float, float, float, float]:
    w, h = r.bbox_x1 - r.bbox_x0, r.bbox_y1 - r.bbox_y0
    side = max(w, h, min_side) * (1 + 2 * pad)
    side = min(side, S)
    cx, cy = 0.5 * (r.bbox_x0 + r.bbox_x1), 0.5 * (r.bbox_y0 + r.bbox_y1)
    lo = -0.5 + side / 2
    cx, cy = float(np.clip(cx, lo, S - 0.5 - side / 2)), float(np.clip(cy, lo, S - 0.5 - side / 2))
    return cx - side / 2, cx + side / 2, cy + side / 2, cy - side / 2  # x0, x1, y_bottom, y_top (imshow)


def fig_contours_25(df: pd.DataFrame, S: int) -> None:
    pick = df.iloc[np.linspace(0, len(df) - 1, 25).astype(int)] if len(df) < 25 else \
        df.sort_values("theta_L").iloc[np.linspace(0, len(df) - 1, 25).astype(int)]
    fig, axes = plt.subplots(5, 5, figsize=(17, 17.6))
    for ax, (_, r) in zip(axes.flat, pick.iterrows()):
        ax.imshow(np.asarray(Image.open(r.cond_path)), cmap="gray")
        c = to_image_coords(np.load(r.contour_path), S)
        ax.plot(*np.vstack([c, c[:1]]).T, color=viz.TRUE_CONTOUR, lw=1.0)
        a = np.radians(r.tilt_deg)
        u = np.array([np.cos(a), np.sin(a)])
        o = np.array([r.origin_x, r.origin_y])
        bl = to_image_coords(np.array([o - 2 * S * u, o + 2 * S * u]), S)
        ax.plot(bl[:, 0], bl[:, 1], color=viz.BASELINE, lw=0.8)
        for seg in _tangent_segments(r, 0.8 * max(r.H, 18)):
            s = to_image_coords(seg, S)
            ax.plot(s[:, 0], s[:, 1], color="white", ls="--", lw=1.2)
            ax.plot(s[0, 0], s[0, 1], "o", ms=3.5, color=viz.BASELINE)
        x0, x1, yb, yt = _crop_box(r, S)
        ax.set_xlim(x0, x1), ax.set_ylim(yb, yt)
        ax.text(0.03, 0.97, f"θ_L = {r.theta_L:.1f}°\nθ_R = {r.theta_R:.1f}°", transform=ax.transAxes, va="top",
                ha="left", fontsize=9, color="white", bbox=dict(facecolor="black", alpha=0.6, pad=2, lw=0))
        ax.set_title(f"{r.id} ({r.family}, tilt {r.tilt_deg:+.1f}°)", fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("x (px, 512² canvas)", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("y (px, image rows)", fontsize=8)
    fig.suptitle("Phase 3: 25 analytic contours (sorted by θ_L) on the condition canvas, zoomed to the drop.\n"
                 "red = exact contour, yellow = substrate line, white dashed = tangent at the contact point "
                 "(analytic θ, measured through the liquid)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(FIG / "phase3_contours_25.png", dpi=viz.DPI)
    plt.close(fig)


def fig_theta_coverage(df: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(8.5, 8.5))
    gs = fig.add_gridspec(4, 4, hspace=0.08, wspace=0.08)
    ax = fig.add_subplot(gs[1:, :3])
    ax_t = fig.add_subplot(gs[0, :3], sharex=ax)
    ax_r = fig.add_subplot(gs[1:, 3], sharey=ax)
    for k, fam in enumerate(("two_arc", "circle")):
        d = df[df.family == fam]
        ax.scatter(d.theta_L, d.theta_R, s=3, alpha=0.4, color=viz.SERIES[k], label=f"{fam} (n = {len(d)})",
                   edgecolors="none")
    ax.set_xlabel("θ_L (deg)"), ax.set_ylabel("θ_R (deg)")
    ax.legend(frameon=False, markerscale=4, loc="upper left")
    bins = np.arange(10, 171, 5)
    ax_t.hist(df.theta_L, bins=bins, color=viz.SERIES[0], edgecolor="white", lw=0.4)
    ax_r.hist(df.theta_R, bins=bins, orientation="horizontal", color=viz.SERIES[1], edgecolor="white", lw=0.4)
    ax_t.axhline(len(df) / len(bins[:-1]), color=viz.INK_MUTED, ls="--", lw=0.8)
    ax_r.axvline(len(df) / len(bins[:-1]), color=viz.INK_MUTED, ls="--", lw=0.8)
    ax_t.set_ylabel("count / 5°"), ax_r.set_xlabel("count / 5°")
    plt.setp(ax_t.get_xticklabels(), visible=False), plt.setp(ax_r.get_yticklabels(), visible=False)
    for a in (ax, ax_t, ax_r):
        style_axes(a)
    ax_t.set_title(f"Phase 3 label coverage: θ_L ~ U[10°, 170°], symmetric 40 %, asymmetric |θ_L − θ_R| ≤ 30°\n"
                   f"(n = {len(df)}; dashed = uniform expectation)", fontsize=10)
    fig.savefig(FIG / "phase3_theta_coverage.png", dpi=viz.DPI, bbox_inches="tight")
    plt.close(fig)


def fig_size_match(df: pd.DataFrame, stats: dict, S: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    syn_h = df.bbox_y1 - df.bbox_y0
    syn_w = df.bbox_x1 - df.bbox_x0
    syn_base = df.origin_y
    panels = [
        (axes[0], df.size_px, stats["size_px"], np.linspace(0, 450, 46), "drop size max(bbox w, h) (px, 512² canvas)",
         "Drop size"),
        (axes[1], syn_h / syn_w, stats["hw_ratio"], np.linspace(0, 1.05, 43), "bbox height / width (–)",
         "Shape: height / width (depends on θ)"),
        (axes[2], syn_base, stats["base_y"], np.linspace(0, 512, 52), "substrate height above the bottom row (px)",
         "Substrate line height"),
    ]
    for ax, syn, real, bins, xl, title in panels:
        ax.hist(real, bins=bins, density=True, color=viz.SERIES[1], alpha=0.6, label=f"real D0 train (n = {len(real)})")
        ax.hist(syn, bins=bins, density=True, histtype="step", lw=1.8, color=viz.SERIES[0],
                label=f"synthetic (n = {len(syn)})")
        ax.set_xlabel(xl), ax.set_ylabel("density")
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=8)
        style_axes(ax)
    fig.suptitle("Phase 3: synthetic drops vs real D0-train drops (complete drops, scaled 448 → 512). "
                 "Size and substrate height are matched; height/width differs because synthetic θ is uniform "
                 "over 10–170° (real θ is centred near 90°).", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG / "phase3_size_match.png", dpi=viz.DPI)
    plt.close(fig)


def _apex_profile(img: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Column profile through the topmost bright pixel (a horizontal piece of an arc) ± 6 px."""
    rows, cols = np.nonzero(img > 127)
    k = np.argmin(rows)
    r, c = int(rows[k]), int(cols[k])
    lo, hi = max(r - 6, 0), min(r + 7, img.shape[0])
    prof = img[lo:hi, c].astype(float) / 255
    off = np.arange(lo, hi) - r
    return np.c_[off, prof], (r, c)


def fig_cond_vs_real(df: pd.DataFrame, real_dir: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    syn = df.iloc[rng.choice(len(df), 5, replace=False)]
    real_files = sorted(real_dir.glob("*_control.png"))
    real = [real_files[i] for i in rng.choice(len(real_files), 5, replace=False)]
    fig = plt.figure(figsize=(18, 12.5))
    gs = fig.add_gridspec(3, 5, height_ratios=[1, 1, 0.8])
    for j in range(5):
        ax = fig.add_subplot(gs[0, j])
        ax.imshow(np.asarray(Image.open(syn.iloc[j].cond_path)))
        ax.set_title(f"synthetic {syn.iloc[j].id}: θ {syn.iloc[j].theta_L:.0f}°/{syn.iloc[j].theta_R:.0f}°", fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
        ax = fig.add_subplot(gs[1, j])
        ax.imshow(np.asarray(Image.open(real[j])))
        ax.set_title(f"real (Phase 2 pair) {real[j].name.split('__')[1].replace('_control.png', '')}", fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
    a0, a1 = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])
    s_img = np.asarray(Image.open(syn.iloc[0].cond_path))[..., 0]
    r_img = np.asarray(Image.open(real[0]))[..., 0]
    s_prof, (sr, sc) = _apex_profile(s_img)
    r_prof, (rr, rc) = _apex_profile(r_img)
    for ax, img, (r0, c0), lab in ((a0, s_img, (sr, sc), "synthetic"), (a1, r_img, (rr, rc), "real")):
        ax.imshow(img[max(r0 - 12, 0):r0 + 13, max(c0 - 12, 0):c0 + 13], cmap="gray", vmin=0, vmax=255,
                  interpolation="nearest")
        ax.set_title(f"{lab}: 25×25 px zoom at the topmost line pixel", fontsize=9)
        ax.set_xlabel("x (px)"), ax.set_ylabel("y (px)")
    ax = fig.add_subplot(gs[2, 2:])
    for k, (p, lab) in enumerate(((s_prof, "synthetic"), (r_prof, "real"))):
        ax.plot(p[:, 0], p[:, 1], "o-", color=viz.SERIES[k], label=lab)
    sw = s_prof[:, 1].sum()
    rw = r_prof[:, 1].sum()
    ax.set_xlabel("offset across the line at its topmost pixel (px)"), ax.set_ylabel("condition value (0–1)")
    ax.set_title(f"Line cross-section: integrated width synthetic {sw:.2f} px vs real {rw:.2f} px (target 1.5 px)",
                 fontsize=10)
    ax.legend(frameon=False)
    style_axes(ax)
    fig.suptitle("Phase 3 conditions (top) use the same renderer, canvas (512²), line width (1.5 px) and substrate "
                 "line as the real Phase 2 training conditions (middle)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / "phase3_cond_vs_real.png", dpi=viz.DPI)
    plt.close(fig)


def fig_silhouettes(df: pd.DataFrame, seed: int) -> None:
    rng = np.random.default_rng(seed + 1)
    pick = df.iloc[rng.choice(len(df), 16, replace=False)]
    fig, axes = plt.subplots(4, 4, figsize=(15, 15.8))
    for ax, (_, r) in zip(axes.flat, pick.iterrows()):
        ax.imshow(np.asarray(Image.open(r.silhouette_path)))
        ax.set_title(f"{r.id}: θ_L {r.theta_L:.0f}°, θ_R {r.theta_R:.0f}°", fontsize=9)
        ax.set_xticks([0, 256, 511]), ax.set_yticks([0, 256, 511])
        ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("x (px)")
    for ax in axes[:, 0]:
        ax.set_ylabel("y (px)")
    fig.suptitle("Phase 3 geometry-only renders (no diffusion; training set (a)): flat background / substrate / drop "
                 "levels, optional highlight, blur, noise — exact analytic silhouettes", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(FIG / "phase3_silhouettes_16.png", dpi=viz.DPI)
    plt.close(fig)


def fig_alignment(df: pd.DataFrame, tol: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    ax.hist(df.mask_err_px, bins=np.linspace(0, max(1.05 * tol, df.mask_err_px.max() * 1.05), 50),
            color=viz.SERIES[0], edgecolor="white", lw=0.4)
    ax.axvline(tol, color=viz.SERIES[1], ls="--", label=f"tolerance {tol:g} px")
    ax.set_xlabel("max distance, mask 0.5 iso-line ↔ analytic contour (px)"), ax.set_ylabel("contours")
    ax.set_title(f"Mask alignment (n = {len(df)}): median {df.mask_err_px.median():.3f} px, "
                 f"max {df.mask_err_px.max():.3f} px")
    ax.legend(frameon=False)
    style_axes(ax)
    ax = axes[1]
    ax.scatter(np.minimum(df.theta_L, df.theta_R), df.mask_err_px, s=3, alpha=0.4, color=viz.SERIES[0],
               edgecolors="none")
    ax.axhline(tol, color=viz.SERIES[1], ls="--")
    ax.set_xlabel("min(θ_L, θ_R) (deg)"), ax.set_ylabel("max iso-line error (px)")
    ax.set_title("Largest at sharp low-θ contact corners (pixel-centre sampling)")
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(FIG / "phase3_alignment.png", dpi=viz.DPI)
    plt.close(fig)


# ───────────────────────────── main ─────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/phase3_contours.yaml"))
    ap.add_argument("--n", type=int, default=None, help="override cfg n (quick runs)")
    ap.add_argument("--figures-only", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.n is not None:
        cfg["n"] = args.n
    p2 = yaml.safe_load(Path(cfg["phase2_config"]).read_text())
    assert p2["resolution"] == cfg["image_size"], "Phase 3 canvas must equal the Phase 2 training resolution"
    assert p2["edge_width_px"] == cfg["edge_width_px"], "Phase 3 line width must equal Phase 2's"
    out = Path(cfg["out_dir"])
    for k in ("cond", "mask", "contour", "silhouette"):
        (out / k).mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    stats = real_stats(cfg["real_drops_csv"], cfg["image_size"], cfg["real_image_size"], cfg["size_clip_pct"])
    print(f"seed = {cfg['seed']}; real drops n = {stats['n']}; size log-normal μ = {stats['log_mu']:.3f}, "
          f"σ = {stats['log_sigma']:.3f}, clip [{stats['size_lo']:.1f}, {stats['size_hi']:.1f}] px")
    pq = out / "contours.parquet"
    t0 = time.time()
    if not args.figures_only:
        with Pool(cfg["workers"], initializer=_init, initargs=(cfg, stats)) as pool:
            rows = list(tqdm(pool.imap(_one, range(cfg["n"]), chunksize=16), total=cfg["n"], desc="contours"))
        df = pd.DataFrame(rows)
        rng = np.random.default_rng(cfg["seed"])
        df.insert(1, "split_syn", np.where(rng.random(len(df)) < cfg["syn_val_frac"], "val", "train"))
        df.to_parquet(pq, index=False)
        print(f"wrote {pq} ({len(df)} rows) in {time.time() - t0:.0f} s")
    df = pd.read_parquet(pq)
    fig_contours_25(df, cfg["image_size"])
    fig_theta_coverage(df)
    fig_size_match(df, stats, cfg["image_size"])
    fig_cond_vs_real(df, Path(cfg["real_conditions_dir"]), cfg["seed"])
    fig_silhouettes(df, cfg["seed"])
    fig_alignment(df, cfg["alignment_tol_px"])
    summ = {"n": len(df), "families": df.family.value_counts().to_dict(),
            "theta_L_minmax": [float(df.theta_L.min()), float(df.theta_L.max())],
            "abs_dtheta_median_asym": float((df.theta_L - df.theta_R).abs()[~df.symmetric].median()),
            "size_px_median": float(df.size_px.median()), "H_median": float(df.H.median()),
            "base_width_median": float(df.base_width.median()),
            "mask_err_px": {"median": float(df.mask_err_px.median()), "p99": float(df.mask_err_px.quantile(0.99)),
                            "max": float(df.mask_err_px.max())},
            "n_shrunk": int((df.n_shrink > 0).sum()), "split_syn": df.split_syn.value_counts().to_dict(),
            "seconds": round(time.time() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
