"""Random drop geometry with exact labels: one contour.npy + meta.json per sample.

    rng ──► θ_L ~ U[θ_min, θ_max]      (theta_prior = pooled_uniform; see draw_shape)
       ──► family ~ Cat(p | θ_L)      circle | two_arc | ellipse | parabola (θ < 85° only)
       ──► θ_R = θ_L (symmetric)  or  θ_L + δ, δ ~ U[−Δ, Δ] reflected into range (two_arc)
       ──► ellipse k                  (the shape above is fixed from here on)
       ──► base width w ~ U[range]·W, or log-normal (D0-matched), tilt α ~ N(0, σ) clipped
           w widened if needed so the drop is ≥ min_height_px tall (never shrunk below it)
       ──► origin O (contact midpoint): substrate height and x chosen so the
           whole drop + margin fits in the W×H frame; otherwise shrink the
           width range and retry (θ is never redrawn: no high-θ rejection bias)
       ──► contour = transform(profile.contour(), α, O)    (math coords, y up, px)

    ┌──────────── W ────────────┐
    │                           │
    │          .-''-.           │   meta.json holds θ_L, θ_R (analytic, relative to the
    │      ───●──O───●───       │   substrate), α, O, contact points, baseline endpoints,
    │                           │   family params, image size, seed.
    └───────────────────────────┘
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from src.geometry.circle import circle_profile
from src.geometry.ellipse import ellipse_profile
from src.geometry.parabola import parabola_profile
from src.geometry.profile import DropProfile
from src.geometry.tilt import Baseline, transform
from src.geometry.two_arc import two_arc_profile

GENERATOR = "dropca.geometry.sampler v0.1"
COORDS = "math: x right, y up, px; pixel (col c, row r) center = (c, H-1-r)"


@dataclass
class DropMeta:
    sample_id: str
    family: str
    theta_L: float  # degrees, relative to the substrate (analytic)
    theta_R: float
    tilt_deg: float
    base_width_px: float
    height_px: float
    image_W: int
    image_H: int
    origin: list[float]  # contact-line midpoint
    contact_L: list[float]
    contact_R: list[float]
    baseline: list[list[float]]  # substrate endpoints at x = 0 and x = W − 1
    params: dict
    seed: list[int]
    n_arc: int = 0  # contour[:n_arc] is the drop–gas arc (CP_R → apex → CP_L); the rest is the base
    contour_path: str = "contour.npy"
    coords: str = COORDS
    generator: str = GENERATOR
    # filled by later stages (render / diffusion), kept here so every sidecar has one schema
    render: dict = field(default_factory=dict)


def _reflect(x: float, lo: float, hi: float) -> float:
    while not lo <= x <= hi:
        x = 2 * lo - x if x < lo else 2 * hi - x
    return x


def draw_shape(rng: np.random.Generator, cfg: dict) -> dict:
    """Family and angles (the labels). Drawn once per sample and never redrawn.

    theta_prior = "pooled_uniform": θ_L ~ U[θ_min, θ_max] first, then the family among
        those that can make that θ (parabola only below parabola_theta_max), with the
        configured weights renormalised. The pooled θ histogram is flat.
    theta_prior = "per_family": family first, then θ uniform over that family's range
        (pooled histogram has extra mass where the parabola lives).
    """
    lo, hi = cfg["theta_range"]
    p_max = min(hi, cfg["parabola_theta_max"])
    fams = list(cfg["families"])
    weights = np.array([cfg["families"][f] for f in fams], float)
    if cfg["theta_prior"] == "pooled_uniform":
        th = rng.uniform(lo, hi)
        ok = np.array([f != "parabola" or th < p_max for f in fams])
        w = weights * ok
        fam = fams[rng.choice(len(fams), p=w / w.sum())]
    elif cfg["theta_prior"] == "per_family":
        fam = fams[rng.choice(len(fams), p=weights / weights.sum())]
        th = rng.uniform(lo, p_max if fam == "parabola" else hi)
    else:
        raise ValueError(f"unknown theta_prior {cfg['theta_prior']!r}")
    shape = {"family": fam, "theta_L": th, "theta_R": th}
    if fam == "ellipse":
        shape["k"] = rng.uniform(*cfg["ellipse_k"])
    if fam == "two_arc":
        d = cfg["two_arc_max_asym"]
        shape["theta_R"] = _reflect(th + rng.uniform(-d, d), lo, hi)
    return shape


def build_profile(shape: dict, w: float) -> DropProfile:
    fam, tL, tR = shape["family"], shape["theta_L"], shape["theta_R"]
    if fam == "parabola":
        return parabola_profile(tL, w / 2)
    if fam == "circle":
        return circle_profile(tL, w / 2)
    if fam == "ellipse":
        return ellipse_profile(tL, w / 2, shape["k"])
    return two_arc_profile(tL, tR, w)


def sample_drop(rng: np.random.Generator, cfg: dict, sample_id: str, seed: list[int]) -> tuple[np.ndarray, DropMeta]:
    """Labels first, then size and placement. If the drop does not fit, only its size
    shrinks (never θ), so tall high-θ drops are not rejected more often than flat ones."""
    W, H = cfg["image_size"]
    m = cfg["margin_px"]
    shape = draw_shape(rng, cfg)
    w_lo, w_hi = (f * W for f in cfg["base_width_frac"])
    logn = cfg.get("base_width_lognormal")  # {median, sigma}: D0-matched sizes (Phase 5)
    shrink = 1.0
    for _ in range(cfg["max_tries"]):
        if logn:
            w = W * np.clip(logn["median"] * np.exp(logn["sigma"] * rng.standard_normal()), *cfg["base_width_frac"])
            w *= shrink
        else:
            w = rng.uniform(w_lo, w_hi)
        prof = build_profile(shape, w)
        h_min = cfg.get("min_height_px", 0.0)
        if prof.height < h_min:  # height ∝ width at fixed θ: widen until the drop is h_min tall
            prof = build_profile(shape, w * h_min / prof.height)
        alpha = float(np.clip(rng.normal(0, cfg["tilt_sigma_deg"]), -cfg["tilt_max_deg"], cfg["tilt_max_deg"]))
        local = transform(prof.contour(cfg["n_arc"], cfg["n_base"]), alpha, (0.0, 0.0))
        x0, y0 = local.min(0)
        x1, y1 = local.max(0)
        oy_lo = max(cfg["substrate_y_frac"][0] * H, m - y0)
        oy_hi = min(cfg["substrate_y_frac"][1] * H, H - 1 - m - y1)
        ox_lo, ox_hi = m - x0, W - 1 - m - x1
        if oy_lo > oy_hi or ox_lo > ox_hi:
            w_hi *= cfg["shrink_factor"]
            w_lo = min(w_lo, w_hi)
            shrink *= cfg["shrink_factor"]
            continue
        origin = np.array([rng.uniform(ox_lo, ox_hi), rng.uniform(oy_lo, oy_hi)])
        return place_profile(prof, alpha, origin, (W, H), sample_id, seed, cfg["n_arc"], cfg["n_base"])
    raise RuntimeError(f"could not place a drop in {cfg['max_tries']} tries; check sampler config")


def place_profile(
    prof: DropProfile, alpha: float, origin: np.ndarray, size: tuple[int, int], sample_id: str, seed: list[int],
    n_arc: int, n_base: int,
) -> tuple[np.ndarray, DropMeta]:
    """Profile frame → image math coords (rotate by α about the contact midpoint, move it to origin)."""
    W, H = size
    origin = np.asarray(origin, float)
    contour = transform(prof.contour(n_arc, n_base), alpha, origin)
    cL, cR = transform(prof.contacts, alpha, origin)
    meta = DropMeta(
        sample_id=sample_id, family=prof.family, theta_L=float(prof.theta_L), theta_R=float(prof.theta_R),
        tilt_deg=float(alpha), base_width_px=float(prof.base_width), height_px=float(prof.height),
        image_W=W, image_H=H, origin=origin.tolist(), contact_L=cL.tolist(), contact_R=cR.tolist(),
        baseline=Baseline(origin, alpha).endpoints(W).tolist(),
        params={k: float(v) for k, v in prof.params.items()}, seed=list(seed), n_arc=n_arc,
    )
    return contour, meta


def save_sample(out_dir: Path, contour: np.ndarray, meta: DropMeta) -> Path:
    d = Path(out_dir) / meta.sample_id
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / meta.contour_path, contour.astype(np.float64))
    (d / "meta.json").write_text(json.dumps(asdict(meta), indent=2))
    return d


def load_sample(sample_dir: Path) -> tuple[np.ndarray, dict]:
    d = Path(sample_dir)
    meta = json.loads((d / "meta.json").read_text())
    return np.load(d / meta["contour_path"]), meta

