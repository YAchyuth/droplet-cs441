"""Classic shadowgraph renderer, used for the silhouette baseline (no diffusion).

A back-lit goniometer image built only from the conditioning maps, so θ is exact::

    ┌──────────────────────────────┐  background: bright backlight with a vertical
    │ ░░░░░░░░░░░░░░░░░░░░░░░░░░░░ │  gradient and radial vignetting
    │ ░░░░░░░░ ▄▄████▄▄ ░░░░░░░░░░ │
    │ ░░░░░░ ██████○█████ ░░░░░░░░ │  drop: dark silhouette (mask) with the lens
    │ ▓▓▓▓▓▓▓▓▀▀▀▀▀▀▀▀▀▀▀▓▓▓▓▓▓▓▓▓ │  highlight ○ (Gaussian near the drop center)
    │ ▓▓▓▓▓▓▓▓▓ ▒▒▒▒▒▒▒ ▓▓▓▓▓▓▓▓▓▓ │  substrate: darker band below the baseline,
    └──────────────────────────────┘  reflection: mirrored drop, darkening it

    I = lerp(bg, sub, below)                      below = clip(0.5 − height, 0, 1)
    I = lerp(I, drop, reflection)
    I = lerp(I, drop + highlight, mask)
    I = gaussian_blur(I, σ_blur) + N(0, σ_noise), clip, gamma → 8-bit gray → RGB

All random choices come from ``sample_render_params(rng, cfg)`` and are stored in
meta["render"] so every image can be reproduced exactly.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from src.render.conditioning import ConditioningMaps, pixel_centers


def sample_render_params(rng: np.random.Generator, cfg: dict) -> dict:
    """Draw one set of B0 appearance parameters from the ranges in ``cfg`` (the `classic` block)."""
    return {k: float(rng.uniform(*v)) for k, v in cfg["ranges"].items()}


def render_classic(maps: ConditioningMaps, meta: dict, params: dict, rng: np.random.Generator, *,
                   fig_path: Path | str | None = None, contour: np.ndarray | None = None) -> np.ndarray:
    """B0 render, uint8 (H, W, 3). ``rng`` drives only the sensor noise."""
    H, W = maps.mask.shape
    q = pixel_centers(W, H)
    xn = (q[:, 0] / (W - 1) - 0.5).reshape(H, W)
    yn = (q[:, 1] / (H - 1) - 0.5).reshape(H, W)
    bg = params["bg_level"] * (1 + params["bg_gradient"] * yn)
    bg *= 1 - params["vignette"] * (xn**2 + yn**2) / 0.5

    a = np.radians(meta["tilt_deg"])
    n = np.array([-np.sin(a), np.cos(a)])
    height = ((q - np.asarray(meta["origin"])) @ n).reshape(H, W)
    below = np.clip(0.5 - height, 0, 1)
    img = bg * (1 - below) + params["sub_level"] * below

    drop = params["drop_level"]
    refl = np.clip(maps.reflection * params["reflection_gain"], 0, 1)
    img = img * (1 - refl) + drop * refl

    # lens highlight: bright blob centered at the drop's area centroid, clipped to the drop
    m = maps.mask
    if m.sum() > 0:
        cy, cx = (np.indices(m.shape) * m).reshape(2, -1).sum(1) / m.sum()
        s = params["highlight_sigma"] * max(meta["height_px"], 4.0)
        hl = params["highlight_gain"] * np.exp(-(((np.arange(W) - cx) ** 2)[None, :] +
                                                 ((np.arange(H) - cy) ** 2)[:, None]) / (2 * s**2))
    else:
        hl = 0.0
    img = img * (1 - m) + (drop + hl) * m
    if maps.needle is not None:
        img = img * (1 - maps.needle) + params["drop_level"] * maps.needle

    img = gaussian_filter(img, params["blur_sigma"])
    img = img + rng.normal(0, params["noise_sigma"], img.shape)
    img = np.clip(img, 0, 1) ** params["gamma"]
    out = np.repeat(np.round(img * 255).astype(np.uint8)[..., None], 3, axis=2)
    if fig_path is not None:
        from src.viz.render_plots import conditioning_panel

        conditioning_panel(contour, meta, maps, out, fig_path)
    return out
