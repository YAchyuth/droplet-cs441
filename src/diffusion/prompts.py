"""Prompt bank describing D0-like photos (front-lit, transparent sessile drops).

What D0 looks like (Phase 1/3 figures), and how each attribute enters the prompt::

    ┌────────────────────────────────┐
    │  blurred backdrop: colourful   │ ← BACKDROPS  (rings, shapes, colour blocks, solid, bokeh, checker)
    │  bokeh / printed pattern       │
    │          ╭──────╮              │ ← the drop: transparent, refracts the backdrop
    │         ╱ ░▒▓▒░  ╲   specular  │   upside-down, specular highlight on top
    │ ═══════●══════════●═══════════ │ ← SUBSTRATES (concrete, mortar, metal, painted, glass, ...)
    │  substrate seen edge-on        │
    └────────────────────────────────┘

    prompt   = TEMPLATE.format(substrate, backdrop, lighting)
    negative = NEGATIVE   (multiple drops, opaque/milky drop, cartoon, text, ...)

Each sampled prompt also returns its tags so they can be stored in meta.json.
"""

from __future__ import annotations

import numpy as np

TEMPLATE = ("macro photo, side view of one clear colorless water droplet on {substrate}, droplet refracts "
            "the background, {backdrop}, {lighting}, sharp focus, shallow depth of field")

# (description, weight). Weights follow what D0 shows (AK review 2026-10-28, review_real_d0.png):
# mostly concrete edges, rusty/dark metal plates, painted sheet edges, some glass.
SUBSTRATES = {
    "concrete": ("a rough grey concrete block edge", 0.35),
    "mortar": ("a grey cement mortar surface", 0.10),
    "rusty_metal": ("a rusty corroded metal plate edge", 0.10),
    "metal": ("a dark metal plate edge", 0.15),
    "painted": ("a painted metal sheet edge", 0.10),
    "glass": ("a thin clear glass slide", 0.10),
    "polymer": ("a smooth polymer sheet edge", 0.10),
}
# D0 backdrops: blurred concentric rings, large shapes, colour blocks, solid colours, some checkerboard
BACKDROPS = {
    "rings": ("blurred black and white concentric rings background", 0.20),
    "shapes": ("blurred large black and white shapes background", 0.15),
    "blocks": ("blurred colourful geometric colour blocks background", 0.15),
    "solid": ("plain blurred {colour} background", 0.30),
    "bokeh": ("blurred colourful background", 0.10),
    "checker": ("blurred black and white checkerboard background", 0.10),
}
COLOURS = ["grey", "green", "teal", "dark blue", "black", "yellow", "orange"]
LIGHTING = ["soft front lighting", "natural daylight", "bright studio lighting"]

NEGATIVE = ("multiple droplets, colored liquid, green liquid, purple liquid, opaque droplet, milky droplet, cone, "
            "object, cartoon, illustration, painting, 3d render, text, watermark, logo, deformed, low quality")


def _pick(rng: np.random.Generator, bank: dict) -> str:
    keys = list(bank)
    w = np.array([bank[k][1] for k in keys], float)
    return keys[rng.choice(len(keys), p=w / w.sum())]


def sample_prompt(rng: np.random.Generator) -> tuple[str, str, dict]:
    """(prompt, negative_prompt, tags) for one image; substrate and backdrop drawn by D0-matched weights."""
    sub, bd = _pick(rng, SUBSTRATES), _pick(rng, BACKDROPS)
    colour = COLOURS[rng.integers(len(COLOURS))]
    light = LIGHTING[rng.integers(len(LIGHTING))]
    backdrop = BACKDROPS[bd][0].format(colour=colour)
    prompt = TEMPLATE.format(substrate=SUBSTRATES[sub][0], backdrop=backdrop, lighting=light)
    return prompt, NEGATIVE, {"substrate": sub, "backdrop": bd, "colour": colour, "lighting": light}
