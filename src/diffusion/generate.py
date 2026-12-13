r"""ControlNet rendering of exact contours (Phase 5a, zero-shot).

    Phase 3 maps (exact geometry)            SD 1.5 + ControlNet (canny), fp16
    ┌────────────┐                           ┌────────────────────────────┐
    │   .-''-.   │  edge ∪ baseline          │  realistic droplet photo   │
    │  /      \  │ ───────────────────────►  │  whose drop should follow  │
    │ ═●══════●═ │  white on black, RGB      │  the white edges exactly   │
    └────────────┘  "control image"          └────────────────────────────┘
                         ▲
                prompt + negative prompt, seed, conditioning scale, guidance, steps
                (all stored in the sidecar meta.json; θ_L, θ_R carried over unchanged)

Whether the generated drop still has θ_L, θ_R is NOT assumed: Phase 4 measures it (Δθ).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def control_image(sample_dir: Path, kind: str) -> Image.Image:
    """RGB control image from a Phase 3 sample. kind: 'canny' (edge ∪ baseline) or 'mask'."""
    d = Path(sample_dir)
    if kind == "canny":
        edge = np.asarray(Image.open(d / "edge.png"), np.float32)
        base = np.asarray(Image.open(d / "baseline.png"), np.float32)
        m = np.maximum(edge, base)
    elif kind == "mask":
        m = np.asarray(Image.open(d / "mask.png"), np.float32)
    else:
        raise ValueError(kind)
    m = np.clip(m, 0, 255).astype(np.uint8)
    return Image.fromarray(np.repeat(m[..., None], 3, axis=2))


def vram(device: str) -> str:
    i = torch.device(device).index or 0
    return (f"VRAM {torch.cuda.memory_allocated(i) / 2**30:.2f} GiB allocated, "
            f"{torch.cuda.max_memory_allocated(i) / 2**30:.2f} GiB peak")


def load_pipeline(cfg: dict, device: str):
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler

    controlnet = ControlNetModel.from_pretrained(cfg["controlnet"], torch_dtype=torch.float16)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        cfg["base_model"], controlnet=controlnet, torch_dtype=torch.float16, safety_checker=None,
        requires_safety_checker=False)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


@torch.inference_mode()
def generate(pipe, control: Image.Image, prompt: str, negative: str, *, seed: int, cond_scale: float,
             guidance: float, steps: int, device: str) -> Image.Image:
    g = torch.Generator(device=device).manual_seed(seed)
    out = pipe(prompt, image=control, negative_prompt=negative, num_inference_steps=steps,
               guidance_scale=guidance, controlnet_conditioning_scale=cond_scale, generator=g,
               width=control.width, height=control.height)
    return out.images[0]


def write_sidecar(path: Path, geom_meta: dict, gen: dict) -> None:
    """meta.json for a generated image: the geometry labels + every generation setting (WORKFLOW §5)."""
    meta = dict(geom_meta)
    meta["render"] = gen
    Path(path).write_text(json.dumps(meta, indent=2))
