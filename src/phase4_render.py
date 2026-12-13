r"""Phase 4 — render synthetic droplet photos from the Phase 3 analytic conditions.

    contours.parquet ──► cond/<id>.png (arc ∪ substrate line, exact θ_L, θ_R)
                               │
                               ▼            SD 1.5 + fine-tuned ControlNet (+ optional UNet LoRA)
    "photo of a water droplet  ┌──────────────────────────────────────────────┐
     on a surface, side view" ─►  UniPC, fp16, fixed seed per contour id     │
                               └──────────────────────────────────────────────┘
                                                │
                                                ▼
          outputs/phase4/<variant>/img/<id>.png  +  meta_<shard>.jsonl  (θ labels carried over
          unchanged; prompt, negative, seed, steps, guidance, conditioning scale, checkpoint)

    The label is NOT assumed to survive rendering: Phase 5 re-measures θ on every image.

    Sharding: ids [start, stop) are split round-robin over --nshards processes (one per GPU);
    an id whose PNG already exists is skipped, so a killed run resumes where it stopped.

Usage (repo root):
  python -m src.phase4_render --config configs/phase4_render.yaml --variant cn --start 0 --stop 2000 \
      --shard 0 --nshards 2 --device cuda:0
  python -m src.phase4_render --config configs/phase4_render.yaml --variant cn --figures
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from src import viz

FIG = Path("figures/phase4")


def load_pipe(cfg: dict, vcfg: dict, device: str):
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, UniPCMultistepScheduler

    cn = ControlNetModel.from_pretrained(vcfg["controlnet"], torch_dtype=torch.float16)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        cfg["base_model"], controlnet=cn, torch_dtype=torch.float16, safety_checker=None,
        requires_safety_checker=False)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
    if vcfg.get("lora"):
        pipe.load_lora_weights(vcfg["lora"])
        pipe.fuse_lora(lora_scale=vcfg.get("lora_scale", 1.0))
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing()          # decode the batch one image at a time (diffusers ≥ 0.40 API)
    return pipe.to(device)


def vram(device: str) -> str:
    i = torch.device(device).index or 0
    return f"VRAM {torch.cuda.memory_allocated(i) / 2**30:.2f} GiB, peak {torch.cuda.max_memory_allocated(i) / 2**30:.2f} GiB"


def render(cfg: dict, variant: str, start: int, stop: int, shard: int, nshards: int, device: str,
           reverse: bool = False) -> None:
    """reverse=True walks the shard from its end: a second GPU can help with a shard, the two meet in the middle
    (ids already on disk are skipped batch by batch; seeds depend only on the id, so outputs do not change)."""
    vcfg = cfg["variants"][variant]
    df = pd.read_parquet(cfg["contours"]).iloc[start:stop]
    df = df.iloc[shard::nshards]
    out = Path(cfg["out_root"]) / variant
    (out / "img").mkdir(parents=True, exist_ok=True)
    todo = df[[not (out / "img" / f"{i}.png").exists() for i in df.id]]
    print(f"[{variant} shard {shard}/{nshards}] {len(df)} ids in range, {len(todo)} to render on {device}", flush=True)
    if not len(todo):
        return
    pipe = load_pipe(cfg, vcfg, device)
    print(f"pipeline loaded; {vram(device)}", flush=True)
    g = cfg["generation"]
    bs = g["batch_size"]
    meta_f = open(out / f"meta_{start}_{stop}_s{shard}{'_rev' if reverse else ''}.jsonl", "a")
    t0, done = time.time(), 0
    rows = list(todo.itertuples(index=False))
    if reverse:
        rows = rows[::-1]
    for k in range(0, len(rows), bs):
        batch = [r for r in rows[k:k + bs] if not (out / "img" / f"{r.id}.png").exists()]
        if not batch:              # another worker got here first (the two walkers have met) → stop
            break
        ctrls = [Image.open(r.cond_path).convert("RGB") for r in batch]
        seeds = [int(cfg["seed_base"]) + int(r.id[1:]) for r in batch]
        gens = [torch.Generator(device).manual_seed(s) for s in seeds]
        with torch.inference_mode():
            ims = pipe([g["prompt"]] * len(batch), image=ctrls, negative_prompt=[g["negative_prompt"]] * len(batch),
                       num_inference_steps=g["steps"], guidance_scale=g["guidance"],
                       controlnet_conditioning_scale=g["cond_scale"], generator=gens,
                       width=512, height=512).images
        for r, im, s in zip(batch, ims, seeds):
            im.save(out / "img" / f"{r.id}.png")
            meta_f.write(json.dumps({
                "id": r.id, "theta_L": float(r.theta_L), "theta_R": float(r.theta_R), "family": r.family,
                "seed": s, "prompt": g["prompt"], "negative_prompt": g["negative_prompt"], "steps": g["steps"],
                "guidance": g["guidance"], "cond_scale": g["cond_scale"], "controlnet": vcfg["controlnet"],
                "lora": vcfg.get("lora"), "variant": variant, "scheduler": "UniPC", "dtype": "fp16"}) + "\n")
        meta_f.flush()
        done += len(batch)
        if (k // bs) % 10 == 0 or done == len(rows):
            el = time.time() - t0
            print(f"{done}/{len(rows)}  {el / done:.2f}s/img  eta {(len(rows) - done) * el / done / 60:.1f} min  {vram(device)}",
                  flush=True)
    print(f"finished {done} images in {(time.time() - t0) / 60:.1f} min", flush=True)


def figures(cfg: dict, variant: str, seed: int = 0) -> None:
    """16 renders: condition overlay (red) on the generated photo, with the analytic θ in the title."""
    FIG.mkdir(parents=True, exist_ok=True)
    out = Path(cfg["out_root"]) / variant / "img"
    df = pd.read_parquet(cfg["contours"])
    have = df[[(out / f"{i}.png").exists() for i in df.id]]
    if not len(have):
        print("no images yet")
        return
    # spread over θ: sort by mean θ and take evenly spaced rows
    have = have.assign(tm=(have.theta_L + have.theta_R) / 2).sort_values("tm")
    pick = have.iloc[np.linspace(0, len(have) - 1, 16).round().astype(int)]
    fig, axes = plt.subplots(4, 8, figsize=(24, 12.6))
    for j, r in enumerate(pick.itertuples()):
        a_c, a_g = axes[(j // 8) * 2, j % 8], axes[(j // 8) * 2 + 1, j % 8]
        im = np.asarray(Image.open(out / f"{r.id}.png").convert("RGB"))
        cond = np.asarray(Image.open(r.cond_path).convert("L")) > 127
        a_c.imshow(im)
        a_g.imshow(im)
        ov = np.zeros((*cond.shape, 4))
        ov[cond] = (1, 0, 0, 1)
        a_g.imshow(ov)
        a_c.set_title(f"{r.id}  θL={r.theta_L:.0f}°  θR={r.theta_R:.0f}°", fontsize=9)
        for a in (a_c, a_g):
            a.set_xticks([]), a.set_yticks([])
    axes[0, 0].set_ylabel("generated"), axes[1, 0].set_ylabel("+ condition (red)")
    axes[2, 0].set_ylabel("generated"), axes[3, 0].set_ylabel("+ condition (red)")
    fig.suptitle(f"Phase 4 renders ({variant}): analytic condition → SD1.5 + ControlNet; spread over θ = 10°…170°; "
                 f"n rendered = {len(have)}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / f"phase4_samples_grid_{variant}.png", dpi=110)
    plt.close(fig)
    # zoomed crops around the drop: condition | generated | overlay for 6 cases
    pick6 = pick.iloc[np.linspace(0, len(pick) - 1, 6).round().astype(int)]
    fig, axes = plt.subplots(3, 6, figsize=(18, 9.4))
    for j, r in enumerate(pick6.itertuples()):
        im = np.asarray(Image.open(out / f"{r.id}.png").convert("RGB"))
        cond_rgb = np.asarray(Image.open(r.cond_path).convert("RGB"))
        cond = cond_rgb[..., 0] > 127
        w, h = r.bbox_x1 - r.bbox_x0, r.bbox_y1 - r.bbox_y0
        s = 0.8 * max(w, h) + 10
        cx, cy = (r.bbox_x0 + r.bbox_x1) / 2, (r.bbox_y0 + r.bbox_y1) / 2
        x0, x1 = int(max(cx - s, 0)), int(min(cx + s, 512))
        y0, y1 = int(max(cy - s, 0)), int(min(cy + s, 512))
        ov = im.copy()
        ov[cond] = (255, 0, 0)
        for i, a in enumerate((cond_rgb, im, ov)):
            axes[i, j].imshow(a[y0:y1, x0:x1])
            axes[i, j].set_xticks([]), axes[i, j].set_yticks([])
        axes[0, j].set_title(f"{r.id}: θL={r.theta_L:.1f}°, θR={r.theta_R:.1f}°", fontsize=10)
    for i, lab in enumerate(("condition", "generated", "overlay")):
        axes[i, 0].set_ylabel(lab, fontsize=11)
    fig.suptitle(f"Phase 4 ({variant}): zoom on the drop — does the rendered boundary follow the analytic contour?",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / f"phase4_zoom_{variant}.png", dpi=120)
    plt.close(fig)
    print(f"wrote figures for {variant} ({len(have)} images)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/phase4_render.yaml"))
    ap.add_argument("--variant", default="cn")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=2000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--reverse", action="store_true", help="walk the shard from its end (helper GPU)")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.figures:
        figures(cfg, args.variant)
    else:
        render(cfg, args.variant, args.start, args.stop, args.shard, args.nshards, args.device, args.reverse)


if __name__ == "__main__":
    main()
