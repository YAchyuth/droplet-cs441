r"""Phase 2 — boundary-conditioned droplet generator: Stable Diffusion 1.5 + ControlNet.

    real photo (448²) + JPEG mask                   training pair (512²)
    ┌──────────────┐   mask_fit: sub-pixel          ┌──────────────┐   ┌──────────────┐
    │ ░░ ╭──╮ ╭─╮░ │   contour + baseline per drop  │    .--.  .-. │   │ real photo   │
    │ ═══╧══╧═╧═╧═ │ ─────────────────────────────► │ ═══╧══╧══╧═╧ │   │ resized 512  │
    └──────────────┘   arcs (1.5 px) ∪ substrate    └──────────────┘   └──────────────┘
                       line, white on black          condition c         target x0

    training (ControlNet only; SD UNet, VAE, CLIP frozen):
        x0 ─VAE─► z0 ─+ε,t─► z_t ─┐
        c ─► ControlNet ─► residuals ─► UNet ─► ε̂      loss = ‖ε̂ − ε‖²
        "photo of a water droplet on a surface, side view" ─► CLIP ┘

The condition format here is produced by ``render_condition`` and is byte-for-byte the
same function Phase 3 uses for analytic contours (same canvas, same 1.5 px line, same
substrate line), so the generator sees identical-looking inputs at render time.

Splits: pairs come from D0 train (training) and D0 val (held-out monitoring: loss + the
condition | generated | real figure every 500 steps). D0 test is never read here.

Usage (repo root):
  python -m src.phase2_controlnet pairs --config configs/phase2_controlnet.yaml
  python -m src.phase2_controlnet train --config configs/phase2_controlnet.yaml
"""

from __future__ import annotations

import argparse
import json
import random
import re
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image
from tqdm import tqdm

from src import viz
from src.data.d0 import list_d0, load_image, load_mask_gray
from src.data.splits import load_split
from src.measure.mask_fit import fit_mask
from src.render.conditioning import curve_distance, pixel_centers, to_uint8

FIG = Path("figures/phase2")
STATE: dict = {}


# ───────────────────────────── condition rendering (shared with Phase 3) ─────────────────────────────

def scale_pts(p: np.ndarray, s: float) -> np.ndarray:
    """Math coords from one resolution to another, keeping pixel centers aligned: (p + ½)·s − ½."""
    return (np.asarray(p, float) + 0.5) * s - 0.5


def render_condition(arcs: list[np.ndarray], origin: np.ndarray, alpha_rad: float, size: int,
                     width_px: float) -> np.ndarray:
    """Condition image (size, size) uint8: drop–gas arcs ∪ substrate line, anti-aliased, white on black.

        arcs      list of open polylines (math coords at ``size`` resolution, y up)
        origin    a point on the substrate line (math coords);  alpha_rad = line tilt
        value(p)  = max( clip(w/2 + ½ − d_arc(p), 0, 1),  clip(w/2 + ½ − |n·(p − O)|, 0, 1) )
    """
    q = pixel_centers(size, size)
    edge = np.zeros(size * size)
    for arc in arcs:
        d = curve_distance(q, arc, closed=False, step=0.05, band=4.0)
        edge = np.maximum(edge, np.clip(width_px / 2 + 0.5 - d, 0, 1))
    n = np.array([-np.sin(alpha_rad), np.cos(alpha_rad)])
    base = np.clip(width_px / 2 + 0.5 - np.abs((q - np.asarray(origin, float)) @ n), 0, 1)
    return to_uint8(np.maximum(edge, base).reshape(size, size))


def arcs_of(fit, H: int, W: int, border_px: float) -> list[np.ndarray]:
    """Open drop–gas arcs of one fitted drop: contour minus its base run, split at image-border points."""
    c, run = fit.contour, fit.baseline.run
    k = int(np.argmax(run)) if run.any() else 0
    order = np.roll(np.arange(len(c)), -k)
    c, run = c[order], run[order]
    arc_pts = c[~run]
    xi, yi = arc_pts[:, 0], (H - 1) - arc_pts[:, 1]
    on_border = (xi < border_px) | (xi > W - 1 - border_px) | (yi < border_px) | (yi > H - 1 - border_px)
    out, cur = [], []
    for p, b in zip(arc_pts, on_border):
        if b:
            if len(cur) > 3:
                out.append(np.array(cur))
            cur = []
        else:
            cur.append(p)
    if len(cur) > 3:
        out.append(np.array(cur))
    return out


def condition_from_mask(gray: np.ndarray, fit_cfg: dict, size: int, width_px: float, border_px: float):
    """(condition uint8 (size²), fits) for one real mask; None if the mask has no drop."""
    H, W = gray.shape
    fits = fit_mask(gray, fit_cfg)
    if not fits:
        return None, fits
    s = size / W
    arcs = [scale_pts(a, s) for f in fits for a in arcs_of(f, H, W, border_px)]
    prim = max(fits, key=lambda d: d.area_px)
    ctrl = render_condition(arcs, scale_pts(prim.baseline.origin, s), prim.baseline.alpha, size, width_px)
    return ctrl, fits


# ───────────────────────────── pairs ─────────────────────────────

def _build(job: tuple[str, str, str]) -> dict | None:
    split, src_split, name = job
    cfg, fit_cfg = STATE["cfg"], STATE["fit_cfg"]
    rec = STATE["recs"][(src_split, name)]
    R = cfg["resolution"]
    ctrl, fits = condition_from_mask(load_mask_gray(rec), fit_cfg, R, cfg["edge_width_px"], cfg["border_px"])
    if ctrl is None:
        return None
    d = STATE["out"] / split
    stem = f"{src_split}__{name}"
    Image.fromarray(load_image(rec)).resize((R, R), Image.BICUBIC).save(d / f"{stem}.png")
    Image.fromarray(np.repeat(ctrl[..., None], 3, axis=2)).save(d / f"{stem}_control.png")
    return {"file": f"{stem}.png", "control": f"{stem}_control.png", "text": cfg["caption"], "split": split,
            "sample_id": rec.sample_id, "n_drops": len(fits)}


def _init(cfg, fit_cfg, out, recs):
    STATE.update(cfg=cfg, fit_cfg=fit_cfg, out=out, recs=recs)


def cmd_pairs(cfg: dict, seed: int) -> None:
    fit_cfg = yaml.safe_load(Path(cfg["data_config"]).read_text())["mask_fit"]
    root = Path(yaml.safe_load(Path(cfg["data_config"]).read_text())["dataset_root"])
    recs = {(r.src_split, r.name): r for r in list_d0(root)}
    out = Path(cfg["pairs_dir"])
    jobs = []
    for split, purpose in (("train", "finetune"), ("val", "select")):
        df = load_split(split, purpose=purpose)  # excluded frames dropped; test is unreadable here
        (out / split).mkdir(parents=True, exist_ok=True)
        jobs += [(split, s, n) for s, n in zip(df.src_split, df.name)]
    with Pool(cfg["workers"], initializer=_init, initargs=(cfg, fit_cfg, out, recs)) as pool:
        rows = [r for r in tqdm(pool.imap(_build, jobs, chunksize=8), total=len(jobs), desc="pairs") if r]
    for split in ("train", "val"):
        with open(out / split / "metadata.jsonl", "w") as f:
            for r in rows:
                if r["split"] == split:
                    f.write(json.dumps(r) + "\n")
    n = {sp: sum(r["split"] == sp for r in rows) for sp in ("train", "val")}
    print(f"pairs: {n}")
    FIG.mkdir(parents=True, exist_ok=True)
    tr = [r for r in rows if r["split"] == "train"]
    pick = [tr[i] for i in np.random.default_rng(seed).choice(len(tr), 8, replace=False)]
    fig, axes = plt.subplots(2, 8, figsize=(24, 6.8))
    for j, r in enumerate(pick):
        axes[0, j].imshow(Image.open(out / "train" / r["control"]))
        axes[1, j].imshow(Image.open(out / "train" / r["file"]))
        axes[0, j].set_title(r["file"].split("__")[1].replace(".png", ""), fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    axes[0, 0].set_ylabel("condition c (from mask)\n512×512 px")
    axes[1, 0].set_ylabel("target x0 (real photo)\n512×512 px")
    fig.suptitle(f"Phase 2 training pairs (D0 train, n = {n['train']}; held-out D0 val n = {n['val']}): "
                 f"condition = drop arcs (1.5 px) ∪ substrate line, from the sub-pixel mask contour", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / "phase2_pairs_examples.png", dpi=viz.DPI)
    plt.close(fig)
    (out / "summary.json").write_text(json.dumps({"n": n, "seed": seed, "config": cfg}, indent=1))


# ───────────────────────────── training ─────────────────────────────

def heldout_figure(pipe, cn, rows: list[dict], root: Path, cfg: dict, step: int, dev: str) -> Path:
    """condition | generated | generated + condition (red) | real, for fixed held-out D0 val pairs."""
    pipe.controlnet = cn
    n = len(rows)
    fig, axes = plt.subplots(4, n, figsize=(3.2 * n, 13.2))
    for j, r in enumerate(rows):
        ctrl = Image.open(root / "val" / r["control"]).convert("RGB")
        real = Image.open(root / "val" / r["file"]).convert("RGB")
        with torch.autocast("cuda", dtype=torch.float16):
            gen = pipe(cfg["caption"], image=ctrl, negative_prompt=cfg["negative_prompt"],
                       num_inference_steps=cfg["sample_steps"], guidance_scale=cfg["sample_guidance"],
                       controlnet_conditioning_scale=1.0,
                       generator=torch.Generator(dev).manual_seed(j)).images[0]
        c = np.asarray(ctrl)[..., 0] > 127
        over = np.asarray(gen).copy()
        over[c] = (255, 0, 0)
        for i, im in enumerate((ctrl, gen, over, real)):
            axes[i, j].imshow(im)
            axes[i, j].set_xticks([]), axes[i, j].set_yticks([])
        axes[0, j].set_title(r["file"].split("__")[1].replace(".png", ""), fontsize=10)
    for i, lab in enumerate(("condition", "generated", "generated +\ncondition (red)", "real (held out)")):
        axes[i, 0].set_ylabel(lab, fontsize=11)
    fig.suptitle(f"Phase 2 ControlNet, step {step}: held-out D0 val contours (never trained on); "
                 f"fixed prompt, seed = column index", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    path = FIG / f"phase2_heldout_step{step:05d}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def loss_figure(log_path: Path) -> None:
    tr, va = [], []
    for line in log_path.read_text().splitlines():
        m = re.match(r"step (\d+) loss ([\d.]+)", line)
        if m:
            tr.append((int(m[1]), float(m[2])))
        m = re.match(r"step (\d+) VAL loss ([\d.]+)", line)
        if m:
            va.append((int(m[1]), float(m[2])))
    if not tr:
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(*zip(*tr), color=viz.SERIES[0], lw=1, label="train (mean of 50 steps)")
    if va:
        ax.plot(*zip(*va), "o-", color=viz.SERIES[1], label="held-out D0 val (fixed noise)")
    ax.set_xlabel("optimizer step"), ax.set_ylabel("ε-prediction MSE")
    ax.set_title("Phase 2 ControlNet fine-tuning loss")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "phase2_loss_curve.png", dpi=viz.DPI)
    plt.close(fig)


def cmd_train(cfg: dict, seed: int) -> None:
    from diffusers import StableDiffusionControlNetPipeline, UniPCMultistepScheduler

    from src.diffusion.finetune_controlnet import train

    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log(f"seed = {seed}; config = {json.dumps(cfg)}")
    root = Path(cfg["pairs_dir"])
    val_rows = [json.loads(x) for x in (root / "val" / "metadata.jsonl").read_text().splitlines()]
    # one frame per sample id, fixed by the seed
    by_sample: dict = {}
    for r in val_rows:
        by_sample.setdefault(r["sample_id"], []).append(r)
    rng = np.random.default_rng(seed)
    sids = sorted(by_sample, key=int)
    pick = [by_sample[s][rng.integers(len(by_sample[s]))] for s in rng.choice(sids, cfg["n_heldout_fig"], replace=False)]
    cache: dict = {}

    def sample_fn(cn, step: int) -> None:
        dev = cfg["device"]
        if "pipe" not in cache:
            p = StableDiffusionControlNetPipeline.from_pretrained(
                cfg["base_model"], controlnet=cn, torch_dtype=torch.float16, safety_checker=None,
                requires_safety_checker=False)
            p.scheduler = UniPCMultistepScheduler.from_config(p.scheduler.config)
            p.set_progress_bar_config(disable=True)
            cache["pipe"] = p.to(dev)
        path = heldout_figure(cache["pipe"], cn, pick, root, cfg, step, dev)
        log(f"step {step}: wrote {path}")
        loss_figure(out / "train.log")

    tcfg = dict(cfg)  # the trainer reads base_model, controlnet_init, pairs_dir, device, train.*
    train(tcfg, out, seed, log=log, sample_fn=sample_fn)
    loss_figure(out / "train.log")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pairs", "train"])
    ap.add_argument("--config", type=Path, default=Path("configs/phase2_controlnet.yaml"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed), np.random.seed(args.seed), torch.manual_seed(args.seed)
    cfg = yaml.safe_load(args.config.read_text())
    {"pairs": cmd_pairs, "train": cmd_train}[args.cmd](cfg, args.seed)


if __name__ == "__main__":
    main()
