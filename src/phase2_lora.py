r"""Phase 2, step 2 — LoRA on the SD 1.5 UNet for the water-droplet look (ControlNet frozen).

    real photo x0 ─VAE─► z0 ─+ε,t─► z_t ─────────────────────────────┐
    condition c ─► fine-tuned ControlNet (FROZEN, from step 1) ─► residuals ─► UNet + LoRA ─► ε̂
    fixed caption ─► CLIP (frozen) ──────────────────────────────────────────────┘
                                     loss = ‖ε̂ − ε‖²   (only the LoRA matrices A, B update)

    LoRA on every attention projection (to_q, to_k, to_v, to_out.0):  W' = W + (α/r)·B·A,
    rank r, B initialised so W' = W at step 0 (the run starts from the step-1 generator).

Writes outputs/phase2/lora/{checkpoint-N,final}/pytorch_lora_weights.safetensors (diffusers format;
``pipe.load_lora_weights(dir)``), train.log, and every ``sample_every`` steps
figures/phase2/phase2_lora_heldout_stepNNNNN.png: condition | ControlNet only | ControlNet + LoRA | real.

Usage:  python -m src.phase2_lora --config configs/phase2_lora.yaml
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader

from src.diffusion.finetune_controlnet import PairDataset

FIG = Path("figures/phase2")


def save_lora(unet, d: Path) -> None:
    from diffusers import StableDiffusionPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict

    d.mkdir(parents=True, exist_ok=True)
    sd = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
    StableDiffusionPipeline.save_lora_weights(save_directory=str(d), unet_lora_layers=sd, safe_serialization=True)


def main() -> None:
    from diffusers import (AutoencoderKL, ControlNetModel, DDPMScheduler, StableDiffusionControlNetPipeline,
                           UNet2DConditionModel, UniPCMultistepScheduler)
    from peft import LoraConfig
    from transformers import CLIPTextModel, CLIPTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/phase2_lora.yaml"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    tc, dev, seed = cfg["train"], torch.device(cfg["device"]), args.seed
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = Path(cfg.get("fig_dir", FIG))          # smoke tests point this away from figures/
    fig_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log(f"seed = {seed}; config = {json.dumps(cfg)}")
    dt = torch.bfloat16
    base = cfg["base_model"]
    tok = CLIPTokenizer.from_pretrained(base, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(base, subfolder="text_encoder").to(dev, dt).eval()
    vae = AutoencoderKL.from_pretrained(base, subfolder="vae").to(dev, dt).eval()
    unet = UNet2DConditionModel.from_pretrained(base, subfolder="unet").to(dev, dt)
    cn = ControlNetModel.from_pretrained(cfg["controlnet"]).to(dev, dt).eval()
    sched = DDPMScheduler.from_pretrained(base, subfolder="scheduler")
    for m in (te, vae, unet, cn):
        m.requires_grad_(False)
    unet.add_adapter(LoraConfig(r=tc["rank"], lora_alpha=tc["rank"], init_lora_weights="gaussian",
                                target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:  # LoRA weights train in fp32 (base weights stay bf16)
        p.data = p.data.float()
    log(f"LoRA rank {tc['rank']}: {sum(p.numel() for p in params) / 1e6:.2f} M trainable params")
    if tc["gradient_checkpointing"]:
        unet.enable_gradient_checkpointing()
    unet.train()
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=1e-2)

    @torch.no_grad()
    def encode_text(texts: list[str]) -> torch.Tensor:
        ids = tok(texts, padding="max_length", max_length=tok.model_max_length, truncation=True,
                  return_tensors="pt").input_ids.to(dev)
        return te(ids)[0]

    root = Path(cfg["pairs_dir"])
    dl = DataLoader(PairDataset(root / "train", True), batch_size=tc["batch_size"], shuffle=True, num_workers=4,
                    drop_last=True, persistent_workers=True)
    val_rows = [json.loads(x) for x in (root / "val" / "metadata.jsonl").read_text().splitlines()]
    rng = np.random.default_rng(seed)
    by_sample: dict = {}
    for r in val_rows:
        by_sample.setdefault(r["sample_id"], []).append(r)
    sids = sorted(by_sample, key=int)
    pick = [by_sample[s][rng.integers(len(by_sample[s]))] for s in rng.choice(sids, 6, replace=False)]

    def sample(step: int) -> None:
        unet.eval()
        pipe = StableDiffusionControlNetPipeline(
            vae=vae, text_encoder=te, tokenizer=tok, unet=unet, controlnet=cn,
            scheduler=UniPCMultistepScheduler.from_config(sched.config), safety_checker=None,
            feature_extractor=None, requires_safety_checker=False)
        pipe.set_progress_bar_config(disable=True)
        fig, axes = plt.subplots(4, len(pick), figsize=(3.2 * len(pick), 13.2))
        for j, r in enumerate(pick):
            ctrl = Image.open(root / "val" / r["control"]).convert("RGB")
            ims = []
            for use_lora in (False, True):
                (unet.enable_adapters if use_lora else unet.disable_adapters)()
                with torch.autocast("cuda", dtype=dt):
                    ims.append(pipe(cfg["caption"], image=ctrl, negative_prompt=cfg["negative_prompt"],
                                    num_inference_steps=25, guidance_scale=5.0, controlnet_conditioning_scale=1.0,
                                    generator=torch.Generator(dev).manual_seed(j)).images[0])
            unet.enable_adapters()
            real = Image.open(root / "val" / r["file"]).convert("RGB")
            for i, im in enumerate((ctrl, ims[0], ims[1], real)):
                axes[i, j].imshow(im)
                axes[i, j].set_xticks([]), axes[i, j].set_yticks([])
            axes[0, j].set_title(r["file"].split("__")[1].replace(".png", ""), fontsize=10)
        for i, lab in enumerate(("condition", "ControlNet only", "ControlNet + LoRA", "real (held out)")):
            axes[i, 0].set_ylabel(lab, fontsize=11)
        fig.suptitle(f"Phase 2 step 2 (UNet LoRA r={tc['rank']}), step {step}: held-out D0 val contours, same seed per column",
                     fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.965))
        p = fig_dir / f"phase2_lora_heldout_step{step:05d}.png"
        fig.savefig(p, dpi=110)
        plt.close(fig)
        log(f"step {step}: wrote {p}")
        unet.train()

    step, t0, run = 0, time.time(), []
    it = iter(dl)
    while step < tc["max_steps"]:
        try:
            b = next(it)
        except StopIteration:
            it = iter(dl)
            b = next(it)
        pix, ctl = b["pixel"].to(dev, dt), b["control"].to(dev, dt)
        texts = [t if random.random() >= tc["caption_dropout"] else "" for t in b["text"]]
        with torch.no_grad():
            z0 = vae.encode(pix).latent_dist.sample() * vae.config.scaling_factor
            emb = encode_text(texts)
        noise = torch.randn_like(z0)
        t = torch.randint(0, sched.config.num_train_timesteps, (z0.shape[0],), device=dev).long()
        zt = sched.add_noise(z0, noise, t)
        with torch.autocast("cuda", dtype=dt):
            with torch.no_grad():
                down, mid = cn(zt, t, encoder_hidden_states=emb, controlnet_cond=ctl, return_dict=False)
            pred = unet(zt, t, encoder_hidden_states=emb, down_block_additional_residuals=down,
                        mid_block_additional_residual=mid, return_dict=False)[0]
        loss = F.mse_loss(pred.float(), noise.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for g in opt.param_groups:
            g["lr"] = tc["lr"] * min(1.0, (step + 1) / tc["warmup_steps"])
        opt.step()
        step += 1
        run.append(loss.item())
        if step % 50 == 0:
            log(f"step {step} loss {np.mean(run):.4f} {(time.time() - t0) / 50:.2f}s/step "
                f"VRAM peak {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GiB")
            run, t0 = [], time.time()
        if step % tc["checkpoint_every"] == 0 or step == tc["max_steps"]:
            save_lora(unet, out / f"checkpoint-{step}")
        if step % tc["sample_every"] == 0 or step == tc["max_steps"]:
            sample(step)
    save_lora(unet, out / "final")
    log(f"done: {out / 'final'}")


if __name__ == "__main__":
    main()
