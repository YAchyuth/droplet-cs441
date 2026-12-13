r"""Fine-tune a ControlNet on (control, real photo) pairs — Phase 5b.

    real photo ──VAE──► z0 ──+ noise ε at step t──► z_t ─┐
                                                          ▼
    control (edge ∪ baseline) ─► ControlNet (trainable) ─► residuals ─► UNet (frozen) ─► ε̂
    caption ─► CLIP text encoder (frozen) ───────────────────────────────────┘
                                                   loss = ‖ε̂ − ε‖²   (only ControlNet updates)

    bf16 autocast, gradient checkpointing on UNet + ControlNet, AdamW, linear warm-up.
    Checkpoints every N steps (resume picks up the latest), val loss on held-out pairs,
    and sample images from synthetic contours to watch geometry and appearance.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class PairDataset(Dataset):
    def __init__(self, root: Path, hflip: bool):
        self.root = Path(root)
        self.rows = [json.loads(line) for line in (self.root / "metadata.jsonl").read_text().splitlines()]
        self.hflip = hflip

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        img = np.asarray(Image.open(self.root / r["file"]).convert("RGB"), np.float32) / 127.5 - 1.0
        ctl = np.asarray(Image.open(self.root / r["control"]).convert("RGB"), np.float32) / 255.0
        if self.hflip and random.random() < 0.5:
            img, ctl = img[:, ::-1], ctl[:, ::-1]
        return {"pixel": torch.from_numpy(img.copy()).permute(2, 0, 1),
                "control": torch.from_numpy(ctl.copy()).permute(2, 0, 1), "text": r["text"]}


def latest_checkpoint(out: Path) -> tuple[Path | None, int]:
    cks = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return (cks[-1], int(cks[-1].name.split("-")[1])) if cks else (None, 0)


def train(cfg: dict, out: Path, seed: int, log=print, sample_fn=None) -> Path:
    from diffusers import AutoencoderKL, ControlNetModel, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    tc = cfg["train"]
    dev = torch.device(cfg["device"])
    torch.manual_seed(seed), np.random.seed(seed), random.seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    dt = torch.bfloat16 if tc["mixed_precision"] == "bf16" else torch.float16

    tok = CLIPTokenizer.from_pretrained(cfg["base_model"], subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(cfg["base_model"], subfolder="text_encoder").to(dev, dt).eval()
    vae = AutoencoderKL.from_pretrained(cfg["base_model"], subfolder="vae").to(dev, dt).eval()
    unet = UNet2DConditionModel.from_pretrained(cfg["base_model"], subfolder="unet").to(dev, dt)
    sched = DDPMScheduler.from_pretrained(cfg["base_model"], subfolder="scheduler")
    ck, step0 = latest_checkpoint(out)
    cn = ControlNetModel.from_pretrained(str(ck) if ck else cfg["controlnet_init"]).to(dev, torch.float32)
    for m in (te, vae, unet):
        m.requires_grad_(False)
    if tc["gradient_checkpointing"]:
        unet.enable_gradient_checkpointing()
        cn.enable_gradient_checkpointing()
    cn.train()
    opt = torch.optim.AdamW(cn.parameters(), lr=tc["lr"], weight_decay=1e-2)
    if ck and (ck / "optimizer.pt").exists():
        opt.load_state_dict(torch.load(ck / "optimizer.pt", map_location=dev))
    log(f"start step {step0} ({'resumed ' + ck.name if ck else 'from ' + cfg['controlnet_init']}); "
        f"VRAM {torch.cuda.memory_allocated(dev) / 2**30:.2f} GiB")

    @torch.no_grad()
    def encode_text(texts: list[str]) -> torch.Tensor:
        ids = tok(texts, padding="max_length", max_length=tok.model_max_length, truncation=True,
                  return_tensors="pt").input_ids.to(dev)
        return te(ids)[0]

    def loss_on(batch: dict, dropout: bool = True) -> torch.Tensor:
        pix, ctl = batch["pixel"].to(dev, dt), batch["control"].to(dev, dt)
        p = tc["caption_dropout"] if dropout else 0.0
        texts = [t if random.random() >= p else "" for t in batch["text"]]
        with torch.no_grad():
            z0 = vae.encode(pix).latent_dist.sample() * vae.config.scaling_factor
            emb = encode_text(texts)
        noise = torch.randn_like(z0)
        t = torch.randint(0, sched.config.num_train_timesteps, (z0.shape[0],), device=dev).long()
        zt = sched.add_noise(z0, noise, t)
        with torch.autocast("cuda", dtype=dt):
            down, mid = cn(zt, t, encoder_hidden_states=emb, controlnet_cond=ctl, return_dict=False)
            pred = unet(zt, t, encoder_hidden_states=emb, down_block_additional_residuals=down,
                        mid_block_additional_residual=mid, return_dict=False)[0]
        return F.mse_loss(pred.float(), noise.float())

    root = Path(cfg["pairs_dir"])
    dl = DataLoader(PairDataset(root / "train", tc["hflip"]), batch_size=tc["batch_size"], shuffle=True,
                    num_workers=4, drop_last=True, persistent_workers=True)
    dl_val = DataLoader(PairDataset(root / "val", False), batch_size=tc["batch_size"], shuffle=False, num_workers=2)

    def lr_at(s: int) -> float:
        return tc["lr"] * min(1.0, (s + 1) / tc["warmup_steps"])

    step, t0, run_loss = step0, time.time(), []
    it = iter(dl)
    while step < tc["max_steps"]:
        opt.zero_grad(set_to_none=True)
        for _ in range(tc["grad_accum"]):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(dl)
                batch = next(it)
            loss = loss_on(batch) / tc["grad_accum"]
            loss.backward()
            run_loss.append(loss.item() * tc["grad_accum"])
        torch.nn.utils.clip_grad_norm_(cn.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.step()
        step += 1
        if step % 50 == 0:
            log(f"step {step} loss {np.mean(run_loss):.4f} lr {lr_at(step):.2e} "
                f"{(time.time() - t0) / 50:.2f}s/step VRAM peak {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GiB")
            run_loss, t0 = [], time.time()
        if step % tc["val_every"] == 0 or step == tc["max_steps"]:
            cn.eval()
            vl = []
            with torch.no_grad():
                for k, b in enumerate(dl_val):
                    if k >= tc["val_batches"]:
                        break
                    torch.manual_seed(1000 + k)  # same noise / timesteps at every validation
                    vl.append(loss_on(b, dropout=False).item())
            torch.manual_seed(seed + step)
            log(f"step {step} VAL loss {np.mean(vl):.4f} (n={len(vl)} batches)")
            cn.train()
        if step % tc["checkpoint_every"] == 0 or step == tc["max_steps"]:
            d = out / f"checkpoint-{step}"
            cn.save_pretrained(d)
            torch.save(opt.state_dict(), d / "optimizer.pt")
            log(f"saved {d}")
        if sample_fn is not None and (step % tc["sample_every"] == 0 or step == tc["max_steps"]):
            cn.eval()
            sample_fn(cn, step)
            cn.train()
    final = out / "final"
    cn.save_pretrained(final)
    log(f"done: {final}")
    return final
