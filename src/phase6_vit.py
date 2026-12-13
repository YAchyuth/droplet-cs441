r"""Phase 6 — train the ViT contact-angle regressor on one training set (identical settings for every set).

    training set (any mix)                                     selection (never test)
    ┌─────────────────────────────────┐                        ┌──────────────────────────────┐
    │ set:geom_only      silhouettes  │──┐                     │ D0 val, label_ok drops        │
    │ set:unfiltered_cn  diffusion    │  │   DropCrops(train)  │ (mask-fitted θ, both sides     │
    │ set:filtered_cn_t5 diffusion+Δθ │  ├──► AngleViT ──────► │  valid + confident)            │
    │ real:train[:n]     D0 photos    │──┘   smooth-L1, AdamW  │ MAE every eval_every steps →   │
    └─────────────────────────────────┘                        │ best.pt                        │
                                                               └──────────────────────────────┘
    Synthetic labels are analytic (exact); real labels are mask-fitted (gt_source = mask_fit).

Usage (repo root):
  python -m src.phase6_vit --name c_filt_t5 --train set:filtered_cn_t5 --device cuda:0
  python -m src.phase6_vit --name d_filt_t5_real500 --train set:filtered_cn_t5 --train real:train:500
  python -m src.phase6_vit --summary          # bar chart of real-val MAE over all finished runs
  python -m src.phase6_vit --crops-figure     # illustration of the crops + augmentations per training source
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from src import viz
from src.train.angle_vit import AngleViT, DropCrops, predict

FIG = Path("figures/phase6")


def real_table(split: str, labels_csv: str, dataset_root: str = "dataset") -> pd.DataFrame:
    """label_ok drops of one D0 split → rows for DropCrops (bbox in 448-px image coords, inclusive)."""
    d = pd.read_csv(labels_csv, dtype={"sample_id": str})
    d = d[(d.split == split) & d.label_ok.astype(bool) & ~d.excluded.astype(bool)].copy()
    d["image_path"] = [f"{dataset_root}/{s}/images/{n}.jpg" for s, n in zip(d.src_split, d.name)]
    d["cx"] = (d.bbox_x0 + d.bbox_x1) / 2
    d["cy"] = (d.bbox_y0 + d.bbox_y1) / 2
    d["bsize"] = np.maximum(d.bbox_x1 - d.bbox_x0 + 1, d.bbox_y1 - d.bbox_y0 + 1)
    d["source"] = "real"
    return d.reset_index(drop=True)


def syn_table(set_csv: Path, split_syn: str | None) -> pd.DataFrame:
    d = pd.read_csv(set_csv)
    if split_syn is not None:
        d = d[d.split_syn == split_syn]
    d = d.copy()
    d["cx"] = (d.bbox_x0 + d.bbox_x1) / 2
    d["cy"] = (d.bbox_y0 + d.bbox_y1) / 2
    d["bsize"] = np.maximum(d.bbox_x1 - d.bbox_x0, d.bbox_y1 - d.bbox_y0)
    d["source"] = set_csv.stem
    return d.reset_index(drop=True)


def build_train(specs: list[str], cfg: dict, seed: int) -> pd.DataFrame:
    """'set:<name>[:n]' (synthetic, split_syn == train) or 'real:train[:n]' (D0 train label_ok drops)."""
    parts = []
    for s in specs:
        kind, name, *rest = s.split(":")
        n = int(rest[0]) if rest else None
        d = syn_table(Path(cfg["sets_dir"]) / f"{name}.csv", "train") if kind == "set" else \
            real_table(name, cfg["labels_csv"])
        if n is not None and n < len(d):
            d = d.sample(n=n, random_state=seed)
        parts.append(d[["image_path", "theta_L", "theta_R", "cx", "cy", "bsize", "source"]])
    return pd.concat(parts, ignore_index=True)


def mae_table(pred: np.ndarray, df: pd.DataFrame) -> dict:
    eL, eR = np.abs(pred[:, 0] - df.theta_L.values), np.abs(pred[:, 1] - df.theta_R.values)
    return {"mae_L": float(eL.mean()), "mae_R": float(eR.mean()), "mae": float((eL.mean() + eR.mean()) / 2),
            "median_ae": float(np.median(np.r_[eL, eR])), "n": int(len(df))}


def train_run(name: str, specs: list[str], cfg: dict, device: str, seed: int) -> dict:
    c = cfg["common"]
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    out = Path(cfg["out_root"]) / name
    out.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    tr = build_train(specs, cfg, seed)
    va = real_table("val", cfg["labels_csv"])
    syn_va = None
    syn_specs = [s for s in specs if s.startswith("set:")]
    if syn_specs:
        syn_va = syn_table(Path(cfg["sets_dir"]) / f"{syn_specs[0].split(':')[1]}.csv", "val")
        syn_va = syn_va.sample(n=min(400, len(syn_va)), random_state=0) if len(syn_va) else None
    logf = open(out / "train.log", "w")

    def log(msg: str) -> None:
        print(f"[{name}] {msg}", flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log(f"train {len(tr)} crops from {tr.source.value_counts().to_dict()}; real val {len(va)} drops; seed {seed}")
    dl = DataLoader(DropCrops(tr, train=True, margin=c["margin"], aug=c["aug"]), batch_size=c["batch_size"],
                    shuffle=True, num_workers=c["workers"], drop_last=len(tr) >= c["batch_size"],
                    persistent_workers=True, pin_memory=True)
    dl_va = DataLoader(DropCrops(va, train=False, margin=c["margin"]), batch_size=128, num_workers=8)
    dl_sv = DataLoader(DropCrops(syn_va, train=False, margin=c["margin"]), batch_size=128, num_workers=8) \
        if syn_va is not None else None
    model = AngleViT(c["backbone"]).to(device)
    groups = [{"params": model.backbone.parameters(), "lr": c["lr_backbone"]},
              {"params": model.head.parameters(), "lr": c["lr_head"]}]
    opt = torch.optim.AdamW(groups, weight_decay=c["weight_decay"])
    base_lrs = [g["lr"] for g in opt.param_groups]
    steps = c["steps"]

    def lr_scale(s: int) -> float:
        if s < c["warmup"]:
            return (s + 1) / c["warmup"]
        return 0.5 * (1 + math.cos(math.pi * (s - c["warmup"]) / max(1, steps - c["warmup"])))

    hist, best, step, t0, run = [], float("inf"), 0, time.time(), []
    it = iter(dl)
    model.train()
    while step < steps:
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(dl)
            x, y = next(it)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * lr_scale(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(x)
        loss = F.smooth_l1_loss(p.float(), y, beta=c["beta"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        run.append(loss.item())
        if step % c["eval_every"] == 0 or step == steps:
            pv = predict(model, dl_va, device)
            m = mae_table(pv, va)
            rec = {"step": step, "train_loss": float(np.mean(run)), "val_mae": m["mae"], "val_mae_L": m["mae_L"],
                   "val_mae_R": m["mae_R"]}
            if dl_sv is not None:
                rec["synval_mae"] = mae_table(predict(model, dl_sv, device), syn_va)["mae"]
            hist.append(rec)
            if m["mae"] < best:
                best = m["mae"]
                torch.save({"model": model.state_dict(), "step": step, "specs": specs, "config": c}, out / "best.pt")
                va.assign(pred_L=pv[:, 0], pred_R=pv[:, 1]).to_csv(out / "val_preds.csv", index=False)
            log(f"step {step} loss {np.mean(run):.4f} real-val MAE {m['mae']:.2f}° (L {m['mae_L']:.2f}, "
                f"R {m['mae_R']:.2f})" + (f" syn-val {rec['synval_mae']:.2f}°" if "synval_mae" in rec else "") +
                f" best {best:.2f}° | {(time.time() - t0) / step:.3f}s/step "
                f"VRAM {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB")
            run = []
            model.train()
    res = {"name": name, "specs": specs, "n_train": int(len(tr)), "train_sources": tr.source.value_counts().to_dict(),
           "best_val_mae": best, "best_step": int(min(hist, key=lambda h: h["val_mae"])["step"]),
           "minutes": (time.time() - t0) / 60, "seed": seed, "history": hist}
    (out / "result.json").write_text(json.dumps(res, indent=1))
    run_figures(name, out, hist)
    return res


def run_figures(name: str, out: Path, hist: list[dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    s = [h["step"] for h in hist]
    axes[0].plot(s, [h["train_loss"] for h in hist], "o-", color=viz.SERIES[0])
    axes[0].set_xlabel("step"), axes[0].set_ylabel("smooth-L1 (θ/180)"), axes[0].set_title("train loss")
    axes[1].plot(s, [h["val_mae"] for h in hist], "o-", color=viz.SERIES[1], label="real D0 val (mask-fit labels)")
    if "synval_mae" in hist[0]:
        axes[1].plot(s, [h["synval_mae"] for h in hist], "s-", color=viz.SERIES[2], label="synthetic val (analytic)")
    axes[1].set_xlabel("step"), axes[1].set_ylabel("MAE (degrees)"), axes[1].legend(frameon=False)
    axes[1].set_title("validation MAE")
    v = pd.read_csv(out / "val_preds.csv")
    for side, col in (("L", viz.SERIES[0]), ("R", viz.SERIES[3])):
        axes[2].scatter(v[f"theta_{side}"], v[f"pred_{side}"], s=6, alpha=0.5, color=col, label=f"θ_{side}")
    axes[2].plot([0, 180], [0, 180], color=viz.INK, lw=0.8)
    axes[2].set_xlim(0, 180), axes[2].set_ylim(0, 180)
    axes[2].set_xlabel("label θ (mask fit, degrees)"), axes[2].set_ylabel("predicted θ (degrees)")
    axes[2].set_title("best checkpoint on real val"), axes[2].legend(frameon=False)
    for a in axes:
        a.grid(color=viz.GRID, lw=0.6)
    fig.suptitle(f"Phase 6 run {name}", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / f"phase6_run_{name}.png", dpi=viz.DPI)
    plt.close(fig)


def crops_figure(cfg: dict, k: int = 5) -> None:
    """Illustration of the ViT input: eval crop + k training augmentations per source (hflip swaps θ_L/θ_R)."""
    from src.train.angle_vit import MEAN, STD

    c = cfg["common"]
    torch.manual_seed(0)
    srcs = [("real D0 train\n(mask-fit labels)", real_table("train", cfg["labels_csv"]))]
    for name in ("geom_only", "unfiltered_cn", "filtered_cn_t5", "filtered_cn_lora_t5"):
        p = Path(cfg["sets_dir"]) / f"{name}.csv"
        if p.exists():
            srcs.append((f"{name}\n(analytic labels)", syn_table(p, "train")))
    fig, axes = plt.subplots(len(srcs), k + 1, figsize=(2.5 * (k + 1), 2.75 * len(srcs)), squeeze=False)
    for row, (label, d) in zip(axes, srcs):
        r = d.sample(n=1, random_state=7)
        ims = [DropCrops(r, train=False, margin=c["margin"])[0]]
        ims += [DropCrops(r, train=True, margin=c["margin"], aug=c["aug"])[0] for _ in range(k)]
        t0 = ims[0][1].numpy() * 180
        for j, (ax, (x, y)) in enumerate(zip(row, ims)):
            ax.imshow(np.clip(x.numpy().transpose(1, 2, 0) * STD + MEAN, 0, 1))
            ax.set_xticks([]), ax.set_yticks([])
            tl, tr = y.numpy() * 180
            flip = j > 0 and abs(tl - t0[0]) > 1e-3
            ax.set_title(("eval crop (224²)" if j == 0 else f"train aug {j}" + (" · hflip" if flip else "")) +
                         f"\nθ_L / θ_R = {tl:.1f}° / {tr:.1f}°", fontsize=8.5,
                         color=viz.SERIES[1] if flip else viz.INK)
        row[0].set_ylabel(label, fontsize=9)
    fig.suptitle("Phase 6 ViT input: square crop, side = 1.5 × max(bbox w, h), centred on the drop. Train: scale ±15 %, "
                 "shift ±6 %, colour/blur/noise; hflip (orange) swaps θ_L ↔ θ_R; no rotation", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "phase6_crops_augmentation.png", dpi=110)
    plt.close(fig)


def summary(cfg: dict) -> None:
    rs = [json.loads(p.read_text()) for p in sorted(Path(cfg["out_root"]).glob("*/result.json"))]
    if not rs:
        return
    rs.sort(key=lambda r: r["name"])
    tab = pd.DataFrame([{"run": r["name"], "train": " + ".join(r["specs"]), "n_train": r["n_train"],
                         "best_val_mae": r["best_val_mae"], "best_step": r["best_step"], "seed": r.get("seed", 0)}
                        for r in rs])
    tab["base"] = tab.run.str.replace(r"_s\d+$", "", regex=True)       # <name>_s1, _s2 = seed repeats of <name>
    Path("outputs/phase6").mkdir(parents=True, exist_ok=True)
    tab.to_csv("outputs/phase6/val_summary.csv", index=False)
    g = tab.groupby("base", sort=False).agg(mae=("best_val_mae", "mean"), sd=("best_val_mae", "std"),
                                           k=("run", "size"), n=("n_train", "first")).sort_values("mae")
    fig, ax = plt.subplots(figsize=(max(8, 0.75 * len(g)), 5))
    ax.bar(range(len(g)), g.mae, yerr=g.sd.fillna(0), capsize=3, color=viz.SERIES[0])
    for i, (b, row) in enumerate(g.iterrows()):
        s = tab[tab.base == b]
        if len(s) > 1:
            ax.scatter(np.full(len(s), i), s.best_val_mae, s=9, color=viz.INK, zorder=3)
        ax.text(i, row.mae + (row.sd if np.isfinite(row.sd) else 0), f"{row.mae:.2f}°", ha="center", va="bottom",
                fontsize=8)
    ax.set_xticks(range(len(g)), [f"{b}\n(n={int(r.n)}, {int(r.k)} seed{'s' if r.k > 1 else ''})"
                                  for b, r in g.iterrows()], rotation=35, ha="right", fontsize=7.5)
    ax.set_ylabel("real D0 val MAE (degrees)")
    ax.set_title("Phase 6: real-val MAE of the selected checkpoint per training set (mean ± sd over seeds; dots = seeds)")
    ax.grid(axis="y", color=viz.GRID, lw=0.6)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "phase6_val_summary.png", dpi=viz.DPI)
    plt.close(fig)
    print(tab.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/phase6_vit.yaml"))
    ap.add_argument("--name")
    ap.add_argument("--train", action="append", default=[])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--crops-figure", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.steps:
        cfg["common"]["steps"] = args.steps
    if args.crops_figure:
        crops_figure(cfg)
        return
    if args.summary:
        summary(cfg)
        return
    res = train_run(args.name, args.train, cfg, args.device, args.seed)
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=1))


if __name__ == "__main__":
    main()
