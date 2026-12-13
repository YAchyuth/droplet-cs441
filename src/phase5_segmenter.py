r"""Phase 5a — U-Net drop segmenter: the instrument that re-measures θ on generated images.

    TRAIN (D0 train only, purpose="train")                 SELECT (D0 val, purpose="select")
    ┌────────────┐  random 384² crop, hflip, scale        ┌────────────┐
    │ photo 448² │  0.8–1.25, brightness/contrast,        │ photo 448² │──► UNet ──► IoU@0.5 ─► best.pt
    │ JPEG mask  │  channel shuffle                       └────────────┘
    └─────┬──────┘                                         D0 test: never read (SplitLeakError)
          ▼
    UNet(32, depth 4) ──► logit ──► BCE + soft Dice vs the soft (anti-aliased) mask

    NOISE FLOOR (why: the Phase 5 filter rejects |Δθ| > τ, so τ must exceed what the
    instrument itself gets wrong on *real* drops whose true mask is known)

      D0 val photo ──► UNet ──► soft mask ×255 ──► fit_mask ──► θ_pred (per drop, per side)
      D0 val JPEG mask ──────────────────────────► fit_mask ──► θ_GT
                                                 match drops by bbox IoU ≥ 0.5
      Δ = θ_pred − θ_GT  on sides valid & confident in both      (also at 512²: photo
                                                                   resized before segmentation)

          θ_GT-mask fit             θ_pred-mask fit
            .-''-.                    .-''-.
           /      \     vs.          /      \        Δθ = how much the *instrument*
      ────●────────●────        ────●────────●────   (segmenter + fit) alone moves θ
          θ_L      θ_R              θ_L'     θ_R'

    Finding (2026-12-12): the U-Net reproduces the drop *arc* well, but its bottom edge along the
    substrate is wavy / has tails, so re-estimating the baseline from the predicted mask (the
    Phase-1 rule) produces gross outliers (θ → 0° or 180°). RECOMMENDED for generated images,
    whose substrate line is known analytically and whose sides are exact circle arcs:

            ignore points < band above the GIVEN line      circle fit per side, θ where it meets the line
              .-''''-.                                         .-''''-.
             /        \                                       (    ●   )  ← side circle
      ═══════~~~~~~~~~~════  band (5 px at 448²) ─────►   ════●══════════●════  given substrate line
             wavy bottom edge

Usage (repo root):
  python -m src.phase5_segmenter --config configs/phase5_segmenter.yaml            # train + eval
  python -m src.phase5_segmenter --config configs/phase5_segmenter.yaml --stage eval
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
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader

from src import viz
from src.data.d0 import load_image, load_mask_gray
from src.geometry import to_image_coords
from src.measure.mask_fit import fit_mask
from src.train.datasets import D0SegDataset
from src.train.losses import bce_dice
from src.train.seg_model import UNet, normalize, predict_soft
from src.viz.plots import style_axes

FIG = Path("figures/phase5")


# ───────────────────────────── training ─────────────────────────────

def evaluate(model, dl, dev, dt) -> dict:
    model.eval()
    losses, inter, union = [], 0.0, 0.0
    with torch.no_grad():
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            with torch.autocast("cuda", dtype=dt):
                logit = model(normalize(x))
            losses.append(bce_dice(logit.float(), y).item())
            p, t = torch.sigmoid(logit.float()) > 0.5, y > 0.5
            inter += (p & t).sum().item()
            union += (p | t).sum().item()
    model.train()
    return {"loss": float(np.mean(losses)), "iou": inter / max(union, 1)}


def train(cfg: dict, seed: int, log) -> None:
    tc, dev = cfg["train"], torch.device(cfg["device"])
    dt = torch.bfloat16
    out = Path(cfg["out_dir"])
    tr = D0SegDataset("train", "train", crop=tc["crop"], augment=True, d0_root=cfg["d0_root"])
    va = D0SegDataset("val", "select", crop=448, augment=False, d0_root=cfg["d0_root"])
    g = torch.Generator()
    g.manual_seed(seed)
    dl = DataLoader(tr, batch_size=tc["batch_size"], shuffle=True, num_workers=tc["workers"], drop_last=True,
                    persistent_workers=True, generator=g)
    dl_va = DataLoader(va, batch_size=tc["batch_size"], shuffle=False, num_workers=4)
    model = UNet(base=cfg["model"]["base"], depth=cfg["model"]["depth"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    total = tc["epochs"] * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=tc["lr"], total_steps=total, pct_start=0.05)
    hist, start, best = [], 0, -1.0
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        hist, start, best = ck["hist"], ck["epoch"] + 1, ck["best"]
        log(f"resumed after epoch {ck['epoch']}")
    log(f"train {len(tr)} / val {len(va)} images; {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M params; "
        f"VRAM {torch.cuda.memory_allocated(dev) / 2**30:.2f} GiB")
    t_start = time.time()
    for ep in range(start, tc["epochs"]):
        t0, tl = time.time(), []
        for x, y in dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=dt):
                logit = model(normalize(x))
            loss = bce_dice(logit.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tl.append(loss.item())
        v = evaluate(model, dl_va, dev, dt)
        hist.append({"epoch": ep, "train_loss": float(np.mean(tl)), "val_loss": v["loss"], "val_iou": v["iou"]})
        is_best = v["iou"] > best
        best = max(best, v["iou"])
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep,
              "hist": hist, "best": best, "config": cfg}
        torch.save(ck, out / "last.pt")
        if is_best:
            torch.save(ck, out / "best.pt")
        log(f"epoch {ep} train {np.mean(tl):.4f} val {v['loss']:.4f} IoU {v['iou']:.4f}{' *' if is_best else ''} "
            f"{time.time() - t0:.0f}s VRAM peak {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GiB")
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    log(f"training done in {(time.time() - t_start) / 60:.1f} min; best val IoU {best:.4f}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    e = [h["epoch"] + 1 for h in hist]
    axes[0].plot(e, [h["train_loss"] for h in hist], color=viz.SERIES[0], label="D0 train (augmented crops)")
    axes[0].plot(e, [h["val_loss"] for h in hist], color=viz.SERIES[1], label="D0 val (full 448² images)")
    axes[0].set_xlabel("epoch"), axes[0].set_ylabel("BCE + soft Dice loss"), axes[0].legend(frameon=False)
    axes[0].set_title("Segmenter loss")
    axes[1].plot(e, [h["val_iou"] for h in hist], color=viz.SERIES[1])
    axes[1].set_xlabel("epoch"), axes[1].set_ylabel("IoU at threshold 0.5")
    axes[1].set_title(f"D0 val IoU (best {best:.4f})")
    for a in axes:
        style_axes(a)
    fig.tight_layout()
    fig.savefig(FIG / "phase5_segmenter_training.png", dpi=viz.DPI)
    plt.close(fig)


# ───────────────────────────── evaluation ─────────────────────────────

def load_model(cfg: dict) -> torch.nn.Module:
    dev = cfg["device"]
    model = UNet(base=cfg["model"]["base"], depth=cfg["model"]["depth"]).to(dev)
    ck = torch.load(Path(cfg["out_dir"]) / "best.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    model.eval()
    return model


def resize_pair(img: np.ndarray, gray: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    if img.shape[0] == size:
        return img, gray
    return (np.asarray(Image.fromarray(img).resize((size, size), Image.BICUBIC)),
            np.asarray(Image.fromarray(gray).resize((size, size), Image.BILINEAR)))


def bbox_iou(a, b) -> float:
    """IoU of inclusive pixel boxes (x0, y0, x1, y1)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]) + 1)
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]) + 1)
    inter = ix * iy
    ua = (a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - inter
    return inter / ua if ua > 0 else 0.0


def fit_known_baseline(contour_math: np.ndarray, contour_img: np.ndarray, H: int, W: int, cfg: dict,
                       origin: np.ndarray, alpha: float) -> dict:
    """Per-side fits of a (predicted) contour with the substrate line GIVEN, not re-estimated.

        given line (origin O, tilt α) defines the frame y' = 0; base-run points = the contour's lowest
        band (y' − min y' < tol) so a slightly offset bottom edge is still recognised as base;
        θ is where each side's circle meets y' = 0 (the given line), exactly as in fit_drop.
    For generated images the line is known analytically, so this isolates contour-shape error.
    """
    from src.measure.baseline import Baseline, longest_circular_run
    from src.measure.mask_fit import _side_fit

    fr0 = Baseline(np.asarray(origin, float), float(alpha), np.zeros(len(contour_math), bool), 0.0).to_frame(contour_math)
    run = longest_circular_run(fr0[:, 1] - fr0[:, 1].min() < cfg["base_tol_px"])
    arc = (~run) & (fr0[:, 1] > cfg["skip_px"])
    height = float(fr0[:, 1].max())
    top = fr0[:, 1] >= height - cfg["apex_band_px"]
    x_apex = float(fr0[top, 0].mean())
    b = cfg["border_px"]
    edge = ((contour_img[:, 0] < b) | (contour_img[:, 0] > W - 1 - b) | (contour_img[:, 1] < b)
            | (contour_img[:, 1] > H - 1 - b))
    out = {}
    for side, sel in (("L", fr0[:, 0] < x_apex), ("R", fr0[:, 0] > x_apex)):
        out[side] = _side_fit(fr0[arc & sel], side, height, bool((edge & sel).any()), cfg)
    return out


def match_drops(gt_boxes: list, pr_boxes: list, thr: float) -> dict[int, int]:
    """Greedy one-to-one matching by bbox IoU (descending), GT index → pred index."""
    pairs = sorted(((bbox_iou(g, p), i, j) for i, g in enumerate(gt_boxes) for j, p in enumerate(pr_boxes)),
                   reverse=True)
    used_g, used_p, out = set(), set(), {}
    for iou, i, j in pairs:
        if iou < thr or i in used_g or j in used_p:
            continue
        out[i] = j
        used_g.add(i), used_p.add(j)
    return out


def eval_val(cfg: dict, log) -> None:
    dev = cfg["device"]
    ec = cfg["eval"]
    fit_cfg = yaml.safe_load(Path(cfg["data_config"]).read_text())["mask_fit"]
    model = load_model(cfg)
    va = D0SegDataset("val", "select", crop=448, augment=False, d0_root=cfg["d0_root"])
    rows, iou_stats = [], {}
    gt_cache: dict[int, list] = {}
    for res in ec["resolutions"]:
        inter = union = 0.0
        t0 = time.time()
        for k, rec in enumerate(va.recs):
            img, gray = load_image(rec), load_mask_gray(rec)
            img_r, gray_r = resize_pair(img, gray, res)
            p = predict_soft(model, img_r, dev)
            pm, tm = p > 0.5, gray_r.astype(np.float32) / 255.0 > 0.5
            inter += float((pm & tm).sum())
            union += float((pm | tm).sum())
            # θ: GT fitted on the native 448 JPEG mask; prediction fitted at the working resolution
            if k not in gt_cache:
                gt_cache[k] = fit_mask(gray, fit_cfg)
            gfits = gt_cache[k]
            pfits = fit_mask(np.round(p * 255).astype(np.uint8), fit_cfg)
            s = gray.shape[1] / res  # pred coords → 448 coords for matching
            pboxes = [tuple(v * s for v in f.bbox) for f in pfits]
            m = match_drops([f.bbox for f in gfits], pboxes, ec["match_iou"])
            band_cfg = dict(fit_cfg, skip_px=ec["kb_band_px"] * res / gray.shape[1])
            for i, gf in enumerate(gfits):
                pf = pfits[m[i]] if i in m else None
                kb = kb5 = None
                if pf is not None:  # same predicted contour, but the GT-mask substrate line given
                    o = (np.asarray(gf.baseline.origin, float) + 0.5) / s - 0.5   # 448 math → res math
                    ic = to_image_coords(pf.contour, res)
                    kb = fit_known_baseline(pf.contour, ic, res, res, fit_cfg, o, gf.baseline.alpha)
                    kb5 = fit_known_baseline(pf.contour, ic, res, res, band_cfg, o, gf.baseline.alpha)
                for side in ("L", "R"):
                    gs = getattr(gf, side)
                    ps = getattr(pf, side) if pf is not None else None
                    ks = kb[side] if kb is not None else None
                    k5 = kb5[side] if kb5 is not None else None
                    rows.append({
                        "res": res, "name": rec.name, "sample_id": rec.sample_id, "family": rec.family,
                        "drop": i, "side": side, "matched": pf is not None,
                        "bbox_iou": bbox_iou(gf.bbox, pboxes[m[i]]) if pf is not None else np.nan,
                        "theta_gt": gs.theta, "valid_gt": gs.valid, "conf_gt": gs.confident,
                        "theta_circle_gt": gs.theta_circle,
                        "theta_pred": ps.theta if ps is not None else np.nan,
                        "theta_circle_pred": ps.theta_circle if ps is not None else np.nan,
                        "valid_pred": bool(ps.valid) if ps is not None else False,
                        "conf_pred": bool(ps.confident) if ps is not None else False,
                        "theta_pred_kb": ks.theta if ks is not None else np.nan,
                        "theta_circle_pred_kb": ks.theta_circle if ks is not None else np.nan,
                        "valid_pred_kb": bool(ks.valid) if ks is not None else False,
                        "conf_pred_kb": bool(ks.confident) if ks is not None else False,
                        "theta_pred_kb5": k5.theta if k5 is not None else np.nan,
                        "theta_circle_pred_kb5": k5.theta_circle if k5 is not None else np.nan,
                        "valid_pred_kb5": bool(k5.valid) if k5 is not None else False,
                        "conf_pred_kb5": bool(k5.confident) if k5 is not None else False,
                        "height_gt_px": gf.height_px, "area_gt_px": gf.area_px,
                    })
        iou_stats[res] = inter / max(union, 1)
        log(f"res {res}: val IoU@0.5 {iou_stats[res]:.4f} ({len(va.recs)} images, {time.time() - t0:.0f}s incl. fits)")
    df = pd.DataFrame(rows)
    df["delta"] = df.theta_pred - df.theta_gt
    out_csv = Path("outputs/phase5/segmenter_val_angles.csv")
    df.to_csv(out_csv, index=False)

    summary = {"val_iou": {str(k): v for k, v in iou_stats.items()}, "noise": {}, "variants": {}}
    for res in ec["resolutions"]:
        d = df[df.res == res]
        ref = d[d.valid_gt & d.conf_gt]
        both = ref[ref.valid_pred & ref.conf_pred]
        st = _stats(both.theta_pred - both.theta_gt)
        st.update({"n_gt_sides_valid_conf": int(len(ref)), "n_both_valid_conf": int(len(both)),
                   "coverage": float(len(both) / max(len(ref), 1)), "n_samples": int(both.sample_id.nunique())})
        summary["noise"][str(res)] = st
        log(f"res {res}: instrument |Δθ| MAE {st['mae_deg']:.2f}°, median {st['median_abs_deg']:.2f}°, "
            f"p90 {st['p90_abs_deg']:.2f}°, bias {st['bias_deg']:+.2f}°, coverage {st['coverage']:.3f} "
            f"({st['n_both_valid_conf']}/{st['n_gt_sides_valid_conf']} sides, {st['n_samples']} samples); "
            f"≤3° {st['frac_abs_le_3']:.3f}, ≤5° {st['frac_abs_le_5']:.3f}, ≤8° {st['frac_abs_le_8']:.3f}")
        # estimator variants on the GT-valid&confident sides (pred side must be valid; circle ignores local stability)
        var = {}
        for key, pcol, gcol, vcol in VARIANTS:
            sel = ref[ref[vcol]]
            v = _stats(sel[pcol] - sel[gcol])
            v["coverage_valid"] = float(len(sel) / max(len(ref), 1))
            var[key] = v
            log(f"res {res}: variant {key:28s} median |Δ| {v['median_abs_deg']:.2f}°, p90 {v['p90_abs_deg']:.2f}°, "
                f"MAE {v['mae_deg']:.2f}°, bias {v['bias_deg']:+.2f}° (n {v['n']}, coverage valid {v['coverage_valid']:.3f})")
        summary["variants"][str(res)] = var
    summary["recommended"] = {"instrument": RECOMMENDED, "kb_band_px_at_448": ec["kb_band_px"],
                              **{str(r): summary["variants"][str(r)][RECOMMENDED] for r in ec["resolutions"]}}
    Path("outputs/phase5/segmenter_eval.json").write_text(json.dumps(summary, indent=1))
    noise_figure(df, ec, summary)
    examples_figure(model, va, dev, iou_stats)


# (key, predicted column, GT column, predicted-side validity column)
VARIANTS = [
    ("local, fitted baseline", "theta_pred", "theta_gt", "valid_pred"),
    ("side circle, fitted baseline", "theta_circle_pred", "theta_circle_gt", "valid_pred"),
    ("local, known baseline", "theta_pred_kb", "theta_gt", "valid_pred_kb"),
    ("side circle, known baseline", "theta_circle_pred_kb", "theta_circle_gt", "valid_pred_kb"),
    ("local, known baseline + band", "theta_pred_kb5", "theta_gt", "valid_pred_kb5"),
    ("side circle, known baseline + band", "theta_circle_pred_kb5", "theta_circle_gt", "valid_pred_kb5"),
]
DEFAULT = "local, fitted baseline"          # the Phase-1 label instrument applied to a predicted mask
RECOMMENDED = "side circle, known baseline + band"   # for generated images: analytic line known, drop = circle arcs


def _stats(delta: pd.Series) -> dict:
    delta = delta.dropna()
    a = delta.abs()
    if not len(a):
        return {"n": 0}
    return {"n": int(len(a)), "mae_deg": float(a.mean()), "median_abs_deg": float(a.median()),
            "p90_abs_deg": float(a.quantile(0.9)), "p95_abs_deg": float(a.quantile(0.95)),
            "bias_deg": float(delta.mean()), "frac_abs_le_3": float((a <= 3).mean()),
            "frac_abs_le_5": float((a <= 5).mean()), "frac_abs_le_8": float((a <= 8).mean())}


def noise_figure(df: pd.DataFrame, ec: dict, summary: dict) -> None:
    """Rows: (resolution × instrument). Cols: scatter | Δθ histogram | |Δθ| vs θ | variants or τ-acceptance."""
    res_list = ec["resolutions"]
    bins = np.array(ec["theta_bins"], float)
    cols = {k: (p, g, v) for k, p, g, v in VARIANTS}
    rows = [(res, inst) for res in res_list for inst in (DEFAULT, RECOMMENDED)]
    fig, axes = plt.subplots(len(rows), 4, figsize=(23, 4.9 * len(rows)))
    axes = np.atleast_2d(axes)
    centers = 0.5 * (bins[:-1] + bins[1:])
    for r, (res, inst) in enumerate(rows):
        pcol, gcol, vcol = cols[inst]
        base = df[(df.res == res) & df.valid_gt & df.conf_gt]
        d = base[base[vcol] & base[pcol].notna() & base[gcol].notna()]
        if inst == DEFAULT:  # the Phase-1 rule: both sides must also be confident
            d = d[d.conf_pred]
        delta = d[pcol] - d[gcol]
        cov = len(d) / max(len(base), 1)
        a = delta.abs()
        ax = axes[r, 0]
        ax.scatter(d[gcol], d[pcol], s=5, alpha=0.4, color=viz.SERIES[0], edgecolors="none")
        ax.plot([0, 180], [0, 180], color=viz.INK_MUTED, lw=1, ls="--", label="y = x")
        ax.set_xlim(0, 180), ax.set_ylim(0, 180), ax.set_aspect("equal")
        ax.set_xlabel("θ from GT mask (°)"), ax.set_ylabel("θ from U-Net mask (°)")
        ax.set_title(f"{res}², {inst}\nn = {len(d)} sides (coverage {cov:.1%})", fontsize=10)
        ax.legend(frameon=False, loc="upper left")
        ax = axes[r, 1]
        lim = 30.0
        ax.hist(delta.clip(-lim, lim), bins=np.linspace(-lim, lim, 61), color=viz.SERIES[1])
        ax.axvline(0, color=viz.INK_MUTED, lw=1, ls="--")
        ax.set_xlabel("Δθ = θ(U-Net mask) − θ(GT mask) (°), clipped to ±30°"), ax.set_ylabel("contact points")
        ax.set_title(f"MAE {a.mean():.2f}°, median |Δ| {a.median():.2f}°, p90 {a.quantile(0.9):.2f}°, "
                     f"bias {delta.mean():+.2f}°", fontsize=10)
        ax = axes[r, 2]
        idx = np.digitize(d[gcol], bins) - 1
        med = [a[idx == i].median() if (idx == i).sum() >= 3 else np.nan for i in range(len(centers))]
        p90 = [a[idx == i].quantile(0.9) if (idx == i).sum() >= 3 else np.nan for i in range(len(centers))]
        cnt = [int((idx == i).sum()) for i in range(len(centers))]
        ax.plot(centers, med, "o-", color=viz.SERIES[2], label="median |Δθ|")
        ax.plot(centers, p90, "s--", color=viz.SERIES[3], label="p90 |Δθ|")
        for c, m_, n in zip(centers, p90, cnt):
            if np.isfinite(m_):
                ax.annotate(f"n={n}", (c, m_), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=7)
        ax.set_xlim(0, 180), ax.set_yscale("symlog", linthresh=5)
        ax.set_xlabel("θ from GT mask (°)"), ax.set_ylabel("|Δθ| (°), symlog")
        ax.set_title(f"error vs θ (bins of {bins[1] - bins[0]:.0f}°)", fontsize=10)
        ax.legend(frameon=False)
        ax = axes[r, 3]
        if inst == DEFAULT:
            var = summary["variants"][str(res)]
            keys = [k for k, *_ in VARIANTS]
            x = np.arange(len(keys))
            med = [var[k].get("median_abs_deg", np.nan) for k in keys]
            p90 = [var[k].get("p90_abs_deg", np.nan) for k in keys]
            ax.bar(x - 0.2, med, 0.4, color=viz.SERIES[2], label="median |Δθ|")
            ax.bar(x + 0.2, p90, 0.4, color=viz.SERIES[3], label="p90 |Δθ|")
            for xi, m_, p_ in zip(x, med, p90):
                ax.text(xi - 0.2, m_, f"{m_:.1f}", ha="center", va="bottom", fontsize=7)
                ax.text(xi + 0.2, p_, f"{p_:.1f}", ha="center", va="bottom", fontsize=7)
            ax.set_xticks(x, [k.replace(", ", ",\n").replace(" + ", "\n+ ") for k in keys], fontsize=7)
            ax.set_yscale("symlog", linthresh=5)
            ax.set_ylabel("|Δθ| (°), symlog")
            ax.set_title(f"{res}²: estimator choice (band = {ec['kb_band_px']:.0f} px at 448²)", fontsize=10)
            ax.legend(frameon=False)
        else:
            taus = np.linspace(0, 15, 151)
            for k, color in ((DEFAULT, viz.SERIES[0]), (RECOMMENDED, viz.SERIES[2])):
                pc, gc, vc = cols[k]
                dd = base[base[vc] & base[pc].notna()]
                if k == DEFAULT:
                    dd = dd[dd.conf_pred]
                aa = (dd[pc] - dd[gc]).abs().to_numpy()
                frac = [(aa <= t).sum() / max(len(base), 1) for t in taus]  # denominator: all GT-valid sides
                ax.plot(taus, frac, color=color, label=k)
            for t in (3, 5, 8):
                ax.axvline(t, color=viz.GRID, lw=1, ls=":")
            ax.set_xlabel("filter threshold τ (°)"), ax.set_ylabel("fraction of real sides kept")
            ax.set_ylim(0, 1)
            ax.set_title(f"{res}²: real drops that pass |Δθ| ≤ τ (true masks known)", fontsize=10)
            ax.legend(frameon=False, loc="lower right", fontsize=8)
        for a_ in axes[r]:
            style_axes(a_)
    fig.suptitle("Self-check instrument noise floor on D0 val (never trained on): θ from U-Net mask vs θ from GT mask "
                 "(default = Phase-1 label rule; recommended = side circle with the substrate line given)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(FIG / "phase5_instrument_noise.png", dpi=110)
    plt.close(fig)


def examples_figure(model, va: D0SegDataset, dev: str, iou_stats: dict) -> None:
    idx = np.random.default_rng(0).choice(len(va.recs), min(8, len(va.recs)), replace=False)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.6))
    for ax, i in zip(axes.flat, idx):
        rec = va.recs[i]
        img, gray = load_image(rec), load_mask_gray(rec)
        p = predict_soft(model, img, dev)
        ax.imshow(img)
        ax.contour(gray.astype(np.float32) / 255.0, levels=[0.5], colors=[viz.TRUE_CONTOUR], linewidths=1.2)
        ax.contour(p, levels=[0.5], colors=[viz.DETECTED_CONTOUR], linewidths=1.0, linestyles="--")
        inter = ((p > 0.5) & (gray > 127)).sum()
        union = ((p > 0.5) | (gray > 127)).sum()
        ax.set_title(f"{rec.name}  IoU {inter / max(union, 1):.3f}", fontsize=10)
        ax.set_xlabel("x (px)"), ax.set_ylabel("y (px)")
    fig.suptitle(f"U-Net on D0 val (never trained on): red = GT mask, cyan dashed = predicted 0.5 level "
                 f"(val IoU {iou_stats.get(448, float('nan')):.4f} at 448², {iou_stats.get(512, float('nan')):.4f} at 512²)",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "phase5_segmenter_val_examples.png", dpi=viz.DPI)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/phase5_segmenter.yaml"))
    ap.add_argument("--stage", choices=["all", "train", "eval"], default="all")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    seed = int(cfg["seed"])
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    logf = open(out / "train.log", "a")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    log(f"seed = {seed}; config {args.config}; stage {args.stage}")
    if args.stage in ("all", "train"):
        train(cfg, seed, log)
    if args.stage in ("all", "eval"):
        eval_val(cfg, log)


if __name__ == "__main__":
    main()
