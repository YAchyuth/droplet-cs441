r"""Phase 7 — evaluation on real drops (val: selection; test: reported once) + realism metrics.

    every Phase 6 run (best.pt, picked on D0 val)                  real D0 drops (mask-fit labels)
    ┌──────────────────────────────┐   crops, TTA    ┌──────────────────────────────────────────────┐
    │ (a) geometry-only            │ ─────────────►  │ val  : label_ok drops (selection only)        │
    │ (b) unfiltered diffusion     │                 │ test : label_ok drops                         │
    │ (c) filtered diffusion, τ    │                 │        primary = drops in the 66 delivered     │
    │ (d) filtered + real          │                 │                  test/ frames                 │
    │ (ref) real only, ablations   │                 │        all     = all 189 test-split frames    │
    └──────────────────────────────┘                 │        porous / smooth (hand-tagged samples)  │
                                                     └──────────────────────────────────────────────┘
    MAE(θ_L), MAE(θ_R), mean; 95 % CI = bootstrap over sample ids (frames of one drop are not independent).
    Reference estimator without any angle learning: U-Net mask (Phase 5a) → the same geometric fit.
    Realism: FID / KID (torch-fidelity, Inception-v3) of each synthetic set vs real D0 val+test, full frame
    and drop crops; every set subsampled to the same n (FID is biased by n; KID is not → KID is primary).

    Circularity: the real labels are fitted from manual masks with the instrument that also filters the
    synthetic set; nothing here is instrument-measured (goniometer). See the results' caveats.

Usage:  python -m src.phase7_eval --config configs/phase7_eval.yaml --device cuda:0 [--skip-fid | --reuse-fid]
        python -m src.phase7_eval --fid-only --device cuda:0     # FID/KID of the image sets only (needs no model)
        python -m src.phase7_eval --theta-table                  # error by label θ from the saved test predictions
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src import viz
from src.phase6_vit import real_table, syn_table
from src.train.angle_vit import AngleViT, DropCrops, MEAN, STD, predict

FIG = Path("figures/phase7")
OUT = Path("outputs/phase7")


# ───────────────────────────── metrics ─────────────────────────────

def errors(df: pd.DataFrame, pred: np.ndarray) -> pd.DataFrame:
    d = df[["name", "sample_id", "drop", "theta_L", "theta_R", "in_delivered_test", "split"]].copy()
    d["pred_L"], d["pred_R"] = pred[:, 0], pred[:, 1]
    d["ae_L"], d["ae_R"] = (d.pred_L - d.theta_L).abs(), (d.pred_R - d.theta_R).abs()
    d["ae"] = (d.ae_L + d.ae_R) / 2
    return d


def boot_ci(e: pd.DataFrame, col: str = "ae", n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 % CI of the mean of ``col`` resampling sample ids (clusters) with replacement."""
    g = e.groupby("sample_id")[col].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n, len(g)))
    means = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def theta_table(runs: list[str], edges: list[float], preds_dir: Path = OUT / "preds") -> pd.DataFrame:
    """Error by label-θ bin on D0 test-all, from the saved per-drop predictions (θ_L and θ_R pooled as contact
    points). One row per (training set, bin): signed (pred − label) and absolute error averaged over the set's
    seeds (seed runs score the same drops in the same order), the sd over seeds of the signed error, and the
    seed-0 signed error (the run that phase7_error_vs_theta.png draws)."""
    rows = []
    for base in dict.fromkeys(base_of(r) for r in runs):
        seeds = [r for r in runs if base_of(r) == base]
        parts = [pd.read_csv(preds_dir / f"{r}_test.csv") for r in seeds]
        assert all((p["name"].values == parts[0]["name"].values).all() for p in parts), f"{base}: seeds differ"
        th = np.r_[parts[0].theta_L, parts[0].theta_R]
        se = np.array([np.r_[p.pred_L - p.theta_L, p.pred_R - p.theta_R] for p in parts])   # (seeds, points)
        s0 = se[seeds.index(base)] if base in seeds else se[0]
        groups = [(f"{a:g}-{b:g}", (th >= a) & (th < b)) for a, b in zip(edges[:-1], edges[1:])]
        groups += [("<90", th < 90), (">=90", th >= 90), (">=120", th >= 120), ("all", np.isfinite(th))]
        for name, m in groups:
            k = int(m.sum())
            rows.append({"run": base, "seeds": len(seeds), "bin": name, "n_points": k,
                         "mean_signed": float(se[:, m].mean()) if k else np.nan,
                         "mean_signed_sd": float(se[:, m].mean(1).std(ddof=1)) if k and len(seeds) > 1 else np.nan,
                         "mean_abs": float(np.abs(se[:, m]).mean()) if k else np.nan,
                         "mean_signed_seed0": float(s0[m].mean()) if k else np.nan})
    return pd.DataFrame(rows)


def summarize(e: pd.DataFrame) -> dict:
    if not len(e):
        return {"n": 0}
    lo, hi = boot_ci(e)
    return {"n": int(len(e)), "n_samples": int(e.sample_id.nunique()), "mae_L": float(e.ae_L.mean()),
            "mae_R": float(e.ae_R.mean()), "mae": float(e.ae.mean()), "ci_lo": lo, "ci_hi": hi,
            "median_ae": float(np.median(np.r_[e.ae_L, e.ae_R]))}


# ───────────────────────────── segmenter + fit reference ─────────────────────────────

def segmenter_reference(df: pd.DataFrame, cfg: dict, device: str) -> np.ndarray:
    """θ from U-Net mask + mask_fit for each real drop (NaN where the fit has no valid side)."""
    from scipy import ndimage

    from src.measure.mask_fit import fit_mask
    from src.train.seg_model import UNet, predict_soft

    fit_cfg = yaml.safe_load(Path(cfg["data_config"]).read_text())["mask_fit"]
    ck = torch.load(cfg["segmenter"], map_location=device, weights_only=False)
    model = UNet(base=ck["config"]["model"]["base"], depth=ck["config"]["model"]["depth"]).to(device)
    model.load_state_dict(ck["model"])
    out = np.full((len(df), 2), np.nan)
    cache: dict = {}
    for i, r in enumerate(df.itertuples()):
        if r.image_path not in cache:
            img = np.asarray(Image.open(r.image_path).convert("RGB"))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                soft = predict_soft(model, img, device)
            cache[r.image_path] = fit_mask(np.round(soft * 255).astype(np.uint8), fit_cfg)
        fits = cache[r.image_path]
        box = (r.bbox_x0, r.bbox_y0, r.bbox_x1, r.bbox_y1)

        def iou(f):
            a0, b0, a1, b1 = f.bbox
            iw, ih = max(0, min(a1, box[2]) - max(a0, box[0]) + 1), max(0, min(b1, box[3]) - max(b0, box[1]) + 1)
            inter = iw * ih
            return inter / ((a1 - a0 + 1) * (b1 - b0 + 1) + (box[2] - box[0] + 1) * (box[3] - box[1] + 1) - inter)
        if fits:
            f = max(fits, key=iou)
            if iou(f) >= 0.5:
                out[i] = [f.L.theta if f.L.valid else np.nan, f.R.theta if f.R.valid else np.nan]
    return out


# ───────────────────────────── FID / KID ─────────────────────────────

class ImgDS(Dataset):
    def __init__(self, paths: list[str], size: int):
        self.paths, self.size = paths, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i]).convert("RGB")
        if im.size != (self.size, self.size):
            im = im.resize((self.size, self.size), Image.BICUBIC)
        return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)


class CropDS(Dataset):
    """uint8 224² drop crops (same crop rule as the ViT input)."""

    def __init__(self, df: pd.DataFrame, margin: float):
        self.ds = DropCrops(df, train=False, margin=margin)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        x, _ = self.ds[i]
        x = x.numpy().transpose(1, 2, 0) * STD + MEAN
        return torch.from_numpy(np.clip(x * 255, 0, 255).astype(np.uint8)).permute(2, 0, 1)


def fid_kid(a: Dataset, b: Dataset) -> dict:
    import torch_fidelity

    k = max(2, min(len(a), len(b), 2000) // 2)   # half-size subsets → a meaningful KID std
    m = torch_fidelity.calculate_metrics(input1=a, input2=b, cuda=True, fid=True, kid=True, kid_subset_size=k,
                                         kid_subsets=100, verbose=False, samples_find_deep=False)
    return {"fid": float(m["frechet_inception_distance"]), "kid": float(m["kernel_inception_distance_mean"]),
            "kid_std": float(m["kernel_inception_distance_std"]), "n": len(a)}


def realism(cfg: dict) -> pd.DataFrame:
    labels = cfg["labels_csv"]
    va, te = real_table("val", labels), real_table("test", labels)
    ref_imgs = pd.concat([pd.read_csv("data/splits/d0_val.csv"), pd.read_csv("data/splits/d0_test.csv")])
    ref_imgs = ref_imgs[~ref_imgs.excluded.astype(bool)].path.tolist()
    ref_full = ImgDS(ref_imgs, 448)
    ref_crop = CropDS(pd.concat([va, te], ignore_index=True), cfg["margin"])
    rows = []
    sets = {label: syn_table(Path(cfg["sets_dir"]) / f"{name}.csv", None) for name, label in cfg["realism_sets"].items()
            if (Path(cfg["sets_dir"]) / f"{name}.csv").exists()}
    n_eq = min([len(d) for d in sets.values()] + [1000])        # FID is biased by n → the same n for every set
    tr_imgs = pd.read_csv("data/splits/d0_train.csv")
    tr_imgs = tr_imgs[~tr_imgs.excluded.astype(bool)].path.sample(n=n_eq, random_state=0).tolist()
    tr_drops = real_table("train", labels).sample(n=n_eq, random_state=0)
    entries = [("real D0 train (reference)", ImgDS(tr_imgs, 448), CropDS(tr_drops, cfg["margin"]))]
    for label, d in sets.items():
        d = d.sample(n=n_eq, random_state=0)
        entries.append((label, ImgDS(d.image_path.tolist(), 512), CropDS(d, cfg["margin"])))
    for label, full, crop in entries:
        f = fid_kid(full, ref_full)
        c = fid_kid(crop, ref_crop)
        rows.append({"set": label, "n": f["n"], "fid_full": f["fid"], "kid_full": f["kid"], "kid_full_std": f["kid_std"],
                     "fid_crop": c["fid"], "kid_crop": c["kid"], "kid_crop_std": c["kid_std"]})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


# ───────────────────────────── figures ─────────────────────────────

def label_of(run: str, cfg: dict) -> str:
    return cfg["labels"].get(run, run)


def base_of(run: str) -> str:
    """Training-set name of a run: seeds 1, 2, … are stored as <name>_s1, <name>_s2 (seed 0 = <name>)."""
    return re.sub(r"_s\d+$", "", run)


def aggregate(tab: pd.DataFrame) -> pd.DataFrame:
    """One row per training set: mean / sd over seeds; CIs and counts from the seed-0 run."""
    t = tab.copy()
    t["base"] = t.run.map(base_of)
    agg = t.groupby("base", sort=False).agg(
        n_seeds=("run", "size"), n_train=("n_train", "first"), train=("train", "first"),
        val_mae=("val_mae", "mean"), val_sd=("val_mae", "std"), test_mae=("test_mae", "mean"),
        test_sd=("test_mae", "std"), test_mae_L=("test_mae_L", "mean"), test_mae_R=("test_mae_R", "mean"),
        testall_mae=("testall_mae", "mean"), testall_sd=("testall_mae", "std"), porous_mae=("porous_mae", "mean"),
        porous_sd=("porous_mae", "std"), smooth_mae=("smooth_mae", "mean"), smooth_sd=("smooth_mae", "std"))
    keep = [c for c in ("test_ci_lo", "test_ci_hi", "testall_ci_lo", "testall_ci_hi", "test_n", "testall_n",
                        "porous_n", "smooth_n", "coverage_val", "coverage_test") if c in t.columns]
    s0 = t[t.run == t.base].set_index("base")
    s0 = s0[keep].join(s0[["test_mae"]].rename(columns={"test_mae": "test_mae_s0"}))
    return agg.join(s0).reset_index().rename(columns={"base": "run"})


def ci_halfwidths(t: pd.DataFrame) -> np.ndarray:
    """Seed-0 bootstrap CI as (lower, upper) half-widths around the seed-0 MAE; drawn around the seed mean."""
    return np.abs(np.array([t.test_mae_s0 - t.test_ci_lo, t.test_ci_hi - t.test_mae_s0], dtype=float))


def fig_main_bars(agg: pd.DataFrame, tab: pd.DataFrame, cfg: dict) -> None:
    main = [r for r in cfg["main_runs"] if r in set(agg.run)]
    t = agg.set_index("run").loc[main]
    x = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(max(9, 1.6 * len(t)), 5.2))
    ax.bar(x - 0.2, t.val_mae, 0.4, color=viz.SERIES[0], label="D0 val (selection), mean over seeds")
    ax.bar(x + 0.2, t.test_mae, 0.4, yerr=ci_halfwidths(t), capsize=3, color=viz.SERIES[1],
           label="D0 test, delivered frames, mean over seeds (whiskers: seed-0 95 % CI half-widths, bootstrap over samples)")
    seeds = tab.assign(base=tab.run.map(base_of))
    for i, r in enumerate(main):
        s = seeds[seeds.base == r]
        if len(s) > 1:
            ax.scatter(np.full(len(s), i - 0.2), s.val_mae, s=10, color=viz.INK, zorder=3)
            ax.scatter(np.full(len(s), i + 0.2), s.test_mae, s=10, color=viz.INK, zorder=3,
                       label="individual seeds" if i == 0 else None)
    for i, (v, w, n) in enumerate(zip(t.val_mae, t.test_mae, t.n_seeds)):
        ax.text(i - 0.2, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + 0.2, w, f"{w:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, [f"{label_of(r, cfg)}\n(n={int(n)}, {int(k)} seed{'s' if k > 1 else ''})"
                      for r, n, k in zip(main, t.n_train, t.n_seeds)], rotation=20, ha="right", fontsize=8.5)
    ax.set_ylabel("MAE of (θ_L, θ_R) (degrees)")
    ax.set_title("Phase 7: real-drop angle error by training set (labels = mask fit)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", color=viz.GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "phase7_mae_by_trainset.png", dpi=viz.DPI)
    plt.close(fig)


def fig_error_vs_theta(errs: dict, cfg: dict) -> None:
    edges = np.arange(0, 181, 20)
    mid = (edges[:-1] + edges[1:]) / 2
    fig, axes = plt.subplots(1, 3, figsize=(21, 4.9))
    for k, run in enumerate([r for r in cfg.get("theta_runs", cfg["main_runs"]) if r in errs]):
        e = errs[run]["test_all"]
        th = np.r_[e.theta_L, e.theta_R]
        ae = np.r_[e.ae_L, e.ae_R]
        se = np.r_[e.pred_L - e.theta_L, e.pred_R - e.theta_R]
        sel = [(th >= a) & (th < b) for a, b in zip(edges[:-1], edges[1:])]
        y = [ae[m].mean() if m.sum() >= 5 else np.nan for m in sel]
        yb = [se[m].mean() if m.sum() >= 5 else np.nan for m in sel]
        col = viz.SERIES[k % len(viz.SERIES)]
        axes[0].plot(mid, y, "o-", color=col, label=label_of(run, cfg))
        axes[1].plot(mid, yb, "o-", color=col, label=f"{label_of(run, cfg)} (overall {se.mean():+.1f}°)")
    th_all = np.r_[errs[next(iter(errs))]["test_all"].theta_L, errs[next(iter(errs))]["test_all"].theta_R]
    axes[2].hist(th_all, bins=edges, color=viz.INK_MUTED)
    axes[0].set_xlabel("label θ (degrees)"), axes[0].set_ylabel("mean |error| (degrees)")
    axes[0].set_title("error vs θ on D0 test (all frames, bins with ≥ 5 contact points)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].axhline(0, color=viz.INK, lw=0.8)
    axes[1].set_xlabel("label θ (degrees)"), axes[1].set_ylabel("mean signed error, pred − label (degrees)")
    axes[1].set_title("bias vs θ (systematic offset ⇒ label-definition gap)")
    axes[1].legend(frameon=False, fontsize=7.5)
    axes[2].set_xlabel("label θ (degrees)"), axes[2].set_ylabel("contact points"), axes[2].set_title("test label distribution")
    for a in axes:
        a.grid(color=viz.GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "phase7_error_vs_theta.png", dpi=viz.DPI)
    plt.close(fig)


def fig_ablation(agg: pd.DataFrame, cfg: dict) -> None:
    t = agg.set_index("run")
    abl = cfg["ablations"]
    panels = [(k, v) for k, v in abl.items() if any(r in t.index for r in v["runs"])]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4.6), squeeze=False)
    for ax, (key, spec) in zip(axes[0], panels):
        runs = [r for r in spec["runs"] if r in t.index]
        xs = [spec["x"][spec["runs"].index(r)] for r in runs]
        xl = np.arange(len(runs))
        ls = "-" if spec.get("connect", True) else "none"     # categorical panels: no line between unrelated sets
        ax.errorbar(xl - 0.08, t.loc[runs, "val_mae"], yerr=t.loc[runs, "val_sd"].fillna(0), fmt="o", ls=ls,
                    color=viz.SERIES[0], capsize=3, label="D0 val (± sd over seeds where > 1)")
        ax.errorbar(xl + 0.08, t.loc[runs, "test_mae"], yerr=ci_halfwidths(t.loc[runs]), fmt="s", ls=ls,
                    color=viz.SERIES[1], capsize=3, label="D0 test, mean over seeds (seed-0 95 % CI half-widths)")
        for xi, r in zip(xl, runs):
            k = int(t.loc[r, "n_seeds"])
            ax.annotate(f"{k} seed{'s' if k > 1 else ''}", (xi, ax.get_ylim()[0]), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=7, color=viz.INK_MUTED)
        ax.set_xticks(xl, [f"{x}\n(n = {int(t.loc[r, 'n_train'])})" for x, r in zip(xs, runs)])
        ax.set_xlabel(spec["xlabel"]), ax.set_ylabel("MAE (degrees)"), ax.set_title(spec["title"])
        ax.grid(color=viz.GRID, lw=0.6)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=9)   # one legend, never over the data
    fig.suptitle("Phase 7 ablations — real-drop MAE (mask-fit labels); D0 val selects, D0 test is reported once",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(FIG / "phase7_ablations.png", dpi=viz.DPI)
    plt.close(fig)


def fig_overlays(e: pd.DataFrame, df: pd.DataFrame, run: str, cfg: dict) -> None:
    """Best / worst test drops: label tangents (red) vs predicted (cyan dashed) at the contact points."""
    d = df.merge(e[["name", "drop", "pred_L", "pred_R", "ae"]], on=["name", "drop"])
    d = d.sort_values("ae")
    for tag, part in (("best", d.head(8)), ("worst", d.tail(8))):
        fig, axes = plt.subplots(2, 4, figsize=(16, 9.6))
        for ax, r in zip(axes.flat, part.itertuples()):
            img = np.asarray(Image.open(r.image_path).convert("RGB"))
            s = 0.8 * r.bsize + 10
            ax.imshow(img)
            # image coords (y down): u along the substrate CP_L → CP_R, n = normal pointing up into the drop
            #   tangent at CP_L: cos θ·u + sin θ·n      tangent at CP_R: −cos θ·u + sin θ·n
            a = np.radians(r.tilt_deg)
            u, n = np.array([np.cos(a), -np.sin(a)]), np.array([-np.sin(a), -np.cos(a)])
            cl, cr = np.array([r.cp_L_x, r.cp_L_y]), np.array([r.cp_R_x, r.cp_R_y])
            L = 0.35 * r.bsize
            for cp, th_t, th_p, sgn in ((cl, r.theta_L, r.pred_L, 1), (cr, r.theta_R, r.pred_R, -1)):
                for th, col, ls in ((th_t, viz.TRUE_CONTOUR, "-"), (th_p, viz.DETECTED_CONTOUR, "--")):
                    t = np.radians(th)
                    dvec = sgn * np.cos(t) * u + np.sin(t) * n
                    ax.plot([cp[0], cp[0] + L * dvec[0]], [cp[1], cp[1] + L * dvec[1]], color=col, ls=ls, lw=1.6)
            o = (cl + cr) / 2
            ax.plot([o[0] - u[0] * s, o[0] + u[0] * s], [o[1] - u[1] * s, o[1] + u[1] * s], color=viz.BASELINE, lw=0.8)
            ax.set_xlim(r.cx - s, r.cx + s), ax.set_ylim(r.cy + s, r.cy - s)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"{r.name} #{r.drop}: label {r.theta_L:.0f}°/{r.theta_R:.0f}°\n"
                         f"pred {r.pred_L:.0f}°/{r.pred_R:.0f}° (|e| {r.ae:.1f}°)", fontsize=9)
        fig.suptitle(f"Phase 7 — {label_of(run, cfg)} on D0 test: {tag} 8 drops. red = label tangent (mask fit), "
                     f"cyan dashed = predicted, yellow = baseline", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(FIG / f"phase7_test_overlays_{tag}.png", dpi=110)
        plt.close(fig)


def fig_realism(rt: pd.DataFrame, tab: pd.DataFrame, cfg: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    x = np.arange(len(rt))
    axes[0].bar(x - 0.2, rt.kid_full * 1e3, 0.4, yerr=rt.kid_full_std * 1e3, color=viz.SERIES[0], capsize=3,
                label="full frame")
    axes[0].bar(x + 0.2, rt.kid_crop * 1e3, 0.4, yerr=rt.kid_crop_std * 1e3, color=viz.SERIES[1], capsize=3,
                label="drop crop (ViT input)")
    axes[0].set_xticks(x, rt.set, rotation=20, ha="right", fontsize=8)
    axes[0].set_ylabel("KID × 10³ vs real D0 val+test (lower = more realistic)")
    axes[0].set_title("realism of each image set"), axes[0].legend(frameon=False, fontsize=8)
    pairs = [(cfg["realism_to_run"].get(s), s) for s in rt.set]
    t = tab.set_index("run")
    pts = [(rt.loc[rt.set == s, "kid_crop"].iloc[0] * 1e3, t.loc[r, "test_mae"], s) for r, s in pairs
           if r is not None and r in t.index]
    for k, (kx, my, s) in enumerate(pts):
        axes[1].scatter(kx, my, s=60, color=viz.SERIES[k % len(viz.SERIES)], label=s)
    axes[1].set_xlabel("KID × 10³ (drop crops)"), axes[1].set_ylabel("ViT D0-test MAE (degrees)")
    axes[1].set_title("realism vs utility"), axes[1].legend(frameon=False, fontsize=8)
    for a in axes:
        a.grid(color=viz.GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(FIG / "phase7_realism.png", dpi=viz.DPI)
    plt.close(fig)


# ───────────────────────────── paired comparisons ─────────────────────────────

def _seed_avg(run: str, split: str, runs: list[str]) -> tuple[pd.DataFrame, int]:
    """Per-drop |error| averaged over the seeds of a training set (seed runs share the same drops)."""
    seeds = [r for r in runs if base_of(r) == run]
    parts = [pd.read_csv(OUT / "preds" / f"{r}_{split}.csv", dtype={"sample_id": str}) for r in seeds]
    if not parts:
        return pd.DataFrame(), 0
    d = parts[0][["name", "sample_id", "drop", "in_delivered_test"]].copy()
    d["ae"] = np.mean([q.ae.values for q in parts], axis=0)
    return d, len(parts)


def comparisons(cfg: dict, runs: list[str], selected: str) -> pd.DataFrame:
    """Paired MAE differences A − B on the same drops (negative = A better); per-drop errors averaged over each
    set's seeds; 95 % CI = bootstrap over sample ids of the per-drop differences."""
    rows = []
    for a, b, what in cfg.get("comparisons", []):
        a, b = (selected if x == "@selected" else x for x in (a, b))
        for split, src, prim in (("val", "val", False), ("test", "test", True), ("test-all", "test", False)):
            da, ka = _seed_avg(a, src, runs)
            db, kb = _seed_avg(b, src, runs)
            if not ka or not kb:
                continue
            m = da.merge(db[["name", "drop", "ae"]], on=["name", "drop"], suffixes=("_a", "_b"))
            if prim:
                m = m[m.in_delivered_test.astype(bool)]
            m["d"] = m.ae_a - m.ae_b
            lo, hi = boot_ci(m, col="d")
            rows.append({"comparison": what, "A": a, "B": b, "seeds_A": ka, "seeds_B": kb, "split": split,
                         "mae_A": m.ae_a.mean(), "mae_B": m.ae_b.mean(), "diff": m.d.mean(), "ci_lo": lo, "ci_hi": hi,
                         "n_drops": len(m), "n_samples": m.sample_id.nunique()})
    t = pd.DataFrame(rows)
    if len(t):
        fig_paired(t)
    return t


def fig_paired(t: pd.DataFrame) -> None:
    comps = list(dict.fromkeys(t.comparison))
    splits = ["val", "test", "test-all"]
    fig, axes = plt.subplots(1, 3, figsize=(19, 0.55 * len(comps) + 2.2), sharey=True)
    for ax, sp in zip(axes, splits):
        q = t[t.split == sp].set_index("comparison")
        for i, c in enumerate(comps):
            if c not in q.index:
                continue
            r = q.loc[c]
            col = viz.SERIES[0] if r.ci_hi < 0 else (viz.SERIES[1] if r.ci_lo > 0 else viz.INK_MUTED)
            ax.errorbar(r["diff"], i, xerr=[[r["diff"] - r.ci_lo], [r.ci_hi - r["diff"]]], fmt="o", color=col, capsize=3)
            ax.annotate(f"{r['diff']:+.2f}° [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]   MAE {r.mae_A:.2f} vs {r.mae_B:.2f}",
                        xy=(0.99, i - 0.3), xycoords=("axes fraction", "data"), ha="right", va="center", fontsize=7.5,
                        color=viz.INK)
        ax.axvline(0, color=viz.INK, lw=0.8)
        n = t[t.split == sp].n_drops.max()
        ax.set_title(f"D0 {sp}" + (" (selection set)" if sp == "val" else " (reported once)") + f", n ≤ {n} drops",
                     fontsize=10)
        ax.set_xlabel("MAE(A) − MAE(B) (degrees; < 0 ⇒ A better)")
        ax.grid(axis="x", color=viz.GRID, lw=0.6)
    axes[0].set_yticks(range(len(comps)), [f"{c}\n{t[t.comparison == c].A.iloc[0]} − {t[t.comparison == c].B.iloc[0]}"
                                           for c in comps], fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("Phase 7 paired comparisons on the same real drops: per-drop |error| averaged over each set's training "
                 "seeds; whiskers = 95 % bootstrap CI over sample ids (blue: A better, orange: B better, grey: not resolved)",
                 fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "phase7_paired_differences.png", dpi=viz.DPI)
    plt.close(fig)


# ───────────────────────────── main ─────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/phase7_eval.yaml"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-fid", action="store_true")
    ap.add_argument("--fid-only", action="store_true", help="only FID/KID of the image sets → realism.csv (no models)")
    ap.add_argument("--reuse-fid", action="store_true", help="use an existing realism.csv instead of recomputing")
    ap.add_argument("--theta-table", action="store_true",
                    help="only the error-by-label-θ table from the saved test predictions (no model is run)")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    FIG.mkdir(parents=True, exist_ok=True)
    (OUT / "preds").mkdir(parents=True, exist_ok=True)
    if args.theta_table:
        runs = sorted(p.parent.name for p in Path(cfg["runs_root"]).glob("*/best.pt")
                      if (OUT / "preds" / f"{p.parent.name}_test.csv").exists())
        tt = theta_table(runs, cfg["theta_bins"])
        tt.to_csv(OUT / "signed_error_by_theta.csv", index=False)
        print(tt[tt.bin.isin(["all", ">=120"])].round(2).to_string(index=False))
        return
    if args.fid_only:                     # needs only the Phase 5 sets and the real images; no model, no labels used
        with torch.cuda.device(torch.device(args.device)):
            rt = realism(cfg)
        rt.to_csv(OUT / "realism.csv", index=False)
        print(rt.to_string(index=False))
        return
    labels = cfg["labels_csv"]
    va, te = real_table("val", labels), real_table("test", labels)
    tags = pd.read_csv(cfg["substrate_tags"], dtype={"sample_id": str})
    te = te.merge(tags[["sample_id", "substrate_tag"]], on="sample_id", how="left")
    print(f"val drops {len(va)}, test drops {len(te)} (delivered frames {int(te.in_delivered_test.sum())})", flush=True)
    dl_va = DataLoader(DropCrops(va, train=False, margin=cfg["margin"]), batch_size=128, num_workers=8)
    dl_te = DataLoader(DropCrops(te, train=False, margin=cfg["margin"]), batch_size=128, num_workers=8)
    runs = sorted(p.parent.name for p in Path(cfg["runs_root"]).glob("*/best.pt"))
    rows, errs = [], {}
    for run in runs:
        ck = torch.load(Path(cfg["runs_root"]) / run / "best.pt", map_location=args.device, weights_only=False)
        model = AngleViT(ck["config"]["backbone"]).to(args.device)
        model.load_state_dict(ck["model"])
        res = json.loads((Path(cfg["runs_root"]) / run / "result.json").read_text())
        ev, et = errors(va, predict(model, dl_va, args.device)), errors(te, predict(model, dl_te, args.device))
        et["substrate_tag"] = te.substrate_tag.values
        ev.to_csv(OUT / "preds" / f"{run}_val.csv", index=False)
        et.to_csv(OUT / "preds" / f"{run}_test.csv", index=False)
        prim = et[et.in_delivered_test.astype(bool)]
        errs[run] = {"val": ev, "test": prim, "test_all": et}
        sv, sp, sa = summarize(ev), summarize(prim), summarize(et)
        spor, ssm = summarize(et[et.substrate_tag == "porous"]), summarize(et[et.substrate_tag == "smooth"])
        rows.append({"run": run, "label": label_of(run, cfg), "train": " + ".join(res["specs"]), "n_train": res["n_train"],
                     "best_step": res["best_step"], "val_mae": sv["mae"], "val_mae_L": sv["mae_L"], "val_mae_R": sv["mae_R"],
                     "test_mae": sp["mae"], "test_mae_L": sp["mae_L"], "test_mae_R": sp["mae_R"], "test_ci_lo": sp["ci_lo"],
                     "test_ci_hi": sp["ci_hi"], "test_n": sp["n"], "testall_mae": sa["mae"], "testall_ci_lo": sa["ci_lo"],
                     "testall_ci_hi": sa["ci_hi"], "testall_n": sa["n"], "porous_mae": spor.get("mae", np.nan),
                     "porous_n": spor["n"], "smooth_mae": ssm.get("mae", np.nan), "smooth_n": ssm["n"]})
        print(f"{run}: val {sv['mae']:.2f}  test {sp['mae']:.2f} [{sp['ci_lo']:.2f}, {sp['ci_hi']:.2f}]  "
              f"test-all {sa['mae']:.2f}  porous {spor.get('mae', np.nan):.2f}  smooth {ssm.get('mae', np.nan):.2f}",
              flush=True)
        del model
        torch.cuda.empty_cache()
    # trivial and geometric references
    mean_tr = real_table("train", labels)[["theta_L", "theta_R"]].values.mean(0)
    for name, pv, pt in (("ref_train_mean", np.tile(mean_tr, (len(va), 1)), np.tile(mean_tr, (len(te), 1))),
                         ("ref_segmenter_fit", segmenter_reference(va, cfg, args.device),
                          segmenter_reference(te, cfg, args.device))):
        ev, et = errors(va, pv), errors(te, pt)
        et["substrate_tag"] = te.substrate_tag.values
        cov_v, cov_t = float(np.isfinite(ev.ae).mean()), float(np.isfinite(et.ae).mean())
        ev, et = ev[np.isfinite(ev.ae)], et[np.isfinite(et.ae)]
        prim = et[et.in_delivered_test.astype(bool)]
        sv, sp, sa = summarize(ev), summarize(prim), summarize(et)
        spor, ssm = summarize(et[et.substrate_tag == "porous"]), summarize(et[et.substrate_tag == "smooth"])
        rows.append({"run": name, "label": label_of(name, cfg), "train": "-", "n_train": 0, "best_step": 0,
                     "val_mae": sv["mae"], "val_mae_L": sv["mae_L"], "val_mae_R": sv["mae_R"], "test_mae": sp["mae"],
                     "test_mae_L": sp["mae_L"], "test_mae_R": sp["mae_R"], "test_ci_lo": sp["ci_lo"], "test_ci_hi": sp["ci_hi"],
                     "test_n": sp["n"], "testall_mae": sa["mae"], "testall_ci_lo": sa["ci_lo"], "testall_ci_hi": sa["ci_hi"],
                     "testall_n": sa["n"], "porous_mae": spor.get("mae", np.nan), "porous_n": spor["n"],
                     "smooth_mae": ssm.get("mae", np.nan), "smooth_n": ssm["n"], "coverage_val": cov_v,
                     "coverage_test": cov_t})
        print(f"{name}: val {sv['mae']:.2f}  test {sp['mae']:.2f}  (coverage val {cov_v:.2f}, test {cov_t:.2f})", flush=True)
    theta_table(runs, cfg["theta_bins"]).to_csv(OUT / "signed_error_by_theta.csv", index=False)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "results_table.csv", index=False)
    agg = aggregate(tab)
    agg.to_csv(OUT / "results_by_trainset.csv", index=False)
    fig_main_bars(agg, tab, cfg)
    fig_error_vs_theta(errs, cfg)
    fig_ablation(agg, cfg)
    a = agg.set_index("run")
    cands = [r for r in cfg["synthetic_candidates"] if r in errs and r in a.index]
    best_run = min(cands, key=lambda r: a.loc[r, "val_mae"])          # chosen on D0 val only
    (OUT / "selected_synthetic_run.txt").write_text(best_run + "\n")
    print(f"val-selected synthetic-only training set: {best_run} "
          f"(mean val MAE {a.loc[best_run, 'val_mae']:.2f} over {int(a.loc[best_run, 'n_seeds'])} seeds)", flush=True)
    fig_overlays(errs[best_run]["test_all"], te, best_run, cfg)
    comp = comparisons(cfg, runs, best_run)
    comp.to_csv(OUT / "comparisons.csv", index=False)
    if len(comp):
        print(comp[["comparison", "split", "mae_A", "mae_B", "diff", "ci_lo", "ci_hi", "n_drops"]].round(2).to_string(index=False))
    if not args.skip_fid:
        if args.reuse_fid and (OUT / "realism.csv").exists():
            rt = pd.read_csv(OUT / "realism.csv")
        else:
            with torch.cuda.device(torch.device(args.device)):
                rt = realism(cfg)
            rt.to_csv(OUT / "realism.csv", index=False)
        fig_realism(rt, agg, cfg)
    print(agg[["run", "n_seeds", "n_train", "val_mae", "val_sd", "test_mae", "test_sd", "test_ci_lo", "test_ci_hi",
               "testall_mae", "porous_mae", "smooth_mae"]].to_string(index=False))


if __name__ == "__main__":
    main()
