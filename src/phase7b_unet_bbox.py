r"""Phase 7b — post-hoc robustness check: the ViT crop from the segmenter's box instead of the manual mask's box.

    Phase 7 (as reported)                          Phase 7b (this check, inference only)
    real frame + MANUAL mask box                   real frame ─► U-Net (Phase 5a, hflip TTA) ─► soft mask
    ┌──────────────────────┐                       ┌──────────────────────┐
    │  ┌──────────┐        │                       │   ┌─────────┐        │  components of the mask > 0.5 with
    │  │  .-''-.  │ manual │                       │   │ .-''-.  │ U-Net  │  ≥ 50 px (the mask_fit rule); a
    │  │ ●──────● │ box    │                       │   │●──────● │ box    │  labelled drop takes the component
    │  └──────────┘        │                       │   └─────────┘        │  whose box has IoU ≥ 0.5 with its
    └──────────────────────┘                       └──────────────────────┘  manual box: ONLY to attach the label
              │                                               │              (the crop uses the PREDICTED box)
              │   crop = centre of the box, side 1.5 × max(w, h), resized to 224² (real_table rule)
              ▼                                               ▼
       every Phase 6 checkpoint, unchanged (no retraining, no reselection; flip TTA as in Phase 7)
              └──────────────► MAE on the matched drops with each crop, and their difference

    Post-hoc: the test split is scored a second time here. No model, threshold or checkpoint choice depends on it.

Usage:  python -m src.phase7b_unet_bbox --device cuda:0
Writes: outputs/phase7b/{matches_val,matches_test,unet_bbox_runs,unet_bbox}.csv, outputs/phase7b/preds/,
        results/phase7b_unet_bbox{,_runs}.csv, figures/phase7/phase7b_{bbox_effect,bbox_examples}.png
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from matplotlib.patches import Rectangle
from PIL import Image
from scipy import ndimage
from torch.utils.data import DataLoader

from src import viz
from src.phase6_vit import real_table
from src.phase7_eval import base_of, boot_ci, errors
from src.train.angle_vit import AngleViT, DropCrops, predict

FIG = Path("figures/phase7")
SPLITS = (("val", "val", False), ("test", "test", True), ("test-all", "test", False))  # (name, table, primary only)


# ───────────────────────────── boxes ─────────────────────────────

def components(soft: np.ndarray, threshold: int, min_px: int) -> list[tuple[int, int, int, int]]:
    """Inclusive pixel boxes (x0, y0, x1, y1) of the connected components of round(255·soft) > threshold with at
    least ``min_px`` pixels: the component rule of ``src.measure.mask_fit.fit_mask``."""
    lab, n = ndimage.label(np.round(soft * 255).astype(np.uint8) > threshold)
    if n == 0:
        return []
    area = np.bincount(lab.ravel(), minlength=n + 1)
    return [(sl[1].start, sl[0].start, sl[1].stop - 1, sl[0].stop - 1)
            for k, sl in enumerate(ndimage.find_objects(lab), start=1) if sl is not None and area[k] >= min_px]


def box_iou(a, b) -> float:
    """IoU of two inclusive pixel boxes (x0, y0, x1, y1)."""
    iw = min(a[2], b[2]) - max(a[0], b[0]) + 1
    ih = min(a[3], b[3]) - max(a[1], b[1]) + 1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - inter)


def crop_geometry(x0, y0, x1, y1) -> tuple[float, float, float]:
    """(cx, cy, bsize) of an inclusive box, exactly as ``real_table`` derives them from the manual box."""
    return (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0 + 1, y1 - y0 + 1)


def match_drops(df: pd.DataFrame, boxes: dict[str, list], iou_min: float) -> pd.DataFrame:
    """Per labelled drop: the predicted component whose box overlaps the manual box most. The IoU only decides which
    angle label belongs to which component; matched drops carry the predicted box (px0, py0, px1, py1)."""
    recs = []
    for r in df.itertuples():
        man = (r.bbox_x0, r.bbox_y0, r.bbox_x1, r.bbox_y1)
        cands = boxes.get(r.image_path, [])
        ious = [box_iou(man, b) for b in cands]
        k = int(np.argmax(ious)) if ious else -1
        iou = float(ious[k]) if ious else 0.0
        ok = iou >= iou_min
        b = cands[k] if ok else (np.nan,) * 4
        recs.append({"iou": iou, "matched": ok, "n_components": len(cands), "comp": k if ok else -1,
                     "px0": b[0], "py0": b[1], "px1": b[2], "py1": b[3]})
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(recs)], axis=1)


def unet_crops(m: pd.DataFrame) -> pd.DataFrame:
    """Matched drops with the crop centre and size taken from the predicted box (the columns DropCrops reads)."""
    u = m[m.matched].copy()
    g = np.array([crop_geometry(*b) for b in u[["px0", "py0", "px1", "py1"]].to_numpy(float)]).reshape(-1, 3)
    u["cx"], u["cy"], u["bsize"] = g[:, 0], g[:, 1], g[:, 2]
    return u


def segment(paths: list[str], ckpt: str, device: str, threshold: int, min_px: int) -> tuple[dict, dict]:
    """U-Net soft mask per image (hflip-averaged, as the Phase 7 classical reference) → component boxes."""
    from src.train.seg_model import UNet, predict_soft

    ck = torch.load(ckpt, map_location=device, weights_only=False)
    model = UNet(base=ck["config"]["model"]["base"], depth=ck["config"]["model"]["depth"]).to(device)
    model.load_state_dict(ck["model"])
    boxes, masks = {}, {}
    for p in paths:
        img = np.asarray(Image.open(p).convert("RGB"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            soft = predict_soft(model, img, device)
        masks[p] = np.round(soft * 255).astype(np.uint8)
        boxes[p] = components(soft, threshold, min_px)
    return boxes, masks


# ───────────────────────────── scoring ─────────────────────────────

def per_drop(run: str, src: str, man_df: pd.DataFrame, m: pd.DataFrame, pm: np.ndarray, pu: np.ndarray,
             phase7_preds: Path) -> tuple[pd.DataFrame, float]:
    """Per-drop errors with both crops. Manual-box errors are the saved Phase 7 ones (the reported numbers); the
    recomputed manual predictions only check that this script crops and predicts exactly as Phase 7 did."""
    saved = pd.read_csv(phase7_preds / f"{run}_{src}.csv", dtype={"sample_id": str})
    assert (saved["name"].values == man_df["name"].values).all() and (saved["drop"].values == man_df["drop"].values).all()
    check = float(np.abs(pm - saved[["pred_L", "pred_R"]].values).max())
    d = saved[["name", "sample_id", "drop", "split", "in_delivered_test", "theta_L", "theta_R"]].copy()
    d["pred_L_manual"], d["pred_R_manual"], d["ae_manual"] = saved.pred_L, saved.pred_R, saved.ae
    d["iou"], d["matched"] = m.iou.values, m.matched.values
    d["pred_L_unet"], d["pred_R_unet"] = np.nan, np.nan
    d.loc[d.matched, "pred_L_unet"], d.loc[d.matched, "pred_R_unet"] = pu[:, 0], pu[:, 1]
    d["ae_unet"] = ((d.pred_L_unet - d.theta_L).abs() + (d.pred_R_unet - d.theta_R).abs()) / 2
    return d, check


def summarize(d: pd.DataFrame) -> dict:
    mt = d[d.matched.astype(bool)]
    return {"n_drops": len(d), "n_matched": len(mt), "coverage": len(mt) / max(len(d), 1),
            "mae_manual_all": d.ae_manual.mean(), "mae_manual_matched": mt.ae_manual.mean(),
            "mae_unet_matched": mt.ae_unet.mean(), "diff": mt.ae_unet.mean() - mt.ae_manual.mean()}


def split_view(d: pd.DataFrame, primary: bool) -> pd.DataFrame:
    return d[d.in_delivered_test.astype(bool)] if primary else d


def aggregate(per_run: pd.DataFrame, drops: dict, runs: list[str], labels: dict) -> pd.DataFrame:
    """One row per (training set, split): means over seeds, sd over seeds, and a 95 % CI of the seed-averaged
    per-drop difference U-Net − manual (bootstrap over sample ids, as the Phase 7 paired comparisons)."""
    rows = []
    for base in dict.fromkeys(base_of(r) for r in runs):
        seeds = [r for r in runs if base_of(r) == base]
        for sp, src, prim in SPLITS:
            q = per_run[(per_run.base == base) & (per_run.split == sp)]
            parts = [split_view(drops[r][src], prim) for r in seeds]
            mt = parts[0].matched.astype(bool).values
            dd = parts[0][["sample_id"]][mt].assign(
                d=np.mean([p.ae_unet.values[mt] - p.ae_manual.values[mt] for p in parts], axis=0))
            lo, hi = boot_ci(dd, col="d")
            rows.append({"run": base, "label": labels.get(base, base), "n_seeds": len(seeds), "split": sp,
                         "n_drops": int(q.n_drops.iloc[0]), "n_matched": int(q.n_matched.iloc[0]),
                         "coverage": float(q.coverage.iloc[0]), "mae_manual_all": q.mae_manual_all.mean(),
                         "mae_manual_matched": q.mae_manual_matched.mean(), "mae_unet_matched": q.mae_unet_matched.mean(),
                         "mae_unet_sd": q.mae_unet_matched.std(), "diff": q["diff"].mean(), "diff_sd": q["diff"].std(),
                         "diff_ci_lo": lo, "diff_ci_hi": hi})
    return pd.DataFrame(rows)


# ───────────────────────────── figures ─────────────────────────────

def fig_effect(agg: pd.DataFrame, per_run: pd.DataFrame, runs: list[str]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(21, 5.8))
    for ax, (sp, _, _) in zip(axes, SPLITS):
        t = agg[agg.split == sp].set_index("run").reindex([r for r in runs if r in set(agg.run)])
        x = np.arange(len(t))
        ax.bar(x - 0.2, t.mae_manual_matched, 0.4, color=viz.SERIES[0], label="crop from the manual-mask box (as reported)")
        ax.bar(x + 0.2, t.mae_unet_matched, 0.4, color=viz.SERIES[1], label="crop from the U-Net box (this check)")
        pr = per_run[per_run.split == sp]
        for i, r in enumerate(t.index):
            s = pr[pr.base == r]
            if len(s) > 1:
                ax.scatter(np.full(len(s), i - 0.2), s.mae_manual_matched, s=9, color=viz.INK, zorder=3)
                ax.scatter(np.full(len(s), i + 0.2), s.mae_unet_matched, s=9, color=viz.INK, zorder=3,
                           label="individual seeds" if i == 0 else None)
            top = np.nanmax(np.r_[s.mae_manual_matched, s.mae_unet_matched])
            ax.text(i, top + 0.12, f"Δ {t.loc[r, 'diff']:+.2f}°\n[{t.loc[r, 'diff_ci_lo']:+.2f}, {t.loc[r, 'diff_ci_hi']:+.2f}]",
                    ha="center", va="bottom", fontsize=7.5)
        r0 = t.iloc[0]
        ax.set_title(f"D0 {sp}: U-Net box matched for {int(r0.n_matched)} of {int(r0.n_drops)} drops "
                     f"(coverage {r0.coverage:.0%})", fontsize=10)
        ax.set_xticks(x, [f"{t.loc[r, 'label']}\n({int(t.loc[r, 'n_seeds'])} seed{'s' if t.loc[r, 'n_seeds'] > 1 else ''})"
                          for r in t.index], rotation=25, ha="right", fontsize=8)
        ax.set_ylabel("MAE of (θ_L, θ_R) on the matched drops (degrees)")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.grid(axis="y", color=viz.GRID, lw=0.6)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Phase 7b — post-hoc check, test scored a second time (no choice depends on it): the same checkpoints "
                 "with the crop from the U-Net box instead of the manual-mask box.\nBars = mean over seeds on the same "
                 "matched drops; Δ = U-Net − manual with 95 % bootstrap CI over sample ids", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.92))
    fig.savefig(FIG / "phase7b_bbox_effect.png", dpi=viz.DPI)
    plt.close(fig)


def fig_examples(m: pd.DataFrame, masks: dict, margin: float, k: int = 8) -> None:
    """D0 val drops with the lowest box IoU (unmatched first): manual box and crop (red), U-Net box, crop and mask
    outline (cyan)."""
    pick = pd.concat([m[~m.matched].sort_values("iou").head(k // 2), m[m.matched].sort_values("iou")])
    pick = pick.head(k)
    fig, axes = plt.subplots(2, (k + 1) // 2, figsize=(4.2 * ((k + 1) // 2), 8.8))
    for ax, r in zip(axes.flat, pick.itertuples()):
        img = np.asarray(Image.open(r.image_path).convert("RGB"))
        ax.imshow(img)
        ax.contour((masks[r.image_path] > 127).astype(float), levels=[0.5], colors=[viz.DETECTED_CONTOUR],
                   linewidths=0.8)
        boxes = [((r.bbox_x0, r.bbox_y0, r.bbox_x1, r.bbox_y1), viz.TRUE_CONTOUR, "-")]
        if r.matched:
            boxes.append(((r.px0, r.py0, r.px1, r.py1), viz.DETECTED_CONTOUR, "--"))
        for (x0, y0, x1, y1), col, ls in boxes:
            ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0 + 1, y1 - y0 + 1, fill=False, ec=col, ls=ls, lw=1.4))
            cx, cy, b = crop_geometry(x0, y0, x1, y1)
            s = margin * b
            ax.add_patch(Rectangle((cx - s / 2, cy - s / 2), s, s, fill=False, ec=col, ls=":", lw=1.0))
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"{r.name} drop {r.drop}: box IoU {r.iou:.2f}\n"
                     f"{'matched' if r.matched else 'no component with IoU ≥ 0.5'}", fontsize=9)
    for ax in axes.flat[len(pick):]:
        ax.axis("off")
    fig.suptitle("Phase 7b on D0 val: manual-mask box and its ViT crop (red, solid / dotted) vs the U-Net box and crop "
                 "(cyan, dashed / dotted) and the U-Net mask outline; lowest-IoU drops", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "phase7b_bbox_examples.png", dpi=110)
    plt.close(fig)


# ───────────────────────────── main ─────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/phase7b_unet_bbox.yaml"))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    ecfg = yaml.safe_load(Path(cfg["eval_config"]).read_text())
    fit = yaml.safe_load(Path(ecfg["data_config"]).read_text())["mask_fit"]
    out = Path(cfg["out_dir"])
    (out / "preds").mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    phase7_preds = Path("outputs/phase7/preds")

    tables = {s: real_table(s, ecfg["labels_csv"]) for s in ("val", "test")}
    paths = sorted(set(tables["val"].image_path) | set(tables["test"].image_path))
    boxes, masks = segment(paths, ecfg["segmenter"], args.device, fit["mask_threshold"], fit["min_component_px"])
    matches = {}
    for s, df in tables.items():
        m = match_drops(df, boxes, cfg["match_iou"])
        shared = m[m.matched].duplicated(["image_path", "comp"], keep=False).sum()
        m.drop(columns=["image_path"]).to_csv(out / f"matches_{s}.csv", index=False)
        matches[s] = m
        print(f"{s}: {len(paths)} frames segmented in all; {int(m.matched.sum())}/{len(m)} drops matched "
              f"(IoU ≥ {cfg['match_iou']}); median IoU of matched {m[m.matched].iou.median():.3f}; "
              f"{int(shared)} drops share a component", flush=True)

    runs = sorted(p.parent.name for p in Path(ecfg["runs_root"]).glob("*/best.pt")
                  if (phase7_preds / f"{p.parent.name}_test.csv").exists())
    reported = pd.read_csv("outputs/phase7/results_table.csv").set_index("run")
    rows, drops, checks = [], {}, {}
    for run in runs:
        ck = torch.load(Path(ecfg["runs_root"]) / run / "best.pt", map_location=args.device, weights_only=False)
        model = AngleViT(ck["config"]["backbone"]).to(args.device)
        model.load_state_dict(ck["model"])
        drops[run] = {}
        for s, df in tables.items():
            dl_m = DataLoader(DropCrops(df, train=False, margin=ecfg["margin"]), batch_size=128, num_workers=8)
            dl_u = DataLoader(DropCrops(unet_crops(matches[s]), train=False, margin=ecfg["margin"]), batch_size=128,
                              num_workers=8)
            d, checks[f"{run}_{s}"] = per_drop(run, s, df, matches[s], predict(model, dl_m, args.device),
                                               predict(model, dl_u, args.device), phase7_preds)
            d.to_csv(out / "preds" / f"{run}_{s}.csv", index=False)
            drops[run][s] = d
        for sp, src, prim in SPLITS:
            rec = {"run": run, "base": base_of(run), "split": sp, **summarize(split_view(drops[run][src], prim))}
            col = {"val": "val_mae", "test": "test_mae", "test-all": "testall_mae"}[sp]
            assert abs(rec["mae_manual_all"] - reported.loc[run, col]) < 1e-6, (run, sp)   # = the reported number
            rows.append(rec)
        r = {q["split"]: q for q in rows[-3:]}
        print(f"{run}: " + "  ".join(f"{sp} {r[sp]['mae_manual_matched']:.2f}→{r[sp]['mae_unet_matched']:.2f}"
                                     for sp, _, _ in SPLITS) + f"  | manual re-crop check {max(checks[f'{run}_val'], checks[f'{run}_test']):.3f}°",
              flush=True)
        del model
        torch.cuda.empty_cache()

    per_run = pd.DataFrame(rows)
    agg = aggregate(per_run, drops, runs, ecfg["labels"])
    per_run.to_csv(out / "unet_bbox_runs.csv", index=False)
    agg.to_csv(out / "unet_bbox.csv", index=False)
    res = Path(cfg["results_dir"])
    res.mkdir(exist_ok=True)
    shutil.copy(out / "unet_bbox.csv", res / "phase7b_unet_bbox.csv")
    shutil.copy(out / "unet_bbox_runs.csv", res / "phase7b_unet_bbox_runs.csv")
    summary = {"frames_segmented": len(paths), "match_iou": cfg["match_iou"],
               "coverage": {sp: float(agg[agg.split == sp].coverage.iloc[0]) for sp, _, _ in SPLITS},
               "max_abs_manual_recrop_diff_deg": max(checks.values()), "runs": runs,
               "note": "post-hoc; test scored a second time; no choice depends on it"}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    fig_effect(agg, per_run, cfg["figure_runs"])
    fig_examples(matches["val"], masks, ecfg["margin"])
    show = agg[agg.run.isin(cfg["figure_runs"])]
    print(show[["run", "split", "n_matched", "n_drops", "mae_manual_all", "mae_manual_matched", "mae_unet_matched",
                "diff", "diff_ci_lo", "diff_ci_hi"]].round(3).to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
