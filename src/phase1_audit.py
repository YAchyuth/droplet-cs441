r"""Phase 1b — real-data audit: mask-fitted angle labels for every D0 drop, figures, porous tags.

    one D0 frame (448×448 photo + JPEG silhouette mask; several drops possible)
    ┌──────────────────────────────┐
    │  backdrop        .-''-.      │      per connected component of (mask > 127):
    │      .-''''-.   /      \     │
    │     /        \ |   #1   |    │      sub-pixel contour ──► baseline (longest straight run)
    │    |    #0    ||        |    │            │
    │ ═══●══════════●●════════●═══ │ ◄── substrate line y' = 0 (tilt α)
    │  substrate                   │            ▼
    └──────────────────────────────┘      left / right arc split at the apex
                                          local circle on the lowest 50 % of each side arc
            y' ↑     .-''-.                 (center (x_c, y_c), radius R)
               │   ╱       ╲              b = −y_c ,   θ = arccos(b / R)   (secant-circle law, CLAUDE.md §3)
           ────●──┼─────────●──── x'      side INVALID if its arc touches the image border
             CP_L │ b      CP_R          side CONFIDENT if |θ − θ(half window)| ≤ 4° and rms ≤ 1 px

    label_ok(drop) = valid & confident on BOTH sides & frame not excluded
    gt_source = "mask_fit"  (fitted from manual masks — NOT instrument-measured; see DATASETS.md)

Writes
    data/labels/real_drops.csv            one row per drop (every frame of every split, excluded kept + flagged)
    data/labels/test_substrate_tags.csv   (written by hand after looking at the test sheets; read here if present)
    figures/phase1/phase1_grid16_{train,val,test}.png, phase1_image_sizes.png, phase1_theta_hist.png,
    figures/phase1/phase1_maskfit_qa_<k>.png, phase1_split_counts.png, phase1_test_porous_sheet_<k>.png

Usage (repo root):
    python -m src.phase1_audit --config configs/phase1_data.yaml            # labels + all figures
    python -m src.phase1_audit --config configs/phase1_data.yaml --step sheets   # only the test sheets
"""

from __future__ import annotations

import argparse
import json
import random
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from tqdm import tqdm

from src import viz
from src.data.splits import load_split
from src.geometry import to_image_coords
from src.measure.mask_fit import DropFit, fit_mask
from src.viz.contact_sheet import contact_sheet
from src.viz.overlays import _side_arc
from src.viz.plots import style_axes

FIG = Path("figures/phase1")
TAGS_CSV = Path("data/labels/test_substrate_tags.csv")
SPLITS = ("train", "val", "test")
SIDES = ("L", "R")
CFG: dict = {}


# ───────────────────────────── labels ─────────────────────────────

def load_all_rows() -> pd.DataFrame:
    """Every frame of every split (excluded frames included and flagged)."""
    parts = [load_split(s, purpose="eval", include_excluded=True) for s in SPLITS]
    df = pd.concat(parts, ignore_index=True)
    df["crop_side"] = df["crop_side"].fillna("")
    df["exclude_reason"] = df["exclude_reason"].fillna("")
    return df


def contact_point_img(f: DropFit, side: str, H: int) -> tuple[float, float]:
    """Image-coords (x, y) of one side's local-circle contact point (NaN if the side is invalid)."""
    sf = getattr(f, side)
    if not sf.valid or not np.isfinite(sf.contact_x):
        return float("nan"), float("nan")
    p = to_image_coords(f.baseline.from_frame(np.array([[sf.contact_x, 0.0]])), H)[0]
    return float(p[0]), float(p[1])


def drop_rows(job: dict) -> list[dict]:
    gray = np.asarray(Image.open(job["mask_path"]).convert("L"))
    H = gray.shape[0]
    fits = fit_mask(gray, CFG)
    rows = []
    for f in fits:
        r = {k: job[k] for k in ("name", "src_split", "sample_id", "frame", "crop_side", "family", "split",
                                 "excluded", "exclude_reason", "path", "mask_path")}
        r |= dict(
            drop=f.comp_idx, n_drops_in_frame=len(fits),
            bbox_x0=f.bbox[0], bbox_y0=f.bbox[1], bbox_x1=f.bbox[2], bbox_y1=f.bbox[3],
            area_px=f.area_px, height_px=f.height_px, base_len_px=f.baseline.length, tilt_deg=f.tilt_deg,
            origin_x=float(f.baseline.origin[0]), origin_y=float(f.baseline.origin[1]),
            theta_whole=f.theta_whole,
        )
        for s in SIDES:
            sf = getattr(f, s)
            cx, cy = contact_point_img(f, s, H)
            r |= {
                f"theta_{s}": sf.theta, f"theta_{s}_half": sf.theta_half, f"theta_{s}_circle": sf.theta_circle,
                f"theta_{s}_poly": sf.theta_poly, f"valid_{s}": sf.valid, f"confident_{s}": sf.confident,
                f"rms_{s}": sf.local.rms if sf.local is not None else np.nan, f"reason_{s}": sf.reason,
                f"cp_{s}_x": cx, f"cp_{s}_y": cy,
            }
        r["label_ok"] = bool(r["valid_L"] and r["valid_R"] and r["confident_L"] and r["confident_R"]
                             and not r["excluded"])
        r["gt_source"] = "mask_fit"
        r["in_delivered_test"] = job["src_split"] == "test"
        rows.append(r)
    return rows


def _init(cfg: dict) -> None:
    CFG.update(cfg)


def compute_labels(frames: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    jobs = frames.to_dict("records")
    with Pool(cfg["workers"], initializer=_init, initargs=(cfg["mask_fit"],)) as pool:
        rows = [r for rs in tqdm(pool.imap(drop_rows, jobs, chunksize=8), total=len(jobs), desc="mask fit")
                for r in rs]
    df = pd.DataFrame(rows).sort_values(["split", "src_split", "sample_id", "name", "drop"],
                                        key=lambda c: c.astype(int) if c.name == "sample_id" else c)
    return df.reset_index(drop=True)


def regression_check(df: pd.DataFrame, inherited: Path) -> dict:
    """Compare θ with the 2026-10-27 run of the same instrument (same masks, same settings)."""
    old = pd.read_csv(inherited)
    m = df.merge(old[["src_split", "name", "drop", "gt_theta_L", "gt_theta_R"]], on=["src_split", "name", "drop"],
                 how="outer", indicator=True)
    out = {"n_new": int(len(df)), "n_old": int(len(old)), "n_matched": int((m._merge == "both").sum())}
    both = m[m._merge == "both"]
    for s in SIDES:
        a, b = both[f"theta_{s}"].to_numpy(float), both[f"gt_theta_{s}"].to_numpy(float)
        fin = np.isfinite(a) & np.isfinite(b)
        out[f"max_abs_diff_{s}"] = float(np.max(np.abs(a[fin] - b[fin]))) if fin.any() else float("nan")
        out[f"nan_pattern_mismatch_{s}"] = int((np.isfinite(a) != np.isfinite(b)).sum())
    return out


# ───────────────────────────── figures ─────────────────────────────

def grid16(frames: pd.DataFrame, drops: pd.DataFrame, split: str, seed: int) -> Path:
    kept = frames[(frames.split == split) & ~frames.excluded]
    pick = kept.sample(16, random_state=seed)
    n_ok = drops[(drops.split == split) & drops.label_ok].groupby("name").size()
    imgs, masks, titles = [], [], []
    for r in pick.itertuples():
        imgs.append(np.asarray(Image.open(r.path).convert("RGB")))
        masks.append(np.asarray(Image.open(r.mask_path).convert("L")) > 127)
        titles.append(f"{r.name} ({r.src_split}/)  label_ok drops: {int(n_ok.get(r.name, 0))}")
    sub = drops[drops.split == split]
    return contact_sheet(
        imgs, masks, titles, FIG / f"phase1_grid16_{split}.png", ncols=4, tile_in=3.3,
        suptitle=(f"D0 {split}: 16 random kept frames (red = GT mask outline, threshold 127). "
                  f"Split: {kept.sample_id.nunique()} samples, {len(kept)} frames, "
                  f"{int(sub.label_ok.sum())} label_ok drops"))


def image_sizes_fig(frames: pd.DataFrame, drops: pd.DataFrame) -> Path:
    sizes = []
    for p in frames.path:
        with Image.open(p) as im:
            sizes.append(im.size)
    cnt = pd.Series([f"{w}×{h}" for w, h in sizes]).value_counts()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    ax.bar(cnt.index, cnt.values, color=viz.SERIES[0], width=0.4)
    ax.bar_label(ax.containers[0], fontsize=9)
    ax.set_xlabel("image size W×H (px)"), ax.set_ylabel("frames")
    ax.set_title(f"Image sizes (all {len(frames)} frames)")
    bw = drops.bbox_x1 - drops.bbox_x0 + 1
    bh = drops.bbox_y1 - drops.bbox_y0 + 1
    bins = np.arange(0, 449, 8)
    for ax, v, lab in ((axes[1], bw, "width"), (axes[2], bh, "height")):
        ax.hist(v[~drops.excluded], bins=bins, color=viz.SERIES[1], alpha=0.55, label=f"all drops (n={int((~drops.excluded).sum())})")
        ax.hist(v[drops.label_ok], bins=bins, color=viz.SERIES[0], alpha=0.8, label=f"label_ok drops (n={int(drops.label_ok.sum())})")
        ax.set_xlabel(f"drop bounding-box {lab} (px, at 448×448)"), ax.set_ylabel("drops")
        ax.set_title(f"Drop {lab}: median {np.median(v[drops.label_ok]):.0f} px (label_ok)")
        ax.legend(frameon=False, fontsize=8)
    for a in axes:
        style_axes(a)
    fig.suptitle("Phase 1: D0 image and drop sizes (kept frames)", fontsize=12)
    fig.tight_layout()
    path = FIG / "phase1_image_sizes.png"
    fig.savefig(path, dpi=viz.DPI)
    plt.close(fig)
    return path


def theta_hist_fig(drops: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharex=True)
    bins = np.arange(0, 181, 5)
    for ax, split in zip(axes, SPLITS):
        d = drops[(drops.split == split) & drops.label_ok]
        for i, s in enumerate(SIDES):
            ax.hist(d[f"theta_{s}"], bins=bins, histtype="step", lw=1.8, color=viz.SERIES[i],
                    label=f"θ_{s} (median {d[f'theta_{s}'].median():.1f}°)")
        ax.set_xlim(0, 180)
        ax.set_xlabel("contact angle θ (deg), mask-fitted local circle")
        ax.set_ylabel("drops")
        ax.set_title(f"D0 {split}: {len(d)} label_ok drops in {d.name.nunique()} frames")
        ax.legend(frameon=False, fontsize=8)
        style_axes(ax)
    fig.suptitle("Phase 1: distribution of real contact-angle labels (gt_source = mask_fit; both sides confident)",
                 fontsize=12)
    fig.tight_layout()
    path = FIG / "phase1_theta_hist.png"
    fig.savefig(path, dpi=viz.DPI)
    plt.close(fig)
    return path


def split_counts_fig(frames: pd.DataFrame, drops: pd.DataFrame) -> tuple[Path, pd.DataFrame]:
    rows = []
    for s in SPLITS:
        f = frames[frames.split == s]
        k = f[~f.excluded]
        d = drops[(drops.split == s) & ~drops.excluded]
        rows.append(dict(split=s, samples=k.sample_id.nunique(), frames_kept=len(k), frames_excluded=int(f.excluded.sum()),
                         drops=len(d), label_ok_drops=int(d.label_ok.sum()),
                         label_ok_drops_delivered_test=int((d.label_ok & d.in_delivered_test).sum())))
    tab = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    cols = ["samples", "frames_kept", "frames_excluded", "drops", "label_ok_drops"]
    x = np.arange(len(SPLITS))
    w = 0.8 / len(cols)
    for i, c in enumerate(cols):
        b = ax.bar(x + i * w, tab[c], w * 0.92, color=viz.SERIES[i], label=c.replace("_", " "))
        ax.bar_label(b, fontsize=7)
    ax.set_xticks(x + w * (len(cols) - 1) / 2, SPLITS)
    ax.set_yscale("log")
    ax.set_ylabel("count (log scale)")
    ax.set_xlabel("frozen split (by sample id)")
    ax.set_title("Phase 1: D0 split sizes (samples / frames / drops / drops with a confident label on both sides)")
    ax.legend(frameon=False, fontsize=8, ncol=3)
    style_axes(ax)
    fig.tight_layout()
    path = FIG / "phase1_split_counts.png"
    fig.savefig(path, dpi=viz.DPI)
    plt.close(fig)
    return path, tab


def qa_drop_fig(row: pd.Series, k: int) -> Path:
    """Zoomed QA overlay of one label_ok drop: contour (red), baseline (yellow), local circles (cyan),
    tangents (white dashed), θ text."""
    img = np.asarray(Image.open(row.path).convert("RGB"))
    gray = np.asarray(Image.open(row.mask_path).convert("L"))
    H, W = gray.shape
    fits = fit_mask(gray, CFG)
    f = next(x for x in fits if x.comp_idx == int(row["drop"]))
    bl = f.baseline
    x0, y0, x1, y1 = f.bbox
    m = 0.35 * max(x1 - x0, y1 - y0) + 12
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    axes[0].imshow(img)
    axes[0].add_patch(plt.Rectangle((x0 - m, y0 - m), x1 - x0 + 2 * m, y1 - y0 + 2 * m, fill=False,
                                    ec=viz.BASELINE, lw=1.2))
    axes[0].set_title(f"{row.split}: {row.src_split}/{row['name']} (drop #{int(row['drop'])} boxed)", fontsize=10)
    axes[0].set_xlabel("x (px)"), axes[0].set_ylabel("y (px, image coords)")
    ax = axes[1]
    ax.imshow(img)
    c = to_image_coords(f.contour, H)
    ax.plot(np.r_[c[:, 0], c[0, 0]], np.r_[c[:, 1], c[0, 1]], color=viz.TRUE_CONTOUR, lw=1.2, label="mask contour (sub-px)")
    half = 0.5 * bl.length + 0.6 * max(bl.length, 20)
    b = to_image_coords(bl.from_frame(np.array([[-half, 0.0], [half, 0.0]])), H)
    ax.plot(b[:, 0], b[:, 1], color=viz.BASELINE, lw=1.2, label=f"baseline (tilt {f.tilt_deg:+.2f}°)")
    for side in SIDES:
        sf = getattr(f, side)
        arc = _side_arc(f, side)
        if arc is not None:
            a = to_image_coords(bl.from_frame(arc), H)
            ax.plot(a[:, 0], a[:, 1], color=viz.DETECTED_CONTOUR, lw=1.4,
                    label="local circle fits" if side == "L" else None)
        th = np.radians(sf.theta)
        d = np.array([np.cos(th), np.sin(th)]) if side == "L" else np.array([-np.cos(th), np.sin(th)])
        L = 0.8 * max(f.height_px, 15)
        seg = np.array([[sf.contact_x, 0.0], [sf.contact_x + L * d[0], L * d[1]]])
        s = to_image_coords(bl.from_frame(seg), H)
        ax.plot(s[:, 0], s[:, 1], color="white", ls="--", lw=1.4, label="tangent at contact" if side == "L" else None)
        ax.plot(s[0, 0], s[0, 1], "o", ms=4, color=viz.BASELINE)
    ax.set_xlim(x0 - m, x1 + m)
    ax.set_ylim(y1 + m, y0 - m)
    ax.text(0.02, 0.98, f"θ_L = {f.L.theta:.1f}°  (half-window {f.L.theta_half:.1f}°)\n"
                        f"θ_R = {f.R.theta:.1f}°  (half-window {f.R.theta_half:.1f}°)\n"
                        f"full side circles: {f.L.theta_circle:.1f}° / {f.R.theta_circle:.1f}°",
            transform=ax.transAxes, va="top", ha="left", color="white", fontsize=9, family="monospace",
            bbox=dict(fc="black", alpha=0.6, lw=0, pad=3))
    ax.legend(loc="lower right", fontsize=7, framealpha=0.6)
    ax.set_xlabel("x (px)"), ax.set_ylabel("y (px, image coords)")
    ax.set_title("zoom: mask-fit label (local-circle tangent, gt_source = mask_fit)", fontsize=10)
    fig.tight_layout()
    path = FIG / f"phase1_maskfit_qa_{k:02d}.png"
    fig.savefig(path, dpi=viz.DPI)
    plt.close(fig)
    return path


def test_sheets(frames: pd.DataFrame, drops: pd.DataFrame, per_sheet: int = 22) -> list[Path]:
    """One delivered test/ frame per test sample id; tag (porous / smooth) in the title if tagged."""
    t = frames[(frames.split == "test") & (frames.src_split == "test")].copy()
    t = t.sort_values("sample_id", key=lambda c: c.astype(int)).drop_duplicates("sample_id")
    tags = {}
    if TAGS_CSV.exists():
        tg = pd.read_csv(TAGS_CSV, dtype={"sample_id": str})
        tags = dict(zip(tg.sample_id, tg.substrate_tag))
    n_ok = drops[drops.label_ok].groupby("name").size()
    paths = []
    rows = list(t.itertuples())
    for k in range(0, len(rows), per_sheet):
        chunk = rows[k:k + per_sheet]
        imgs, masks, titles = [], [], []
        for r in chunk:
            imgs.append(np.asarray(Image.open(r.path).convert("RGB")))
            masks.append(np.asarray(Image.open(r.mask_path).convert("L")) > 127)
            tag = tags.get(r.sample_id, "untagged").upper()
            ex = " EXCLUDED" if r.excluded else ""
            titles.append(f"id {r.sample_id} [{tag}]{ex}  ok={int(n_ok.get(r.name, 0))}")
        p = contact_sheet(imgs, masks, titles, FIG / f"phase1_test_porous_sheet_{k // per_sheet + 1}.png",
                          ncols=6, tile_in=3.0,
                          suptitle=("D0 test samples (delivered test/ frame per sample id) — substrate tag "
                                    "[POROUS = concrete/mortar/cementitious, SMOOTH = other]; ok = label_ok drops"))
        paths.append(p)
    return paths


# ───────────────────────────── main ─────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/phase1_data.yaml"))
    ap.add_argument("--step", choices=["all", "figures", "sheets"], default="all")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    seed = cfg.get("seed", 0)
    random.seed(seed), np.random.seed(seed)
    _init(cfg["mask_fit"])
    FIG.mkdir(parents=True, exist_ok=True)
    frames = load_all_rows()
    out_csv = Path(cfg["labels_csv"])
    if args.step == "sheets":
        drops = pd.read_csv(out_csv, dtype={"sample_id": str})
        for p in test_sheets(frames, drops):
            print("wrote", p)
        return

    if args.step == "all":
        drops = compute_labels(frames, cfg)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        drops.to_csv(out_csv, index=False)
        print(f"wrote {out_csv}: {len(drops)} drops in {drops.name.nunique()} frames")
    else:
        drops = pd.read_csv(out_csv, dtype={"sample_id": str})
        drops["crop_side"] = drops["crop_side"].fillna("")
        drops["exclude_reason"] = drops["exclude_reason"].fillna("")
    reg = regression_check(drops, Path("data/inherited/d0_drops_2026-10-27.csv"))
    print("regression vs 2026-10-27:", reg)

    for s in SPLITS:
        print("wrote", grid16(frames, drops, s, seed))
    print("wrote", image_sizes_fig(frames, drops))
    print("wrote", theta_hist_fig(drops))
    p, tab = split_counts_fig(frames, drops)
    print("wrote", p)
    ok = drops[drops.label_ok]
    qa = ok.sample(10, random_state=seed)
    for k, (_, r) in enumerate(qa.iterrows()):
        print("wrote", qa_drop_fig(r, k))
    for p in test_sheets(frames, drops):
        print("wrote", p)

    # summary numbers
    summ = {"regression": reg, "splits": tab.to_dict("records")}
    for s in SPLITS:
        d = drops[(drops.split == s) & drops.label_ok]
        th = pd.concat([d.theta_L, d.theta_R])
        summ[f"theta_{s}"] = {"median": float(th.median()), "p5": float(th.quantile(0.05)),
                              "p95": float(th.quantile(0.95)), "n_sides": int(len(th))}
    ok_all = drops[drops.label_ok]
    th = pd.concat([ok_all.theta_L, ok_all.theta_R])
    summ["theta_all"] = {"median": float(th.median()), "p5": float(th.quantile(0.05)), "p95": float(th.quantile(0.95))}
    summ["asym_abs_median"] = float((ok_all.theta_L - ok_all.theta_R).abs().median())
    summ["tilt_abs_median"] = float(drops.tilt_deg.abs().median())
    summ["valid_sides"] = int(drops.valid_L.sum() + drops.valid_R.sum())
    summ["confident_sides"] = int(drops.confident_L.sum() + drops.confident_R.sum())
    summ["n_sides"] = int(2 * len(drops))
    Path("outputs/phase1").mkdir(parents=True, exist_ok=True)
    Path("outputs/phase1/phase1_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
