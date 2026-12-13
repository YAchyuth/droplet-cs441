r"""Phase 5 — geometric self-check of every generated image (the label filter).

    generated photo (512²) ──► U-Net (trained on real D0-train masks only) ──► soft mask
                                                                                  │
          analytic mask (Phase 3) ──► pick the predicted component that overlaps it (IoU)
                                                                                  ▼
          sub-pixel contour ──► frame of the ANALYTIC substrate line (origin, tilt known exactly)
                                                                                  ▼
          per side: circle through the arc points > band above the line ──► θ̂ where it meets the line

            .-'''-.        Δθ_side = θ̂_side − θ_label,side
          .'       '.       keep(τ) = both sides valid  and  max(|Δθ_L|, |Δθ_R|) ≤ τ,
         / side circle\               τ ∈ {3°, 5°, 8°}
     ───●──── band ───●───   given line y' = 0;  points with y' < band (5 px at 448² = 5.7 px at 512²)
       CP_L          CP_R    are ignored (U-Net edges are wavy there);  θ̂ = arccos(b / R)

    Why not the Phase-1 label rule (local circle + baseline re-fitted on the predicted mask)? Phase 5a
    measured it on D0 val U-Net masks: median |Δθ| 3.4°, p90 69°, coverage 38 % at 512² (the re-fitted
    baseline tilts on wavy bottom edges). Known baseline + side circle: median 1.6°, p90 6.0°, coverage 96 %
    (outputs/phase5/segmenter_eval.json). Renders have an exact analytic line and exact circular sides, so
    this isolates the contour-shape error. The Phase-1 rule is still computed (theta_p1_*) for comparison.

    Floor: the identical estimator run on the analytic mask itself (no diffusion, no U-Net) gives the
    error of the instrument alone; the diffusion + segmentation error is what exceeds it.

    Error law (hypothesis, CLAUDE.md §3): a contact/baseline error Δb moves the angle by
        Δθ ≈ κ_c · Δb / sin θ,   κ_c = 1/R   ⇒   implied Δb = |Δθ|·R·sin θ  (should be flat in θ)

Outputs
  outputs/phase5/<variant>/softmask/<id>.png       U-Net soft masks (uint8)
  outputs/phase5/selfcheck_<variant>.csv           one row per image (labels, θ̂, Δθ, IoU, keep_τ)
  outputs/phase5/sets/<set>.csv                    training sets for Phase 6
  figures/phase5/phase5_*.png

Usage:  python -m src.phase5_selfcheck --config configs/phase5_selfcheck.yaml --variant cn --device cuda:1 --limit 2000
        python -m src.phase5_selfcheck --variant cn --tag 8k      # all renders → *_cn_8k sets (size ablation)
        python -m src.phase5_selfcheck --variant cn --figures-only   # redraw figures from the saved csv
"""

from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from scipy import ndimage
from scipy.optimize import least_squares
from tqdm import tqdm

from src import viz
from src.geometry import to_image_coords, to_math_coords
from src.measure.mask_fit import component_contour, fit_mask

FIG = Path("figures/phase5")
STATE: dict = {}


# ───────────────────────────── segmentation (GPU) ─────────────────────────────

def segment_all(ids: list[str], img_dir: Path, out_dir: Path, ckpt: Path, device: str) -> None:
    from src.train.seg_model import UNet, predict_soft

    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not (out_dir / f"{i}.png").exists()]
    if not todo:
        return
    ck = torch.load(ckpt, map_location=device, weights_only=False)
    mc = ck["config"]["model"]
    model = UNet(base=mc["base"], depth=mc["depth"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    for i in tqdm(todo, desc="segment", mininterval=10):
        img = np.asarray(Image.open(img_dir / f"{i}.png").convert("RGB"))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = predict_soft(model, img, device)
        Image.fromarray(np.round(np.clip(p, 0, 1) * 255).astype(np.uint8)).save(out_dir / f"{i}.png")


# ───────────────────────────── measurement (CPU pool) ─────────────────────────────

def _side_vals(fit, side: str) -> tuple[float, bool, bool]:
    s = getattr(fit, side)
    return (float(s.theta) if s.valid else float("nan")), bool(s.valid), bool(s.confident)


def _best_fit(fits, bbox) -> object | None:
    """Fit whose bbox overlaps the analytic drop bbox the most (image coords)."""
    if not fits:
        return None
    x0, y0, x1, y1 = bbox

    def ov(f):
        a0, b0, a1, b1 = f.bbox
        iw, ih = max(0, min(a1, x1) - max(a0, x0)), max(0, min(b1, y1) - max(b0, y0))
        return iw * ih
    best = max(fits, key=ov)
    return best if ov(best) > 0 else None


def _kb_sides(gray: np.ndarray, comp: np.ndarray, origin: np.ndarray, alpha: float) -> dict:
    """Side-circle θ per side with the analytic substrate line given → {side: (θ, valid)}."""
    from src.phase5_segmenter import fit_known_baseline

    cfg, kb_cfg = STATE["fit_cfg"], STATE["kb_cfg"]
    H, W = gray.shape
    c_img = component_contour(gray, comp, cfg["mask_threshold"], cfg["dilate_px"])
    kb = fit_known_baseline(to_math_coords(c_img, H), c_img, H, W, kb_cfg, origin, alpha)
    out = {}
    for s in ("L", "R"):
        th = float(kb[s].theta_circle) if kb[s].valid else float("nan")
        out[s] = (th, bool(kb[s].valid and np.isfinite(th)))
    return out


def measure_one(job: dict) -> dict:
    cfg = STATE["fit_cfg"]
    thr = cfg["mask_threshold"]
    row = {"id": job["id"]}
    origin, alpha = np.array([job["origin_x"], job["origin_y"]], float), float(np.radians(job["tilt_deg"]))
    ana = np.asarray(Image.open(job["mask_path"]).convert("L"))
    a_bin = ana > thr
    bbox = (job["bbox_x0"], job["bbox_y0"], job["bbox_x1"], job["bbox_y1"])
    # instrument floor: the same estimator on the analytic mask (no diffusion, no U-Net)
    la, na = ndimage.label(a_bin)
    floor = _kb_sides(ana, la == (np.argmax(np.bincount(la.ravel())[1:]) + 1), origin, alpha) if na else None
    for side in ("L", "R"):
        row[f"theta_instr_{side}"], row[f"valid_instr_{side}"] = floor[side] if floor else (np.nan, False)
    soft = np.asarray(Image.open(job["soft_path"]).convert("L"))
    lab, n = ndimage.label(soft > thr)
    row["n_comp"] = int(n)
    best_k, best_iou = 0, 0.0
    for k in range(1, n + 1):
        comp = lab == k
        inter = (comp & a_bin).sum()
        if inter == 0:
            continue
        iou = inter / (comp | a_bin).sum()
        if iou > best_iou:
            best_k, best_iou = k, float(iou)
    row["iou"] = best_iou
    row["extra_drops"] = int(sum(1 for k in range(1, n + 1) if k != best_k and (lab == k).sum() >= 50))
    if best_k == 0:
        for side in ("L", "R"):
            row[f"theta_hat_{side}"], row[f"valid_{side}"], row[f"conf_{side}"] = np.nan, False, False
            row[f"theta_p1_{side}"] = np.nan
        row["fail"] = "no_drop"
        return row
    comp = lab == best_k
    meas = _kb_sides(soft, comp, origin, alpha)
    for side in ("L", "R"):
        th, v = meas[side]
        row[f"theta_hat_{side}"], row[f"valid_{side}"], row[f"conf_{side}"] = th, v, v
    row["fail"] = "" if (meas["L"][1] or meas["R"][1]) else "fit_failed"
    # comparison only: the Phase-1 label rule (local circle, baseline re-fitted) on the same component
    keep = ndimage.binary_dilation(comp, iterations=3)
    f = _best_fit(fit_mask(np.where(keep, soft, 0).astype(np.uint8), cfg), bbox)
    for side in ("L", "R"):
        row[f"theta_p1_{side}"] = _side_vals(f, side)[0] if f else np.nan
    if f is not None:
        row["tilt_hat_p1"] = float(np.degrees(f.baseline.alpha))
        row["height_hat"] = float(f.height_px)
    return row


def _init(fit_cfg, band_px_448):
    STATE["fit_cfg"] = fit_cfg
    STATE["kb_cfg"] = dict(fit_cfg, skip_px=band_px_448 * 512 / 448)


# ───────────────────────────── figures ─────────────────────────────

def _long(df: pd.DataFrame) -> pd.DataFrame:
    """One row per side: θ label, Δθ (diffusion), Δθ (instrument), R."""
    parts = []
    for s in ("L", "R"):
        parts.append(pd.DataFrame({
            "id": df.id, "side": s, "theta": df[f"theta_{s}"], "d": df[f"d_{s}"], "d_instr": df[f"d_instr_{s}"],
            "d_p1": df[f"d_p1_{s}"],
            "R": df[f"R_{s}"], "valid": df[f"valid_{s}"]}))
    return pd.concat(parts, ignore_index=True)


def fit_error_law(theta: np.ndarray, R: np.ndarray, d: np.ndarray) -> tuple[float, float]:
    """Robust fit |Δθ|(rad) ≈ c0 + Δb / (R sin θ) → (Δb px, c0 deg). Soft-L1 loss."""
    ok = np.isfinite(d) & np.isfinite(theta) & np.isfinite(R)
    th, r, y = np.radians(theta[ok]), R[ok], np.radians(np.abs(d[ok]))

    def res(p):
        return p[0] + p[1] / (r * np.sin(th)) - y
    sol = least_squares(res, [0.01, 0.5], loss="soft_l1", f_scale=np.radians(2.0))
    return float(sol.x[1]), float(np.degrees(sol.x[0]))


def figures(df: pd.DataFrame, variant: str, cfg: dict) -> dict:
    FIG.mkdir(parents=True, exist_ok=True)
    L = _long(df)
    v = L[L.valid]
    taus = cfg["taus"]
    stats = {}
    # 1. Δθ histogram (diffusion vs instrument floor)
    fig, ax = plt.subplots(figsize=(8, 4.6))
    bins = np.linspace(-30, 30, 121)
    ax.hist(np.clip(v.d, -30, 30), bins=bins, color=viz.SERIES[0], alpha=0.75,
            label=f"generated image (U-Net + fit), n = {len(v)} sides")
    li = L[np.isfinite(L.d_instr)]
    ax.hist(np.clip(li.d_instr, -30, 30), bins=bins, color=viz.SERIES[1], alpha=0.6,
            label=f"analytic mask (instrument floor), n = {len(li)}")
    lp = L[np.isfinite(L.d_p1)]
    ax.hist(np.clip(lp.d_p1, -30, 30), bins=bins, histtype="step", color=viz.INK_MUTED, lw=1.2,
            label=f"same U-Net masks, Phase-1 rule (refitted baseline), n = {len(lp)}")
    for t in taus:
        ax.axvline(t, color=viz.INK_MUTED, ls=":", lw=1), ax.axvline(-t, color=viz.INK_MUTED, ls=":", lw=1)
    ax.set_xlabel("Δθ = θ̂ − θ_label (degrees, clipped to ±30°)"), ax.set_ylabel("contact points")
    ax.set_yscale("log")
    ax.set_title(f"Phase 5 self-check ({variant}): median |Δθ| = {np.median(np.abs(v.d)):.2f}° "
                 f"(floor {np.median(np.abs(li.d_instr)):.2f}°); dotted = τ ∈ {taus}°")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / f"phase5_dtheta_hist_{variant}.png", dpi=viz.DPI)
    plt.close(fig)
    # 2. Δθ vs θ with the 1/sin θ law
    db, c0 = fit_error_law(v.theta.values, v.R.values, v.d.values)
    dbi, c0i = fit_error_law(li.theta.values, li.R.values, li.d_instr.values)
    stats.update(law_db_px=db, law_c0_deg=c0, law_db_px_instr=dbi, law_c0_deg_instr=c0i)
    edges = np.arange(10, 171, 10)
    mid = (edges[:-1] + edges[1:]) / 2
    med = [np.median(np.abs(v.d[(v.theta >= a) & (v.theta < b)])) if ((v.theta >= a) & (v.theta < b)).any() else np.nan
           for a, b in zip(edges[:-1], edges[1:])]
    medi = [np.median(np.abs(li.d_instr[(li.theta >= a) & (li.theta < b)])) for a, b in zip(edges[:-1], edges[1:])]
    Rm = float(np.median(v.R))
    th = np.linspace(8, 172, 200)
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    ax = axes[0]
    ax.scatter(v.theta, np.clip(v.d, -40, 40), s=3, alpha=0.25, color=viz.SERIES[0], rasterized=True)
    ax.axhline(0, color=viz.INK, lw=0.8)
    ax.set_xlabel("θ_label (degrees)"), ax.set_ylabel("Δθ (degrees, clipped ±40°)")
    ax.set_title("signed error per contact point")
    ax = axes[1]
    ax.plot(mid, med, "o-", color=viz.SERIES[0], label="generated: binned median |Δθ|")
    ax.plot(mid, medi, "s-", color=viz.SERIES[1], label="instrument floor (analytic mask)")
    ax.plot(th, c0 + np.degrees(db / (Rm * np.sin(np.radians(th)))), "--", color=viz.INK,
            label=f"fit c0 + Δb/(R sin θ): Δb = {db:.2f} px, c0 = {c0:.2f}° (R = median {Rm:.0f} px)")
    ax.set_ylim(0, max(np.nanmax(med) * 1.3, 2))
    ax.set_xlabel("θ_label (degrees)"), ax.set_ylabel("median |Δθ| (degrees)")
    ax.set_title("error vs θ and the curvature law Δθ ≈ κ_c·Δb / sin θ")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[2]
    implied = np.abs(np.radians(v.d)) * v.R * np.sin(np.radians(v.theta))
    medb = [np.median(implied[(v.theta >= a) & (v.theta < b)]) for a, b in zip(edges[:-1], edges[1:])]
    ax.plot(mid, medb, "o-", color=viz.SERIES[0])
    ax.set_xlabel("θ_label (degrees)"), ax.set_ylabel("implied Δb = |Δθ|·R·sin θ (px)")
    ax.set_title("law check: flat ⇔ Δθ ∝ 1/(R sin θ)")
    for a in axes:
        a.grid(color=viz.GRID, lw=0.6)
    fig.suptitle(f"Phase 5 ({variant}): does diffusion preserve the contact angle?", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / f"phase5_dtheta_vs_theta_{variant}.png", dpi=viz.DPI)
    plt.close(fig)
    # 3. acceptance vs τ and vs θ
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    tt = np.linspace(0.5, 20, 60)
    axes[0].plot(tt, [(df.dmax <= t).mean() * 100 for t in tt], color=viz.SERIES[0])
    for t in taus:
        axes[0].axvline(t, color=viz.INK_MUTED, ls=":")
        axes[0].annotate(f"{(df.dmax <= t).mean() * 100:.0f}%", (t, (df.dmax <= t).mean() * 100), fontsize=9)
    axes[0].set_xlabel("threshold τ on max(|Δθ_L|, |Δθ_R|) (degrees)"), axes[0].set_ylabel("images kept (%)")
    axes[0].set_title("acceptance vs τ")
    tm = (df.theta_L + df.theta_R) / 2
    for k, t in enumerate(taus):
        acc = [(df.dmax[(tm >= a) & (tm < b)] <= t).mean() * 100 for a, b in zip(edges[:-1], edges[1:])]
        axes[1].plot(mid, acc, "o-", color=viz.SERIES[k], label=f"τ = {t}°")
    axes[1].set_xlabel("mean θ_label (degrees)"), axes[1].set_ylabel("images kept (%)")
    axes[1].set_title("acceptance vs θ"), axes[1].legend(frameon=False)
    for a in axes:
        a.grid(color=viz.GRID, lw=0.6)
    fig.suptitle(f"Phase 5 ({variant}): how many renders pass the Δθ filter, overall and by contact angle "
                 f"(n = {len(df)} images)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / f"phase5_acceptance_{variant}.png", dpi=viz.DPI)
    plt.close(fig)
    # the numbers behind figures 2–3, as tables (per contact point by θ_label; per image by mean θ_label)
    tb = [(10, 20), (20, 30), (30, 60), (60, 90), (90, 120), (120, 150), (150, 160), (160, 170)]
    rows = []
    for a, b in tb:
        m = (v.theta >= a) & (v.theta < b)
        mi = (tm >= a) & (tm < b)
        rows.append({"theta_lo": a, "theta_hi": b, "n_sides": int(m.sum()),
                     "median_abs_dtheta": float(np.median(np.abs(v.d[m]))) if m.any() else np.nan,
                     "mean_signed_dtheta_clip40": float(np.clip(v.d[m], -40, 40).mean()) if m.any() else np.nan,
                     "n_images_mean_theta": int(mi.sum()),
                     **{f"keep_frac_t{t}": float((df.dmax[mi] <= t).mean()) if mi.any() else np.nan for t in taus}})
    pd.DataFrame(rows).to_csv(Path(cfg["out_root"]) / f"selfcheck_{variant}_by_theta.csv", index=False)
    return stats


def best_worst_figure(df: pd.DataFrame, cont: pd.DataFrame, variant: str, cfg: dict, img_dir: Path,
                      soft_dir: Path) -> None:
    ok = df[np.isfinite(df.dmax)].sort_values("dmax")
    groups = (("best", ok.head(8)), ("worst", ok.tail(8)))
    fig, axes = plt.subplots(4, 8, figsize=(26, 14))
    for g, (name, part) in enumerate(groups):
        for j, r in enumerate(part.itertuples()):
            c = cont.loc[r.id]
            im = np.asarray(Image.open(img_dir / f"{r.id}.png").convert("RGB"))
            soft = np.asarray(Image.open(soft_dir / f"{r.id}.png").convert("L")) / 255.0
            contour = to_image_coords(np.load(c.contour_path), 512)
            w, h = c.bbox_x1 - c.bbox_x0, c.bbox_y1 - c.bbox_y0
            s = 0.75 * max(w, h) + 12
            cx, cy = (c.bbox_x0 + c.bbox_x1) / 2, (c.bbox_y0 + c.bbox_y1) / 2
            ext = (max(cx - s, 0), min(cx + s, 511), min(cy + s, 511), max(cy - s, 0))
            for k, ax in enumerate((axes[2 * g, j], axes[2 * g + 1, j])):
                ax.imshow(im)
                if k == 1:
                    ax.plot(*np.vstack([contour, contour[:1]]).T, color=viz.TRUE_CONTOUR, lw=1.0)
                    ax.contour(soft, levels=[0.5], colors=[viz.DETECTED_CONTOUR], linewidths=0.9, linestyles="--")
                ax.set_xlim(ext[0], ext[1]), ax.set_ylim(ext[2], ext[3])
                ax.set_xticks([]), ax.set_yticks([])
            axes[2 * g, j].set_title(f"{r.id} label {r.theta_L:.0f}°/{r.theta_R:.0f}°\n"
                                     f"meas {r.theta_hat_L:.1f}°/{r.theta_hat_R:.1f}°  (max|Δθ| {r.dmax:.1f}°)",
                                     fontsize=9)
        axes[2 * g, 0].set_ylabel(f"{name} 8\nphoto", fontsize=11)
        axes[2 * g + 1, 0].set_ylabel(f"{name} 8\nred = analytic\ncyan = measured", fontsize=10)
    fig.suptitle(f"Phase 5 ({variant}): best and worst renders by max |Δθ| (measurable images only)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / f"phase5_best_worst_{variant}.png", dpi=100)
    plt.close(fig)


def write_sets(df: pd.DataFrame, cont: pd.DataFrame, variant: str, cfg: dict, img_dir: Path, tag: str = "") -> dict:
    """variant may carry a tag (e.g. cn_8k); the geometry-only set gets the same tag (geom_only_8k)."""
    out = Path(cfg["sets_dir"])
    out.mkdir(parents=True, exist_ok=True)
    cols = ["id", "theta_L", "theta_R", "bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1", "split_syn"]
    base = cont.loc[df.id].reset_index(drop=True)[cols]
    sizes = {}

    def put(name: str, part: pd.DataFrame, paths: list[str]) -> None:
        p = part.copy()
        p.insert(1, "image_path", paths)
        p.to_csv(out / f"{name}.csv", index=False)
        sizes[name] = len(p)

    put("geom_only" + (f"_{tag}" if tag else ""), base, [cont.loc[i, "silhouette_path"] for i in base.id])
    put(f"unfiltered_{variant}", base, [str(img_dir / f"{i}.png") for i in base.id])
    for t in cfg["taus"]:
        k = df[f"keep_{t}"].values
        put(f"filtered_{variant}_t{t}", base[k], [str(img_dir / f"{i}.png") for i in base.id[k]])
    return sizes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/phase5_selfcheck.yaml"))
    ap.add_argument("--variant", default="cn")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--limit", type=int, default=0, help="only the first N rendered ids")
    ap.add_argument("--tag", default="", help="suffix for csv / sets / figures (e.g. 8k), keeps other runs intact")
    ap.add_argument("--figures-only", action="store_true",
                    help="redraw the figures from the saved csv (no segmentation, sets and summary untouched)")
    args = ap.parse_args()
    vtag = args.variant + (f"_{args.tag}" if args.tag else "")
    cfg = yaml.safe_load(args.config.read_text())
    if args.figures_only:
        df = pd.read_csv(Path(cfg["out_root"]) / f"selfcheck_{vtag}.csv")
        cont = pd.read_parquet(cfg["contours"]).set_index("id", drop=False)
        figures(df, vtag, cfg)
        best_worst_figure(df, cont, vtag, cfg, Path(cfg["render_root"]) / args.variant / "img",
                          Path(cfg["out_root"]) / args.variant / "softmask")
        print(f"redrew figures for {vtag}")
        return
    fit_cfg = yaml.safe_load(Path(cfg["data_config"]).read_text())["mask_fit"]
    cont = pd.read_parquet(cfg["contours"]).set_index("id", drop=False)
    img_dir = Path(cfg["render_root"]) / args.variant / "img"
    ids = [i for i in cont.id if (img_dir / f"{i}.png").exists()]
    if args.limit:
        ids = ids[:args.limit]
    print(f"{len(ids)} rendered images for {args.variant}", flush=True)
    soft_dir = Path(cfg["out_root"]) / args.variant / "softmask"
    segment_all(ids, img_dir, soft_dir, Path(cfg["segmenter"]), args.device)
    jobs = [{"id": i, "mask_path": cont.loc[i, "mask_path"], "soft_path": str(soft_dir / f"{i}.png"),
             **{k: float(cont.loc[i, k]) for k in ("bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1", "origin_x", "origin_y",
                                                   "tilt_deg")}} for i in ids]
    with Pool(cfg["workers"], initializer=_init, initargs=(fit_cfg, cfg["kb_band_px"])) as pool:
        rows = list(tqdm(pool.imap(measure_one, jobs, chunksize=8), total=len(jobs), desc="measure", mininterval=10))
    m = pd.DataFrame(rows)
    df = cont.loc[m.id, ["id", "theta_L", "theta_R", "family", "symmetric", "R_L", "R_R", "H"]].reset_index(drop=True)
    df = df.merge(m, on="id")
    for s in ("L", "R"):
        df[f"d_{s}"] = df[f"theta_hat_{s}"] - df[f"theta_{s}"]
        df[f"d_instr_{s}"] = df[f"theta_instr_{s}"] - df[f"theta_{s}"]
        df[f"d_p1_{s}"] = df[f"theta_p1_{s}"] - df[f"theta_{s}"]
    meas = df.valid_L & df.valid_R
    df["dmax"] = np.where(meas, np.maximum(df.d_L.abs(), df.d_R.abs()), np.nan)
    for t in cfg["taus"]:
        df[f"keep_{t}"] = meas & (df.dmax <= t)
    out = Path(cfg["out_root"])
    df.to_csv(out / f"selfcheck_{vtag}.csv", index=False)
    stats = figures(df, vtag, cfg)
    best_worst_figure(df, cont, vtag, cfg, img_dir, soft_dir)
    sizes = write_sets(df, cont, vtag, cfg, img_dir, args.tag)
    li = np.r_[df.d_instr_L, df.d_instr_R]
    summary = {
        "variant": vtag, "n_images": len(df), "measurable_both_sides": int(meas.sum()),
        "no_drop": int((df.fail == "no_drop").sum()), "median_iou": float(df.iou.median()),
        "images_with_extra_drops": int((df.extra_drops > 0).sum()),
        "median_abs_dtheta": float(np.nanmedian(np.abs(np.r_[df.d_L, df.d_R]))),
        "mean_abs_dtheta": float(np.nanmean(np.abs(np.r_[df.d_L, df.d_R]))),
        "p90_abs_dtheta": float(np.nanpercentile(np.abs(np.r_[df.d_L, df.d_R]), 90)),
        "instr_median_abs": float(np.nanmedian(np.abs(li))), "instr_p90_abs": float(np.nanpercentile(np.abs(li), 90)),
        "p1_rule_median_abs": float(np.nanmedian(np.abs(np.r_[df.d_p1_L, df.d_p1_R]))),
        "p1_rule_p90_abs": float(np.nanpercentile(np.abs(np.r_[df.d_p1_L, df.d_p1_R]), 90)),
        "p1_rule_coverage_sides": float(np.isfinite(np.r_[df.d_p1_L, df.d_p1_R]).mean()),
        "coverage_sides": float(np.isfinite(np.r_[df.d_L, df.d_R]).mean()),
        "keep_frac": {str(t): float(df[f"keep_{t}"].mean()) for t in cfg["taus"]}, "set_sizes": sizes, **stats}
    (out / f"selfcheck_{vtag}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
