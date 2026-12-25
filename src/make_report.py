r"""Assemble the final figures and the results tables (CPU only, no training).

    figures/<stage>/*.png ───────── copy ─────► figures/final/final_NN_<what>.png
    outputs/<stage>/*.csv|json ───────────────► outputs/report/results_tables.md

    final_01_pipeline.png traces one example of each kind through the whole pipeline:

     real D0 photo ─► condition map ─┐  (trains the ControlNet)
                                     │
                                     ▼
     analytic contour (θ_L, θ_R) ─► render ─► U-Net mask + refit: Δθ ─► keep if max|Δθ| ≤ τ
                                                                              │
                                     real test drop ◄── ViT (θ_L, θ_R) ◄──────┘ trained on kept renders

         .-'''-.          red   = analytic / label contour or tangent
       .'       '.        cyan  = measured (U-Net mask) / predicted (ViT)
      /    θ_L   \  θ_R   yellow = substrate line
   ──●────────────●──

Usage:  python -m src.make_report [--config configs/report.yaml]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from PIL import Image

from src import viz
from src.geometry import to_image_coords

FINAL = Path("figures/final")
OUT = Path("outputs/report")


def _rgb(p) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"))


def _tangents(ax, cl, cr, tilt_deg, th_l, th_r, length, col, ls="-", lw=1.8):
    """Tangent segments at the contact points (image coords, y down); θ measured inside the drop."""
    a = np.radians(tilt_deg)
    u, n = np.array([np.cos(a), -np.sin(a)]), np.array([-np.sin(a), -np.cos(a)])
    for cp, th, sgn in ((np.asarray(cl), th_l, 1), (np.asarray(cr), th_r, -1)):
        t = np.radians(th)
        d = sgn * np.cos(t) * u + np.sin(t) * n
        ax.plot([cp[0], cp[0] + length * d[0]], [cp[1], cp[1] + length * d[1]], color=col, ls=ls, lw=lw)


def _zoom(ax, cx, cy, s, H, W):
    ax.set_xlim(max(cx - s, 0), min(cx + s, W - 1)), ax.set_ylim(min(cy + s, H - 1), max(cy - s, 0))
    ax.set_xticks([]), ax.set_yticks([])


# ───────────────────────────── pipeline figure ─────────────────────────────

def pipeline_figure(cfg: dict) -> str | None:
    sc_path = Path(cfg["selfcheck_csv"])
    if not sc_path.exists():
        print("pipeline figure: no self-check csv yet, skipped")
        return None
    cont = pd.read_parquet(cfg["contours"]).set_index("id", drop=False)
    sc = pd.read_csv(sc_path)
    tau = cfg["tau"]
    cand = sc[sc[f"keep_{tau}"].astype(bool) & (sc.family == "two_arc") & ((sc.theta_L - sc.theta_R).abs() > 15) &
              sc.theta_L.between(40, 140) & sc.theta_R.between(40, 140)]
    if not len(cand):
        cand = sc[sc[f"keep_{tau}"].astype(bool)]
    r = cand.iloc[(cand.dmax - cand.dmax.median()).abs().argsort().iloc[0]]
    c = cont.loc[r.id]
    meta = pd.read_json(Path(cfg["pairs_dir"]) / "train" / "metadata.jsonl", lines=True)
    pair = meta[meta.n_drops == 1].iloc[cfg.get("pair_index", 40)]
    fig, axes = plt.subplots(1, 6, figsize=(24, 4.9))
    # 1–2: real training pair
    axes[0].imshow(_rgb(Path(cfg["pairs_dir"]) / "train" / pair.file))
    axes[0].set_title(f"① real D0 train photo\n{pair.file.replace('train__', '').replace('.png', '')} (512²)", fontsize=10)
    axes[1].imshow(_rgb(Path(cfg["pairs_dir"]) / "train" / pair.control))
    axes[1].set_title("② condition from its mask\narcs (1.5 px) ∪ substrate line → ControlNet", fontsize=10)
    # 3: analytic condition with exact labels
    cond = _rgb(c.cond_path)
    cl = to_image_coords(np.array([[c.cpL_x, c.cpL_y]]), 512)[0]
    cr = to_image_coords(np.array([[c.cpR_x, c.cpR_y]]), 512)[0]
    cx, cy = (c.bbox_x0 + c.bbox_x1) / 2, (c.bbox_y0 + c.bbox_y1) / 2
    s = 0.85 * max(c.bbox_x1 - c.bbox_x0, c.bbox_y1 - c.bbox_y0)
    axes[2].imshow(cond)
    _tangents(axes[2], cl, cr, c.tilt_deg, c.theta_L, c.theta_R, 0.35 * c.size_px, viz.TRUE_CONTOUR)
    axes[2].set_title(f"③ analytic contour {c.id} (exact labels)\nθ_L = {c.theta_L:.1f}°, θ_R = {c.theta_R:.1f}°",
                      fontsize=10)
    # 4: render
    img = _rgb(Path(cfg["render_root"]) / cfg["variant"] / "img" / f"{c.id}.png")
    axes[3].imshow(img)
    axes[3].set_title(f"④ ControlNet render ({cfg['variant']})\nfixed prompt, seed = id", fontsize=10)
    # 5: self-check
    axes[4].imshow(img)
    contour = to_image_coords(np.load(c.contour_path), 512)
    axes[4].plot(contour[:, 0], contour[:, 1], color=viz.TRUE_CONTOUR, lw=1.0)
    soft = np.asarray(Image.open(Path(cfg["softmask_root"]) / cfg["variant"] / "softmask" / f"{c.id}.png").convert("L"))
    cs, _ = cv2.findContours((soft > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for k in cs:
        if len(k) > 20:
            axes[4].plot(k[:, 0, 0], k[:, 0, 1], color=viz.DETECTED_CONTOUR, lw=1.0, ls="--")
    axes[4].set_title(f"⑤ self-check: U-Net mask (cyan) vs analytic (red)\nθ̂ = {r.theta_hat_L:.1f}°/{r.theta_hat_R:.1f}°; "
                      f"max|Δθ| {r.dmax:.2f}° ≤ τ {tau}° → kept", fontsize=9.5)
    for ax in axes[2:5]:
        _zoom(ax, cx, cy, s, 512, 512)
    # 6: ViT on a real test drop
    vit_run = cfg["vit_run"]
    if vit_run == "auto":                       # the val-selected synthetic-only run written by evaluate.py
        sel = Path(cfg["eval_preds"]).parent / "selected_synthetic_run.txt"
        vit_run = sel.read_text().strip() if sel.exists() else "c_filt_t5"
    pred_p = Path(cfg["eval_preds"]) / f"{vit_run}_test.csv"
    if pred_p.exists():
        from src.train_regressor import real_table

        e = pd.read_csv(pred_p, dtype={"sample_id": str})
        e = e[e.in_delivered_test.astype(bool)]
        te = real_table("test", cfg["labels_csv"])
        d = te.merge(e[["name", "drop", "pred_L", "pred_R", "ae"]], on=["name", "drop"])
        q = d.iloc[(d.ae - d.ae.median()).abs().argsort().iloc[0]]
        im = _rgb(q.image_path)
        axes[5].imshow(im)
        L = 0.35 * q.bsize
        _tangents(axes[5], (q.cp_L_x, q.cp_L_y), (q.cp_R_x, q.cp_R_y), q.tilt_deg, q.theta_L, q.theta_R, L,
                  viz.TRUE_CONTOUR)
        _tangents(axes[5], (q.cp_L_x, q.cp_L_y), (q.cp_R_x, q.cp_R_y), q.tilt_deg, q.pred_L, q.pred_R, L,
                  viz.DETECTED_CONTOUR, ls="--")
        _zoom(axes[5], q.cx, q.cy, 0.8 * q.bsize + 10, *im.shape[:2])
        axes[5].set_title(f"⑥ ViT ({vit_run}), real test drop {q['name']} (median error)\nlabel {q.theta_L:.0f}°/"
                          f"{q.theta_R:.0f}° (red), pred {q.pred_L:.0f}°/{q.pred_R:.0f}° (cyan)", fontsize=9.5)
    else:
        axes[5].axis("off")
    for ax in axes[:2]:
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle("Pipeline: real pairs train the boundary-conditioned generator (①–②); analytic contours with exact "
                 "angles are rendered (③–④), re-measured and filtered (⑤); a ViT trained on the kept renders is tested "
                 "on real drops (⑥)", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    dst = FINAL / "final_01_pipeline.png"
    fig.savefig(dst, dpi=120)
    plt.close(fig)
    return str(dst)


# ───────────────────────────── tables ─────────────────────────────

def _f(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def tables(cfg: dict) -> str:
    lines = ["# Results tables (generated by `python -m src.make_report`; do not edit by hand)", ""]
    rt_p = Path(cfg["results_table"])
    if rt_p.exists():
        t = pd.read_csv(rt_p)
        lab = yaml.safe_load(Path(cfg["eval_config"]).read_text())["labels"]
        order = cfg["table_order"]
        t["ord"] = [order.index(r) if r in order else len(order) for r in t.run]
        t = t.sort_values(["ord", "run"])
        lines += ["## Real-drop angle error (MAE of θ_L and θ_R, degrees; labels = mask fit)", "",
                  "Test = drops in the 66 delivered `test/` frames (primary); test-all = all frames of the 66 test "
                  "samples. Values are means over training seeds (± sd when > 1 seed); the 95 % CI is the seed-0 "
                  "run's bootstrap over sample ids. Model/τ selection used val only.", "",
                  "| model (training set) | n train | seeds | val MAE | test MAE | seed-0 95 % CI | test L / R "
                  "| test-all MAE | porous | smooth |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]

        def pm(m, s):
            return _f(m) + (f" ± {_f(s)}" if isinstance(s, float) and np.isfinite(s) else "")
        for r in t.itertuples():
            cov = ""
            if isinstance(getattr(r, "coverage_test", None), float) and np.isfinite(r.coverage_test):
                cov = f" (coverage {r.coverage_test:.0%})"
            lines.append(f"| {lab.get(r.run, r.run)} `{r.run}`{cov} | {int(r.n_train)} | {int(r.n_seeds)} | "
                         f"{pm(r.val_mae, r.val_sd)} | {pm(r.test_mae, r.test_sd)} | [{_f(r.test_ci_lo)}, {_f(r.test_ci_hi)}] "
                         f"| {_f(r.test_mae_L)} / {_f(r.test_mae_R)} | {pm(r.testall_mae, r.testall_sd)} | "
                         f"{pm(r.porous_mae, r.porous_sd)} | {pm(r.smooth_mae, r.smooth_sd)} |")
        n = t.iloc[0]
        lines += ["", f"n test drops: primary {int(n.test_n)}, test-all {int(n.testall_n)} "
                      f"(porous {int(n.porous_n)}, smooth {int(n.smooth_n)}).", ""]
    for v in cfg["selfcheck_variants"]:
        p = Path(cfg["selfcheck_dir"]) / f"selfcheck_{v}_summary.json"
        if not p.exists():
            continue
        s = json.loads(p.read_text())
        if v == cfg["selfcheck_variants"][0]:
            lines += ["## Self-check (|Δθ| = |θ̂ − θ_label| per contact point, degrees)", "",
                      "| generator | images | measurable (both sides) | median IoU | median abs Δθ | p90 abs Δθ | "
                      "instrument floor median / p90 | kept τ=3° | kept τ=5° | kept τ=8° | Δb fit (px) |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        k = s["keep_frac"]
        lines.append(f"| {v} | {s['n_images']} | {s['measurable_both_sides']} | {_f(s['median_iou'], 3)} | "
                     f"{_f(s['median_abs_dtheta'])} | {_f(s['p90_abs_dtheta'])} | {_f(s['instr_median_abs'])} / "
                     f"{_f(s['instr_p90_abs'])} | {k['3']:.0%} | {k['5']:.0%} | {k['8']:.0%} | "
                     f"{_f(s.get('law_db_px'))} |")
    lines.append("")
    rp = Path(cfg["realism_csv"])
    if rp.exists():
        r = pd.read_csv(rp)
        lines += ["## Realism vs real D0 val + test (Inception-v3; lower = closer to real)", "",
                  "| image set | n | FID full frame | KID×10³ full frame | FID drop crop | KID×10³ drop crop |",
                  "|---|---:|---:|---:|---:|---:|"]
        for x in r.itertuples():
            lines.append(f"| {x.set} | {x.n} | {_f(x.fid_full, 1)} | {_f(1e3 * x.kid_full, 1)} ± {_f(1e3 * x.kid_full_std, 1)} "
                         f"| {_f(x.fid_crop, 1)} | {_f(1e3 * x.kid_crop, 1)} ± {_f(1e3 * x.kid_crop_std, 1)} |")
        lines.append("")
    md = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results_tables.md").write_text(md)
    return md


# ───────────────────────────── main ─────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/report.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    FINAL.mkdir(parents=True, exist_ok=True)
    done, missing = [], []
    p = pipeline_figure(cfg)
    if p:
        done.append(p)
    for src, dst in cfg["copy"].items():
        if Path(src).exists():
            shutil.copy2(src, FINAL / dst)
            done.append(str(FINAL / dst))
        else:
            missing.append(src)
    md = tables(cfg)
    print(md)
    print(f"\n{len(done)} final figures in {FINAL}/")
    if missing:
        print("missing (not copied):", *missing, sep="\n  ")
    (OUT / "final_figures.json").write_text(json.dumps({"figures": done, "missing": missing}, indent=1))


if __name__ == "__main__":
    main()
