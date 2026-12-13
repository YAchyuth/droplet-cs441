r"""Phase 8 — assemble the final figures and the results tables (CPU only, no training).

    figures/phase{1..7}/*.png ───── copy ─────► figures/final/final_NN_<what>.png
    outputs/phase{5,6,7}/*.csv|json ──────────► outputs/phase8/results_tables.md   (pasted into README.md)

    final_01_pipeline.png traces one example of each kind through the whole pipeline:

     real D0 photo ─► condition map ─┐  (trains ControlNet, Phase 2)
         (P1)            (P2)        │
                                     ▼
     analytic contour (θ_L, θ_R) ─► render ─► U-Net mask + refit: Δθ ─► keep if max|Δθ| ≤ τ   (P3 → P4 → P5)
                                                                              │
                                     real test drop ◄── ViT (θ_L, θ_R) ◄──────┘ trained on kept renders (P6 → P7)

         .-'''-.          red   = analytic / label contour or tangent
       .'       '.        cyan  = measured (U-Net mask) / predicted (ViT)
      /    θ_L   \  θ_R   yellow = substrate line
   ──●────────────●──

Usage:  python -m src.phase8_report [--config configs/phase8_report.yaml]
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
OUT = Path("outputs/phase8")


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
    if vit_run == "auto":                       # the val-selected synthetic-only run written by Phase 7
        sel = Path(cfg["phase7_preds"]).parent / "selected_synthetic_run.txt"
        vit_run = sel.read_text().strip() if sel.exists() else "c_filt_t5"
    pred_p = Path(cfg["phase7_preds"]) / f"{vit_run}_test.csv"
    if pred_p.exists():
        from src.phase6_vit import real_table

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


# ───────────────────────────── compute timeline ─────────────────────────────

def _birth(p: Path) -> float:
    """File creation time (statx via coreutils; Python 3.11 has no st_birthtime on Linux); mtime if unknown."""
    import subprocess
    try:
        w = int(subprocess.run(["stat", "-c", "%W", str(p)], capture_output=True, text=True, timeout=10).stdout)
        return float(w) if w > 0 else p.stat().st_mtime
    except (OSError, ValueError, subprocess.SubprocessError):
        return p.stat().st_mtime


def timeline_figure(cfg: dict) -> str | None:
    """Gantt chart of every logged job: start = log creation, end = last write (ViT runs: end − training minutes).
    The device of each job comes from the ordered regex rules in the config (the logs do not record it)."""
    import re
    from datetime import datetime

    import matplotlib.dates as mdates
    tc = cfg.get("timeline")
    logs = sorted(Path(cfg.get("logs_dir", "outputs/logs")).glob("*.log"))
    if not tc or not logs:
        return None
    jobs = []
    for p in logs:
        dev = next((d for rx, d in tc["devices"] if re.search(rx, p.stem)), None)
        if dev in (None, "skip"):
            continue
        t0, t1 = _birth(p), p.stat().st_mtime
        res = Path("outputs/phase6") / p.stem.replace("phase6_", "") / "result.json"
        if p.stem.startswith("phase6_") and res.exists():
            mins = json.loads(res.read_text()).get("minutes")
            if mins:
                t0 = max(t0, t1 - 60 * float(mins) - 30)       # relaunched runs reuse (truncate) their log file
        if t1 - t0 < 20:                                      # figure-only / no-op calls
            continue
        name = re.sub(r"^phase\d_", "", p.stem)
        jobs.append(dict(name=name, dev=dev, t0=t0, t1=t1, kind=next(k for rx, k in tc["kinds"] if re.search(rx, p.stem))))
    devs = tc["lanes"]
    rows, ylab, y = [], [], 0
    for d in devs:
        lane_end: list[float] = []
        for j in sorted([j for j in jobs if j["dev"] == d], key=lambda j: j["t0"]):
            k = next((i for i, e in enumerate(lane_end) if e <= j["t0"] + 1), None)
            if k is None:
                lane_end.append(j["t1"])
                k = len(lane_end) - 1
            else:
                lane_end[k] = j["t1"]
            j["y"] = y + k
            rows.append(j)
        n = max(len(lane_end), 1)
        ylab.append((y + (n - 1) / 2, d, n))
        y += n + 1
    colors = tc["colors"]
    fig, ax = plt.subplots(figsize=(17, 0.42 * y + 2.6))
    for j in rows:
        a, b = mdates.date2num(datetime.fromtimestamp(j["t0"])), mdates.date2num(datetime.fromtimestamp(j["t1"]))
        bar = ax.barh(j["y"], b - a, left=a, height=0.8, color=colors[j["kind"]], edgecolor="k", lw=0.4)[0]
        t = ax.text(a + (b - a) / 2, j["y"], j["name"], ha="center", va="center", fontsize=6.4)
        t.set_clip_path(bar)                                  # label never spills into the next bar
    busy = {}
    for d in devs:
        iv = sorted((j["t0"], j["t1"]) for j in rows if j["dev"] == d)
        tot, cur = 0.0, None
        for s, e in iv:
            if cur is None or s > cur[1]:
                tot += (cur[1] - cur[0]) if cur else 0
                cur = [s, e]
            else:
                cur[1] = max(cur[1], e)
        busy[d] = (tot + ((cur[1] - cur[0]) if cur else 0)) / 3600
    iv = sorted((j["t0"], j["t1"]) for j in rows)
    end = iv[0][1]
    for a0, a1 in iv[1:]:
        if a0 - end > 1800:                                   # ≥ 30 min with no job on any device
            g0, g1 = (mdates.date2num(datetime.fromtimestamp(t)) for t in (end, a0))
            ax.axvspan(g0, g1, color="#eeeeee", zorder=0)
            ax.text((g0 + g1) / 2, y / 2, f"no jobs {datetime.fromtimestamp(end):%H:%M}–{datetime.fromtimestamp(a0):%H:%M}\n"
                    "(session idle; all training finished at the left of this band)", ha="center", va="center",
                    fontsize=9, color=viz.INK_MUTED)
        end = max(end, a1)
    ax.set_yticks([c for c, _, _ in ylab], [f"{d}\n(busy {busy[d]:.2f} h)" for _, d, _ in ylab])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.xaxis.set_major_locator(mdates.MinuteLocator(byminute=range(0, 60, 10)))
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlabel(f"clock time on {datetime.fromtimestamp(min(j['t0'] for j in rows)):%Y-%m-%d} (HH:MM)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=k) for k, c in colors.items()], ncol=len(colors), loc="upper center",
              bbox_to_anchor=(0.5, -0.12 - 0.6 / y), fontsize=9, frameon=False)
    ax.set_title("Compute timeline of the logged jobs (start = log creation, end = last log write; stacked rows = jobs "
                 "sharing a device). All training runs on the two RTX 4090s; the CPU lane is geometry / mask fitting only.",
                 fontsize=10.5)
    fig.tight_layout()
    dst = Path("figures/phase8")
    dst.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst / "phase8_compute_timeline.png", dpi=120)
    plt.close(fig)
    (OUT / "compute_timeline.csv").parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{k: v for k, v in j.items() if k != "y"} for j in rows]).assign(
        start=lambda d: pd.to_datetime(d.t0, unit="s"), end=lambda d: pd.to_datetime(d.t1, unit="s"),
        minutes=lambda d: (d.t1 - d.t0) / 60).to_csv(OUT / "compute_timeline.csv", index=False)
    return str(dst / "phase8_compute_timeline.png")


# ───────────────────────────── tables ─────────────────────────────

def _f(x, nd=2):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def tables(cfg: dict) -> str:
    lines = ["# Results tables (generated by `python -m src.phase8_report`; do not edit by hand)", ""]
    rt_p = Path(cfg["results_table"])
    if rt_p.exists():
        t = pd.read_csv(rt_p)
        lab = yaml.safe_load(Path(cfg["phase7_config"]).read_text())["labels"]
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
            lines += ["## Phase 5 self-check (|Δθ| = |θ̂ − θ_label| per contact point, degrees)", "",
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
    ap.add_argument("--config", type=Path, default=Path("configs/phase8_report.yaml"))
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    FINAL.mkdir(parents=True, exist_ok=True)
    done, missing = [], []
    p = pipeline_figure(cfg)
    if p:
        done.append(p)
    tl = timeline_figure(cfg)
    print("timeline:", tl)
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
