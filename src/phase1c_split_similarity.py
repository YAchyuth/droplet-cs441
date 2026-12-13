r"""Phase 1c — split-independence check: is a test sample closer to its nearest train sample than a val sample is?

    one kept frame per sample, the same backdrop slot in every split:          train: 526 samples
    frame 3 (= the delivered test frame), plain full frame                      ○  ○  ○  ○  ○  ○  ○
          │ the FULL 448² frame (not the drop crop) → 224², ImageNet norm       ○  ○  ○  ○  ○  ○  ○
          ▼                                                                     ○  ○  ○  ○  ○  ○  ○
    DINOv2-S/14 + 4 registers, pretrained = the ViT's backbone, NOT fine-tuned           ▲
          │ CLS token → unit length                                                      │ nearest by
          ▼                                                                              │ cosine distance
    test sample ● ── d = 1 − cos ───────────────────────────────────────────────────────┘ + |id gap| to it
    val sample  ● ── the same (val = 10 % of the non-test ids, random, stratified by family)
    reference   ○ ── each train sample to its nearest OTHER train sample

    Test ids are every tenth id (1, 11, …, 641) and train/val ids sit between them. If neighbouring ids share a
    session or setup, a sample's nearest train neighbour is often an adjacent id; if the test split were easier
    than val, test samples would sit closer to train than val samples do. Descriptive only: no split, model or
    threshold choice depends on it.

Usage:  python -m src.phase1c_split_similarity --device cuda:0
Writes: outputs/phase1c/split_similarity{,_samples}.csv, results/phase1c_split_similarity{,_samples}.csv,
        figures/phase1/phase1c_nn_distance.png, figures/phase1/phase1c_nn_examples.png
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from src import viz

FIG = Path("figures/phase1")
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def one_frame_per_sample(df: pd.DataFrame, frame: int) -> pd.DataFrame:
    """One kept frame per sample in the same backdrop slot for every split: the plain full frame number ``frame``
    (the delivered test frames are frame 3), else the plain frame with the closest number, else the first L/R crop.
    ``family`` becomes a sample attribute: n if any frame of the sample is an n-series crop."""
    fam = df.groupby("sample_id").family.agg(lambda f: "n" if (f == "n").any() else "plain")
    d = df[~df.excluded.astype(bool)].copy()
    d["sid"] = d.sample_id.astype(int)
    d["frame_no"] = d.frame.astype(int)
    d["side"] = d.crop_side.fillna("")
    d["crop"] = d.side != ""
    d["dframe"] = (d.frame_no - frame).abs()
    d = d.sort_values(["sid", "crop", "dframe", "frame_no", "side"]).groupby("sid", sort=True).head(1)
    return d.assign(family=d.sample_id.map(fam))


@torch.no_grad()
def embed(paths: list[str], backbone: str, device: str, size: int, batch: int = 64) -> np.ndarray:
    """Unit-length CLS embeddings of the full frames, resized to size², with the pretrained backbone."""
    from transformers import AutoModel

    model = AutoModel.from_pretrained(backbone).to(device).eval()
    out = []
    for i in range(0, len(paths), batch):
        x = np.stack([(np.asarray(Image.open(p).convert("RGB").resize((size, size), Image.BICUBIC), np.float32) / 255
                       - MEAN) / STD for p in paths[i:i + batch]])
        x = torch.from_numpy(x.transpose(0, 3, 1, 2)).to(device)
        z = model(pixel_values=x).last_hidden_state[:, 0].float()
        out.append(torch.nn.functional.normalize(z, dim=1).cpu().numpy())
    return np.concatenate(out)


def nearest(q: np.ndarray, ref: np.ndarray, exclude_self: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Cosine distance from every query to its nearest reference (unit vectors) and that reference's index;
    ``exclude_self``: q and ref are the same set in the same order, a sample is not its own neighbour."""
    d = 1.0 - q @ ref.T
    if exclude_self:
        np.fill_diagonal(d, np.inf)
    j = d.argmin(1)
    return d[np.arange(len(q)), j], j


def chance_share(q_ids: np.ndarray, ref_ids: np.ndarray, gap: int, exclude_self: bool = False) -> float:
    """Expected share of queries whose neighbour is within ``gap`` ids if the neighbour were a random reference."""
    near = np.abs(q_ids[:, None] - ref_ids[None, :]) <= gap
    if exclude_self:
        near &= q_ids[:, None] != ref_ids[None, :]
        return float((near.sum(1) / (len(ref_ids) - 1)).mean())
    return float((near.sum(1) / len(ref_ids)).mean())


def describe(dist: np.ndarray, gap: np.ndarray, max_gap: int) -> dict:
    p = np.percentile(dist, [10, 25, 50, 75, 90])
    return {"n": int(len(dist)), "dist_mean": float(dist.mean()), "dist_p10": p[0], "dist_p25": p[1],
            "dist_median": p[2], "dist_p75": p[3], "dist_p90": p[4],
            f"share_gap_le{max_gap}": float((gap <= max_gap).mean())}


def median_diff_ci(a: np.ndarray, b: np.ndarray, n: int, seed: int = 0) -> tuple[float, float, float]:
    """median(a) − median(b) with a 95 % bootstrap CI (samples resampled within each group)."""
    rng = np.random.default_rng(seed)
    bs = [np.median(rng.choice(a, len(a))) - np.median(rng.choice(b, len(b))) for _ in range(n)]
    return float(np.median(a) - np.median(b)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def fig_distance(s: pd.DataFrame, summ: pd.DataFrame, max_gap: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    groups = [("test", "test → nearest train", viz.SERIES[1]), ("val", "val → nearest train", viz.SERIES[0])]
    bins = np.linspace(0, np.percentile(s.nn_dist, 99.5) * 1.05, 36)
    ref = s[s.split == "train"].nn_dist
    axes[0].hist(ref, bins=bins, density=True, histtype="step", color=viz.INK_MUTED, lw=1.4,
                 label=f"reference: train → nearest other train (n = {len(ref)})")
    for sp, lab, col in groups:
        x = s[s.split == sp].nn_dist
        axes[0].hist(x, bins=bins, density=True, alpha=0.45, color=col, label=f"{lab} (n = {len(x)}, median {x.median():.3f})")
    t = summ[(summ["query"] == "test") & (summ.family == "all")].iloc[0]
    axes[0].set_title(f"nearest-train distance per sample (DINOv2-S CLS, full frame)\nmedian test − val = "
                      f"{t.median_diff_vs_val:+.3f} [{t.median_diff_ci_lo:+.3f}, {t.median_diff_ci_hi:+.3f}], "
                      f"Mann–Whitney p = {t.mwu_p_vs_val:.2f}", fontsize=10)
    axes[0].set_xlabel("cosine distance to the nearest train sample (1 − cos)"), axes[0].set_ylabel("density")
    axes[0].legend(frameon=False, fontsize=8)
    cats = [(1, 1, "1"), (2, max_gap, f"2–{max_gap}"), (max_gap + 1, 50, f"{max_gap + 1}–50"), (51, 200, "51–200"),
            (201, 10**6, "> 200")]
    x = np.arange(len(cats))
    for k, (sp, lab, col) in enumerate(groups):
        g = s[s.split == sp].id_gap
        share = [((g >= a) & (g <= b)).mean() for a, b, _ in cats]
        axes[1].bar(x + (k - 0.5) * 0.4, share, 0.4, color=col, label=lab)
    for sp, col in (("test", viz.SERIES[1]), ("val", viz.SERIES[0])):
        r = summ[(summ["query"] == sp) & (summ.family == "all")].iloc[0]
        axes[1].annotate(f"{sp}: {r[f'share_gap_le{max_gap}']:.0%} within {max_gap} ids "
                         f"(chance {r[f'chance_share_gap_le{max_gap}']:.0%})", xy=(0.98, 0.92 - 0.08 * (sp == 'val')),
                         xycoords="axes fraction", ha="right", fontsize=9, color=col)
    axes[1].set_xticks(x, [c[2] for c in cats])
    axes[1].set_xlabel("|sample id − id of the nearest train sample|"), axes[1].set_ylabel("share of samples")
    axes[1].set_title("is the nearest train sample an adjacent id?", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8, loc="center right")
    for a in axes:
        a.grid(color=viz.GRID, lw=0.6)
    fig.suptitle("Phase 1c — split-independence check: one frame per sample (full frame 3, the delivered test frame "
                 "slot), pretrained embedding (no fine-tuning, no labels)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / "phase1c_nn_distance.png", dpi=viz.DPI)
    plt.close(fig)


def fig_examples(s: pd.DataFrame, k: int = 4) -> None:
    """Test samples and their nearest train sample: the k closest pairs and k pairs around the median distance."""
    t = s[s.split == "test"].sort_values("nn_dist").reset_index(drop=True)
    mid = len(t) // 2
    pick = pd.concat([t.head(k), t.iloc[mid - k // 2: mid - k // 2 + k]])
    fig, axes = plt.subplots(2, 2 * k, figsize=(2.6 * 2 * k, 7.2))
    for j, r in enumerate(pick.itertuples()):
        ax_t, ax_n = axes[j // k, 2 * (j % k)], axes[j // k, 2 * (j % k) + 1]
        ax_t.imshow(Image.open(r.path).convert("RGB")), ax_n.imshow(Image.open(r.nn_path).convert("RGB"))
        ax_t.set_title(f"test id {r.sample_id}", fontsize=8.5)
        ax_n.set_title(f"nearest train id {r.nn_train_id}\nd = {r.nn_dist:.3f}, gap {r.id_gap}", fontsize=8.5)
        for a in (ax_t, ax_n):
            a.set_xticks([]), a.set_yticks([])
    axes[0, 0].set_ylabel("closest pairs", fontsize=9), axes[1, 0].set_ylabel("around the median", fontsize=9)
    fig.suptitle("Phase 1c — test frames next to their nearest train frame (DINOv2-S CLS of the full frame 3; "
                 "gap = |id difference|)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=2.5)
    fig.savefig(FIG / "phase1c_nn_examples.png", dpi=100)
    plt.close(fig)


def main() -> None:
    from scipy.stats import mannwhitneyu

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=Path("configs/phase1c_split_similarity.yaml"))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    out, gap_max = Path(cfg["out_dir"]), cfg["id_gap"]
    out.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    frames = {sp: one_frame_per_sample(pd.read_csv(Path(cfg["splits_dir"]) / f"d0_{sp}.csv",
                                                   dtype={"sample_id": str, "frame": str}), cfg["frame"])
              for sp in ("train", "val", "test")}
    for sp, f in frames.items():
        print(f"{sp}: {len(f)} samples; frame {cfg['frame']} plain for {int(((f.dframe == 0) & ~f.crop).sum())}, "
              f"other plain frame {int(((f.dframe > 0) & ~f.crop).sum())}, crop {int(f.crop.sum())}; "
              f"n-series samples {int((f.family == 'n').sum())}", flush=True)
    emb = {sp: embed(f.path.tolist(), cfg["backbone"], args.device, cfg["size"]) for sp, f in frames.items()}
    tr = frames["train"]
    tr_ids = tr["sid"].to_numpy()
    parts = []
    for sp in ("train", "val", "test"):
        f = frames[sp]
        dist, j = nearest(emb[sp], emb["train"], exclude_self=(sp == "train"))
        parts.append(pd.DataFrame({"split": sp, "sample_id": f["sid"].values, "family": f.family.values,
                                   "frame_name": f["name"].values, "path": f.path.values,
                                   "nn_train_id": tr_ids[j], "nn_path": tr.path.values[j], "nn_dist": dist,
                                   "id_gap": np.abs(f["sid"].values - tr_ids[j])}))
    s = pd.concat(parts, ignore_index=True)
    rows = []
    for sp in ("test", "val", "train"):
        for fam in ("all", "plain", "n"):
            q = s[(s.split == sp) & ((s.family == fam) | (fam == "all"))]
            if not len(q):
                continue
            rec = {"query": sp, "neighbour": "nearest other train" if sp == "train" else "nearest train",
                   "family": fam, **describe(q.nn_dist.values, q.id_gap.values, gap_max),
                   f"chance_share_gap_le{gap_max}": chance_share(q.sample_id.values, tr_ids, gap_max, sp == "train")}
            v = s[(s.split == "val") & ((s.family == fam) | (fam == "all"))]
            if sp == "test" and len(v):
                md, lo, hi = median_diff_ci(q.nn_dist.values, v.nn_dist.values, cfg["bootstrap"])
                rec.update(median_diff_vs_val=md, median_diff_ci_lo=lo, median_diff_ci_hi=hi,
                           mwu_p_vs_val=float(mannwhitneyu(q.nn_dist, v.nn_dist, alternative="two-sided").pvalue))
            rows.append(rec)
    summ = pd.DataFrame(rows)
    s.drop(columns=["path", "nn_path"]).to_csv(out / "split_similarity_samples.csv", index=False)
    summ.to_csv(out / "split_similarity.csv", index=False)
    res = Path(cfg["results_dir"])
    res.mkdir(exist_ok=True)
    shutil.copy(out / "split_similarity.csv", res / "phase1c_split_similarity.csv")
    shutil.copy(out / "split_similarity_samples.csv", res / "phase1c_split_similarity_samples.csv")
    fig_distance(s, summ, gap_max)
    fig_examples(s)
    print(summ.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
