> Full write-up (all tables, ablations, robustness checks, per-phase notes, limitations, reproduction). The short version is the [README](../README.md).

# Synthetic droplets with analytic contact-angle labels → a ViT angle estimator (CS 441 final project)

**Question.** Does a boundary-conditioned diffusion model preserve measurable droplet geometry well enough that
synthetic images with *analytic* contact-angle labels can train a real-world contact-angle estimator?

### Geometry

Each drop side is a circle of radius R cut by the substrate line at signed distance b, so θ = arccos(b/R); sample
θ uniformly and set b = R·cos θ. The sensitivity Δθ ≈ Δb/(R·sin θ) motivates our error-law test.

[![secant explorer: drag b/R, the contact angle and error curve update](../figures/final/secant_explorer.gif)](https://yachyuth.github.io/secant_explorer.html)

*Animated preview. Click it to open the interactive explorer (drag the slider yourself): https://yachyuth.github.io/secant_explorer.html*

```
real D0 photos + masks ─► [P2] fine-tune SD 1.5 + ControlNet on (contour map → photo) ─┐
                                                                                       ├─► [P4] render ─► [P5] re-measure θ, keep |Δθ| ≤ τ ─► [P6] ViT (θ_L, θ_R) ─► [P7] real test
analytic contours with exact θ_L, θ_R (secant circle / two-arc) ─► [P3] same contour-map format ┘
```

![pipeline](../figures/final/final_01_pipeline.png)

## Results

**Short answer: partly.** Conditional diffusion keeps the contact angle to a median of 3.1° (p90 10.5°). A ViT
trained on filtered diffusion renders with analytic labels reaches **3.84° (95 % CI [3.26, 4.29], seed-0
bootstrap over samples; seed sd 0.23)** on real test drops, vs 7.80° for plain silhouettes, and is 1.7° behind a
ViT trained on 3,474 real drops (2.12 ± 0.08°). The 3.1° is measured on 8000 renders (angle re-measured from the
image vs the analytic label, per contact point; the fitting code alone contributes 0.03°, the segmenter about
1.6°). The 3.84° model is the val-selected synthetic set (746 renders that passed a 5° self-check, 3 training
seeds), scored on the 60 primary D0 test drops. It uses no real *labels* in ViT training, but real data enters
in three other places: (1) the ControlNet is fine-tuned on the 3,894 real D0 training photos; (2) the
self-check segmenter is trained on D0 training masks; (3) the ViT checkpoint (and τ) is selected on real D0 val
labels, and several synthetic-only runs peak at step 250, the first evaluation (5 of the 26 synthetic-only runs,
7 more at step 500; the selected set's three seeds at 250 / 500 / 500 of 2000 steps; `results/results_table.csv`,
column `best_step`). The Phase-3 contour sampler also matches drop size, position, substrate height and tilt to
D0 train. The self-check filter adds only a little; adding filtered renders to a small real set (500 drops)
helps slightly. All "ground truth" here is fitted from manual masks, and every real crop is centred on the manual
mask's bounding box (see the limitations).

![MAE by training set](../figures/final/final_20_mae_by_trainset.png)

Main comparison (MAE of θ_L and θ_R in degrees, mean ± sd over training seeds; test = the 60 drops in the
delivered `test/` frames, reported once (re-scored post hoc only for the box check below); CI = seed-0 run,
bootstrap over sample ids; test-all = all 200 label_ok drops of the 66 test samples, split into porous/mortar
127 and smooth 73):

| training set | n train | seeds | D0 val | D0 test | 95 % CI | test-all | porous | smooth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| (a) geometry-only silhouettes | 1790 | 3 | 9.10 ± 1.52 | 7.80 ± 1.63 | [7.13, 12.17] | 8.36 ± 1.63 | 9.71 ± 2.04 | 6.02 ± 0.92 |
| (b) unfiltered diffusion | 1790 | 3 | 5.04 ± 0.19 | 4.26 ± 0.21 | [3.30, 4.81] | 5.27 ± 0.34 | 5.93 ± 0.37 | 4.12 ± 0.32 |
| (b′) unfiltered, size-matched to (c) | 746 | 3 | 5.05 ± 0.26 | 4.34 ± 0.19 | [3.58, 5.10] | 5.47 ± 0.21 | 6.28 ± 0.27 | 4.06 ± 0.14 |
| (c) filtered, τ = 3° | 386 | 1 | 5.01 | 4.01 | [3.22, 4.94] | 5.43 | 6.22 | 4.05 |
| **(c) filtered, τ = 5° (val-selected)** | 746 | 3 | **4.74 ± 0.07** | **3.84 ± 0.23** | [3.26, 4.29] | 5.12 ± 0.64 | 5.81 ± 0.93 | 3.93 ± 0.17 |
| (c) filtered, τ = 8° | 1076 | 1 | 4.89 | 4.13 | [3.45, 4.85] | 5.31 | 6.17 | 3.82 |
| (d) filtered τ = 5° + 500 real | 1246 | 3 | 3.33 ± 0.04 | 2.61 ± 0.08 | [2.14, 3.05] | 3.42 ± 0.09 | 3.79 ± 0.07 | 2.76 ± 0.14 |
| (ref) the same 500 real drops only | 500 | 3 | 3.70 ± 0.13 | 2.84 ± 0.06 | [2.30, 3.42] | 3.70 ± 0.03 | 4.12 ± 0.03 | 2.98 ± 0.05 |
| (ref) all real D0 train | 3474 | 3 | 2.91 ± 0.03 | 2.12 ± 0.08 | [1.60, 2.51] | 3.11 ± 0.12 | 3.64 ± 0.15 | 2.17 ± 0.20 |
| (ref) U-Net mask + geometric fit, no learning (86 % coverage) | – | – | 9.13 | 13.37 | [7.20, 21.53] | 8.22 | 5.76 | 13.15 |
| (ref) predict the train mean | – | – | 33.11 | 31.64 | [26.31, 37.39] | 24.45 | 23.01 | 26.95 |

Ablations (single training seed unless marked):

| ablation | D0 val | D0 test | test-all |
|---|---:|---:|---:|
| filtered τ = 5° from the 8000-render pool, n = 500 / 1000 / 2000 / all 3047 | 5.08 / 4.41 / 4.35 / 4.12 | 4.24 / 3.21 / 3.66 / 3.58 | 5.73 / 4.30 / 4.21 / 4.05 |
| unfiltered, all 7170 training renders of the 8000 | 4.42 | 2.93 | 3.59 |
| geometry-only, 7170 silhouettes | 10.37 | 9.37 | 10.01 |
| ControlNet + UNet LoRA, unfiltered (1790, 3 seeds) | 5.03 ± 0.22 | 3.63 ± 0.27 | 4.59 ± 0.36 |
| ControlNet + UNet LoRA, filtered τ = 5° (711, 3 seeds) | 4.94 ± 0.22 | 4.11 ± 0.14 | 5.15 ± 0.43 |

Paired differences on the same drops (MAE(A) − MAE(B); per-drop error averaged over each set's seeds;
95 % bootstrap CI over sample ids; negative = A better). Full table: `outputs/phase7/comparisons.csv`.

| question | A − B | seeds | D0 val | D0 test | test-all |
|---|---|---:|---:|---:|---:|
| does diffusion beat silhouettes? (same 2000 contours) | `b_unfilt` − `a_geom` | 3/3 | −4.06 [−6.19, −2.14] | −3.54 [−5.34, −1.95] | −3.09 [−4.46, −1.94] |
| does the filter help at equal size? (746 each) | `c_filt_t5` − `b_unfilt_matched` | 3/3 | −0.30 [−0.71, +0.12] | −0.50 [−0.90, −0.10] | −0.35 [−0.72, +0.01] |
| filtered 746 vs all 1790 unfiltered | `c_filt_t5` − `b_unfilt` | 3/3 | −0.30 [−0.80, +0.32] | −0.42 [−0.87, −0.02] | −0.15 [−0.51, +0.20] |
| do renders help 500 real drops? | `d_filt_real500` − `e_real500` | 3/3 | −0.37 [−0.66, −0.07] | −0.23 [−0.52, +0.01] | −0.29 [−0.76, +0.07] |
| synthetic-only gap to all real | `c_filt_t5` − `e_real` | 3/3 | +1.83 [+1.02, +2.73] | +1.73 [+1.27, +2.19] | +2.02 [+1.42, +2.56] |
| UNet LoRA, unfiltered | `bl_unfilt` − `b_unfilt` | 3/3 | −0.02 [−0.39, +0.31] | −0.63 [−1.01, −0.27] | −0.68 [−1.12, −0.17] |
| UNet LoRA, filtered | `bl_filt` − `c_filt_t5` | 3/3 | +0.19 [−0.12, +0.55] | +0.27 [−0.13, +0.66] | +0.03 [−0.45, +0.50] |
| 8000 vs 2000 unfiltered renders | `unfilt_all` − `b_unfilt` | 1/3 | −0.63 [−1.42, +0.03] | −1.33 [−1.89, −0.80] | −1.68 [−2.34, −0.98] |
| 8000 vs 2000 silhouettes | `a_geom_all` − `a_geom` | 1/3 | +1.26 [+0.42, +2.09] | +1.57 [+0.85, +2.36] | +1.64 [+0.76, +2.63] |

![paired differences](../figures/final/final_28_paired_differences.png)

What the numbers say:

1. **Diffusion is what makes the synthetic data useful.** On the same 2000 contours, silhouettes give 7.8° on
   test and renders 4.3° (paired −3.5°, CI [−5.3, −2.0]). The silhouette model learns its own domain almost
   perfectly (synthetic-val MAE 0.35°) and fails on real photos: its error is domain gap, not label noise.
   More silhouettes make it *worse* (+1.6° at 7170), while more renders make the unfiltered model better
   (−1.3° on test, −0.6° on val). Realism agrees: KID on drop crops is 224 × 10⁻³ for silhouettes, 24–28 × 10⁻³
   for every diffusion set, and 2.3 × 10⁻³ for real train vs real val+test.
2. **The renders keep the angle to a few degrees, worst for steep drops.** Self-check on 8000 renders: median
   |Δθ| 2.6–2.9° below 90°, 3.1–3.4° at 90–150°, 5.3° at 160–170° (where renders come out 3.7° flatter than the
   label on average). The ViT is still trained on the analytic label, so at 160–170° image and label disagree by
   about that much; training on the re-measured angle instead is an untested alternative (future work). The
   CLAUDE.md law Δθ ≈ κ·Δb / sin θ holds on the steep side only. On the flat side the
   error is smaller than the law predicts (`figures/final/final_15_selfcheck_error_law.png`,
   `outputs/phase5/selfcheck_cn_8k_by_theta.csv`).
3. **The self-check filter helps only a little.** At equal size, filtered beats unfiltered by 0.50° on test
   (CI [−0.90, −0.10]); on val (−0.30°) and test-all (−0.35°) the CIs touch zero. τ = 5° was best on val among
   3°/5°/8° (4.74 vs 5.01 / 4.89), within about one seed-sd. Filtering has a cost: τ = 5° keeps 8 % of the
   renders at 160–170° but 54–55 % at 30–90° (8000-render pool; 11 % vs 49–54 % in the 2000-render pool that
   (c) is drawn from), so the filtered sets under-represent steep drops. Every model under-predicts steep drops,
   but the filtered set no more than the unfiltered ones: at label θ ≥ 120° (89 test-all contact points) the
   mean signed error is −5.9 ± 2.2° for (c), −7.1 ± 1.1° for (b) and −7.8 ± 1.2° for (b′) (mean ± sd over 3
   seeds; `results/signed_error_by_theta.csv`). The under-representation does not show up as extra steep-drop
   bias here; a θ-balanced filtered set was not tried. At the largest sizes (single seeds), val prefers the
   filtered pool (3047: 4.12° vs 7170 unfiltered: 4.42°) and test prefers the bigger unfiltered pool (3.58° vs
   2.93°). That comparison is not resolved.
4. **Synthetic-only is still 1.7° behind real data.** The val-selected synthetic set is 1.73° worse than
   all-real on test (CI [1.27, 2.19]). The largest synthetic run (7170 unfiltered renders, one seed) reaches
   2.93° on test, about the level of 500 real drops (2.84°). On val it sits well above that (4.42° vs 3.70°), so
   do not over-read it.
5. **A little real data plus renders beats the same real data alone, slightly.** The 746 filtered renders lower
   the error of 500 real drops by 0.37° on val (CI [−0.66, −0.07]) and 0.23° / 0.29° on test / test-all (CIs
   touch zero). All 3474 real drops are still 0.3–0.5° better (val / test / test-all).
6. **The UNet LoRA changes texture, not geometry, and gives no consistent gain.** Same self-check error (3.25°
   vs 3.09°), slightly more realistic crops (KID 23.6 vs 28.5 × 10⁻³). The ViT result is mixed: −0.63° on test
   for the unfiltered set, but no difference on val, the selection set, and none for the filtered set.
   We do not claim a LoRA benefit.
7. **Porous/mortar drops are harder for every model.** Test-all, val-selected synthetic set: 5.81° porous vs
   3.93° smooth; all-real: 3.64° vs 2.17°. The synthetic-to-real gap is larger on porous substrates (2.2° vs
   1.8°). Note that the classical U-Net + fit reference fails mostly on smooth samples (13.2° vs 5.8°).
8. **Every model under-predicts steep drops** (mean signed error on test-all, mean over 3 seeds: −1.5° all-real,
   −1.7° (d), −1.8° 500-real, −3.6° filtered, −4.2° unfiltered, −7.0° silhouettes; at label θ ≥ 120°: −2.4°,
   −3.7°, −3.2°, −5.9°, −7.1°, −15.5°; `results/signed_error_by_theta.csv`; the bias grows above 90°,
   `figures/final/final_21_error_vs_theta.png`, which draws the seed-0 runs). The real-data model shares part of
   it: regression toward the mean, and few steep training drops.
9. **Learning beats the classical pipeline by about 3° (test-all) to 9° (primary test).** The same U-Net masks
   fed to the geometric fit, without learning, give 8.22° on test-all and 13.37° on the 60-drop primary test
   (CI [7.20, 21.53]), scored only on the drops where the fit succeeds (86 % of test-all, 48 of the 60 primary
   drops, 76 % of val). The val-selected synthetic-only ViT gets 5.12° and 3.84° on the same splits (3.1° and
   9.5° better) and always returns an answer. The classical method fails mostly on smooth samples (13.15° vs
   5.76° on porous drops); on porous drops it is about as good as the synthetic-only ViT (5.76° on the 114 it
   covers vs 5.81° on all 127).

Self-check (Phase 5) and realism (Phase 7), from `outputs/phase8/results_tables.md`:

| renders | measurable both sides | median IoU vs analytic mask | median / p90 \|Δθ\| | kept at τ = 3° / 5° / 8° |
|---|---:|---:|---:|---:|
| ControlNet, contours 0–1999 | 1622 / 2000 | 0.920 | 3.09° / 10.14° | 22 % / 42 % / 60 % |
| ControlNet + LoRA, contours 0–1999 | 1647 / 2000 | 0.919 | 3.25° / 10.71° | 20 % / 40 % / 58 % |
| ControlNet, all 8000 contours | 6538 / 8000 | 0.920 | 3.06° / 10.52° | 23 % / 43 % / 60 % |

| image set (n = 796 each, vs real D0 val+test photos) | FID full / crop | KID × 10³ full / crop |
|---|---:|---:|
| real D0 train (reference) | 73.6 / 78.9 | 2.1 / 2.3 |
| geometry-only silhouettes | 281.3 / 284.7 | 226.2 / 223.8 |
| diffusion, unfiltered / filtered τ = 5° | 108.3 / 111.9 · 105.4 / 111.7 | 26.9 / 28.5 · 25.5 / 27.7 |
| diffusion + LoRA, unfiltered / filtered τ = 5° | 108.5 / 108.5 · 106.2 / 108.0 | 27.4 / 23.6 · 26.8 / 23.7 |

More figures: ablations `final_22`, realism vs utility `final_23`, best/worst test overlays `final_24`/`final_25`,
self-check `final_14`–`final_17`, renders `final_09`–`final_11`, compute timeline `final_26`, U-Net box check
`final_29`/`final_30` (post hoc, below), split similarity `final_31`/`final_32` (Limitations).
All numbers come from `outputs/phase7/results_by_trainset.csv`, `results_table.csv`, `comparisons.csv`,
`realism.csv`, `signed_error_by_theta.csv`, `outputs/phase5/selfcheck_*_summary.json` and
`selfcheck_*_by_theta.csv`. `outputs/` is not in the git repository; copies of these tables are in `results/`.

**What this test can and cannot show.** It can show whether a ViT trained with no real angle labels reproduces
the *mask-fit* geometry of held-out real drops: other sample ids of the same rig, interleaved with the training
ids, so not necessarily from other sessions (see the limitations). It cannot show accuracy against an instrument
(goniometer). D0 has none, and the self-check, the real labels and the segmenter share the same annotation style
and fitting code family. A bias common to all of them would be invisible. It is also not an image-only test:
every real crop (train, val and test) is centred and sized on the bounding box of the drop's manual mask, so
the model is told where the drop is and how large it is. A post-hoc check that takes the box from the U-Net
segmenter instead moves every MAE by less than 0.3° (val-selected set: −0.05° on test), see below.

### Robustness: bounding box from the segmenter

Post hoc, test scored a second time; no choice depends on it. Every Phase 6 checkpoint is re-scored unchanged
(no retraining, no reselection) with the crop taken from the U-Net segmenter's box instead of the manual mask's
box (`python -m src.phase7b_unet_bbox`). The U-Net (Phase 5a, hflip TTA) segments the full frame, components
follow the mask-fit rule (> 0.5, ≥ 50 px), and a labelled drop takes the component whose box has IoU ≥ 0.5 with
its manual box. That IoU only attaches the angle label; the crop (centre of the box, side 1.5 × its larger edge,
224²) comes from the predicted box. The U-Net box is found for 285 of 293 val drops (97 %) and all 200 test
drops (median box IoU 0.95). The 8 misses are one val sample whose manual box is offset sideways from the drop
(164_1 … 164_5, IoU 0.46–0.47) and one flat drop the U-Net splits in pieces (432_1, _5, _6);
see `figures/final/final_30_unet_bbox_examples.png`. MAE on the matched drops, manual box → U-Net box
(difference, 95 % bootstrap CI over sample ids; mean over 3 seeds):

| training set | seeds | D0 val, reported (all 293) | D0 val (285 matched) | D0 test (60 of 60) | test-all (200 of 200) |
|---|---:|---:|---:|---:|---:|
| (a) geometry-only | 3 | 9.10 | 9.25 → 9.05 (−0.20 [−0.38, −0.06]) | 7.80 → 7.80 (−0.01 [−0.12, +0.11]) | 8.36 → 8.28 (−0.09 [−0.15, −0.01]) |
| (b) unfiltered diffusion | 3 | 5.04 | 4.98 → 5.00 (+0.02 [−0.12, +0.17]) | 4.26 → 4.24 (−0.03 [−0.16, +0.11]) | 5.27 → 5.29 (+0.02 [−0.05, +0.10]) |
| (c) filtered τ = 5° (val-selected) | 3 | 4.74 | 4.68 → 4.67 (−0.02 [−0.11, +0.07]) | 3.84 → 3.80 (−0.05 [−0.19, +0.09]) | 5.12 → 5.10 (−0.02 [−0.12, +0.08]) |
| (d) filtered + 500 real | 3 | 3.33 | 3.27 → 3.25 (−0.02 [−0.07, +0.04]) | 2.61 → 2.57 (−0.04 [−0.12, +0.03]) | 3.42 → 3.39 (−0.03 [−0.10, +0.03]) |
| (ref) the same 500 real only | 3 | 3.70 | 3.65 → 3.62 (−0.03 [−0.10, +0.02]) | 2.84 → 2.83 (−0.01 [−0.07, +0.05]) | 3.70 → 3.70 (0.00 [−0.05, +0.07]) |
| (ref) all real D0 train | 3 | 2.91 | 2.87 → 2.84 (−0.04 [−0.10, +0.02]) | 2.12 → 2.05 (−0.07 [−0.16, +0.01]) | 3.11 → 3.11 (0.00 [−0.07, +0.07]) |

Every MAE moves by less than 0.3° (largest: −0.20° for geometry-only on val; −0.24° for its worst single seed),
so the bounding-box concern is small: the headline numbers do not depend on taking the box from the manual
mask. The segmenter that finds the box is itself trained on D0 train masks, so the check removes the manual
annotation of the scored image from the crop, not the real data behind the segmenter. All 35 runs:
`results/phase7b_unet_bbox_runs.csv`; per training set: `results/phase7b_unet_bbox.csv`.

![segmenter box vs manual box](../figures/final/final_29_unet_bbox_effect.png)


## What was built (one paragraph per phase)

**Setup (Phase 0).** Two RTX 4090s (24 GB), one conda env (`requirements.txt`), fixed seeds. Every training job
(ControlNet, LoRA, segmenter, ViT) ran on the GPUs; the CPU only does geometry, mask fitting and figures
(`figures/phase0/phase0_environment_card.png`: versions, chosen batch sizes and the measured peak VRAM of every
stage; `figures/final/final_26_compute_timeline.png`: which job ran on which GPU, when).

**Data (Phase 1).** All real data is D0, the user's own 448² side-view photos of sessile drops with manual
silhouette masks (4655 frames, 650 samples, 7309 drops). Splits are by sample id and inherited unchanged from
the user-approved freeze of 2026-10-27: train 526 samples / 3894 frames, val 58 / 424, test 66 / 189 (the test
split holds every sample with a frame in the delivered `test/` folder, including the 125 train-folder frames of
the 11 sample ids that leak across the delivered folders). Real angle labels are fitted from the masks
(`src/measure/mask_fit.py`: sub-pixel contour → baseline → per-side local circle, θ = arccos(b/R)); a drop is
used only if both sides are valid and stable (`label_ok`: 3474 train, 293 val, 200 test drops; the primary test
set is the 60 drops in the 66 delivered test frames). Details: [`data/DATASETS.md`](../data/DATASETS.md).

**Generator (Phase 2).** Stable Diffusion 1.5 + ControlNet initialised from the canny ControlNet, fine-tuned on
3894 D0 train pairs (condition = drop arcs, 1.5 px, ∪ the full-width substrate line, white on black, 512²) with
one fixed prompt, "photo of a water droplet on a surface, side view" (3000 steps, batch 8, lr 1e-5, 23 min on one
RTX 4090). Held-out renders every 500 steps (`figures/phase2/`). A UNet LoRA (rank 16, 1500 steps) on top of the
frozen ControlNet is trained for the with/without-LoRA ablation.

**Analytic contours (Phase 3).** 8000 contours, θ_L ~ U[10°, 170°]; 40 % symmetric secant circles
(cos θ = b/R), 60 % asymmetric two-arc drops (θ_R = θ_L + U[−30°, 30°], one circle per side, shared apex
with a horizontal tangent, H = w / (cot(θ_L/2) + cot(θ_R/2))). Size, position, substrate height and tilt are
sampled to match D0 train. The condition maps are drawn by the *same function* as the real training pairs.

**Renders (Phase 4).** UniPC, 25 steps, guidance 5.0, conditioning scale 1.0, the training caption as the
prompt plus one fixed negative prompt ("multiple droplets, extra droplets, cartoon, …"), seed = f(contour id):
contours c000000–c001999 with the ControlNet (`cn`) and with ControlNet + LoRA (`cn_lora`); all 8000 with `cn`
for the size ablation.

**Self-check (Phase 5).** A U-Net segmenter trained on D0 train masks only (val IoU 0.936) segments each render;
the component overlapping the analytic mask is re-measured with a side-circle fit against the *known* analytic
substrate line (θ̂ = arccos(b/R) where each side's circle meets the line). Keep the image if both sides are
measurable and max(|Δθ_L|, |Δθ_R|) ≤ τ, τ ∈ {3°, 5°, 8°}. (The Phase-1 label rule, which re-fits the baseline,
was measured on D0 val to be far too noisy on segmenter masks — p90 69° vs 6° — see `figures/phase5/phase5_instrument_noise.png`.)
Three training sets come out of it: geometry-only (the Phase-3 shapes as flat silhouette renders, no diffusion),
unfiltered diffusion, filtered diffusion.

**ViT (Phase 6).** DINOv2-S/14 with registers, input = square crop centred on the drop (side 1.5 × bbox, 224²),
[CLS ‖ mean patch] → LayerNorm → MLP → sigmoid → (θ_L, θ_R)/180°, smooth-L1 loss. Identical settings for every
training set: 2000 steps, batch 64, AdamW (backbone 2e-5, head 5e-4), cosine schedule, colour/blur/noise
jitter, scale/shift jitter, horizontal flip **with θ_L ↔ θ_R swapped**, no rotation. The checkpoint is picked on
real D0 val; test-time augmentation = mean of the crop and its mirror.

**Evaluation (Phase 7).** D0 val selects the threshold τ and the checkpoint; D0 test is reported once.
MAE of θ_L, θ_R and their mean; 95 % CIs by bootstrap over sample ids (frames of one drop are not independent);
error vs θ; porous (concrete/mortar) vs smooth test samples; FID/KID (Inception-v3) of each image set against
real D0 val+test, full frame and drop crops. References: real-data-only ViT, predicting the train mean, and the
classical pipeline "U-Net mask + geometric fit" with no learning.

## Honest limitations (read before quoting a number)

- **The real labels are not ground truth.** D0 has no goniometer readings. Every real angle is fitted from a
  manual silhouette mask, so the test measures agreement with *mask-fit* angles. A bias shared by the annotators'
  masks and the fitter (contact-point placement, gravity flattening, refraction at the contact line) cannot be
  seen. The self-check uses the same fitting code family (side-circle variant, known baseline) and a segmenter
  trained on the same annotation style → filter and test labels are not independent (CLAUDE.md §2 circularity).
  What the test *can* show: whether a model trained without real angle labels reproduces the mask-fit geometry
  of held-out real drops. What it *cannot* show: absolute accuracy against an instrument.
- **Small test set.** The primary test set is 60 drops from 57 samples (the delivered `test/` frames); 95 % CIs
  (bootstrap over samples) are about ±0.5–1°, so differences below ~1° between training sets are not
  resolved by the test set; the val set (293 drops / 48 samples) is not much larger. Training-seed spread
  (3 seeds) is reported for the main comparison and the LoRA ablation; the τ = 3°/8° runs and the size
  ablation are single-seed, and the seed-to-seed spread of the synthetic-only runs (up to ~1.5° for
  geometry-only) is as large as some of the differences between training sets.
- **The test split is interleaved with train, not session-independent.** Splits are by sample id, and
  `session_id` equals `sample_id` in `data/splits/*.csv`, so it carries no grouping information. Test ids are
  every tenth sample (65 of the 66 test ids are 1, 11, 21, …, 641; the other is 48), so train and test are
  interleaved, and 120 of the 189 test frames come from the n-series (ids 521–650, L/R crops of wider frames,
  mostly concrete/mortar). We could not verify that neighbouring ids come from different sessions. If they were
  photographed in the same session or on the same substrate or setup, train and test share setups and the test
  is easier than a session-independent split would be. A split-similarity check (Phase 1c: pretrained
  DINOv2-S CLS of the full frame 3 of every sample, the slot of the delivered test frames;
  `results/phase1c_split_similarity.csv`, `figures/final/final_31_split_nn_distance.png`) finds test samples
  no closer to their nearest train sample than val samples (median cosine distance 0.162 vs 0.164, difference
  −0.002, 95 % CI [−0.043, +0.024]), so there is no evidence that test is easier than val through extra
  leakage. But neighbouring ids do look alike: for 85 % of test samples (81 % of val) the nearest train sample
  is within 10 ids, against 3 % expected by chance, and such pairs show the same substrate and often the same
  backdrop (`figures/final/final_32_split_nn_examples.png`). Val and test are interleaved with train in the
  same way, so both probably overstate accuracy on a new session or setup. Sessions themselves are unrecorded;
  we do not claim independence.
- **Only drops with a reliable label are scored** (`label_ok`: both sides valid and stable). Drops touching the
  image border, very small arcs and unstable fits are excluded from val and test, which removes some of the
  hardest cases.
- **The ViT is given the drop's bounding box from the manual mask.** `real_table()` in `src/phase6_vit.py`
  builds every real crop (train, val and test) from `bbox_x0 … bbox_y1` of the hand-drawn mask: centre of the
  box, side 1.5 × its larger edge, resized to 224². The model is therefore not image-only: it is told where the
  drop is and how large it is, and a deployed estimator would need a detector for that step. The post-hoc
  check with the box from the U-Net segmenter (Phase 7b, above) moves every MAE by less than 0.3°, so the
  numbers do not hinge on the manual box; that segmenter is itself trained on D0 train masks.
- **"Porous" is a hand tag.** The porous/smooth split of the test samples was tagged by eye from one frame per
  sample (14 of 66 tags marked uncertain); porous scenes also occur in D0 train, so the generator has seen
  porous *substrates*, just never these drops.
- **The generator is in-domain.** It is fine-tuned on D0 train photos of the same rig and backdrops as the test
  drops. The result says nothing about transfer to other cameras, shadowgraph lighting or other liquids.
- **The filter has a ~2° noise floor and a bias.** Δθ includes the segmenter's own error (median 1.6° on real
  val), so τ = 3° also rejects good renders; rejection is strongly θ-dependent (τ = 5° keeps 11 % at 160–170°
  vs 54 % at 60–90° in the 2000-render pool, 8 % vs 54 % in the 8000-render pool), so the filtered sets are no
  longer uniform in θ and under-represent steep drops.
- **Generator failure modes** that survive into the unfiltered set: flat drops (θ ≲ 25°) rendered as dark
  lenses or merged with the substrate edge; extra drops in 21 % of renders (1657 of 8000; outside the ViT crop in
  most cases); bent substrates near 170°.
- **The curvature error law** Δθ ≈ κ_c·Δb / sin θ is only partly supported: the error rises at high θ as
  predicted, but at low θ it is smaller than the law predicts (implied Δb falls from ≈ 4.5 px to 1.5 px
  across θ).
- **Leakage handling.** 11 sample ids leak across the delivered folders; all their frames are in the test split
  (none trained on), but the primary test set (delivered frames) and the 125 reassigned frames show the same
  physical drops under other backdrops.
- **Test-set touch.** The Phase 7 code was smoke-tested once on the real-data reference model before the final
  runs (WORKLOG 13:05); no choice was made on test numbers. τ*, all checkpoints and the "val-selected"
  synthetic set were chosen on val. The FID/KID reference set is the real val+test *photos* (no labels, no
  model choice depends on it). The box check (Phase 7b, added after an outside review) scores the test split a
  second time, post hoc; no choice depends on it.
- **The primary test split is easier than val.** Every learned model's test MAE is 0.5–1.5° below its val MAE
  (e.g. all-real 2.12° vs 2.91°); test-all (200 drops) is closer to val. Compare training sets within a column, not across.
- **Single-seed ablations can disagree between val and test** (largest filtered vs unfiltered pool: val prefers
  the filtered one by 0.3°, test the unfiltered one by 0.65°). Only differences that hold on val *and* test,
  with a CI that excludes zero, are stated as findings above.

## Reproduce

Environment (Linux, 2 × 24 GB GPUs used; one works with the shards run one after the other):

```bash
conda create -n cs441final python=3.11 && conda activate cs441final
pip install -r requirements.txt            # torch 2.11 (cu128), diffusers 0.40, transformers 5.17, peft 0.22, …
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1  # the user-site packages on the original machine shadow conda
```

Weights used (from the Hugging Face cache, no other downloads): `runwayml/stable-diffusion-v1-5`,
`lllyasviel/control_v11p_sd15_canny`, `facebook/dinov2-with-registers-small`; Inception-v3 for FID/KID via
`torch-fidelity`. The data must be at `dataset/{train,test}/{images,masks}/`.

Everything, in order, with the exact commands that produced the results: [`run_all.sh`](../run_all.sh)
(the original run interleaved the jobs over the two GPUs, ≈ 2.3 h of wall-clock compute, see
`final_26_compute_timeline.png`; the script runs the ViT jobs one after another, ≈ 3.5–4 h). Single stages:

```bash
python -m src.phase0_env                    # environment card + per-stage VRAM budget
python -m src.phase1_splits                 # frozen splits + SHA256SUMS
python -m src.phase1_audit                  # mask-fit labels, audit figures, DATASETS.md numbers
python -m src.phase2_controlnet pairs       # (condition, photo) pairs from D0 train/val
python -m src.phase2_controlnet train       # ControlNet fine-tune (cuda:0)
python -m src.phase2_lora                   # UNet LoRA for the ablation
python -m src.phase3_contours               # 8000 analytic contours + conditions + silhouettes
python -m src.phase5_segmenter --stage all  # U-Net segmenter = the self-check's eye
python -m src.phase4_render --variant cn --start 0 --stop 2000 --shard 0 --nshards 1 --device cuda:0
python -m src.phase5_selfcheck --variant cn --limit 2000
python -m src.phase6_vit --name c_filt_t5 --train set:filtered_cn_t5
python -m src.phase7_eval                   # all runs in outputs/phase6/, FID/KID, figures
python -m src.phase7_eval --theta-table     # error by label θ from the saved test predictions (no model run)
python -m src.phase7b_unet_bbox             # review check, post hoc: crops from the U-Net box (test re-scored)
python -m src.phase1c_split_similarity      # review check: nearest-train distance of val / test samples
python -m src.phase8_report                 # figures/final/ + outputs/phase8/results_tables.md
python -m pytest -q                         # unit tests (closed-form θ, θ = 10°/90°/170°, flip swap, self-check, …)
```

## Repository

```
CLAUDE.md            project brief (source of the math and the rules)      WORKLOG.md   append-only log of every stage
configs/*.yaml       one config per phase                                   run_all.sh   full reproduction
src/phaseN_*.py      one entry point per phase (python -m src.phaseN_...)   tests/       pytest suite
src/{geometry,measure,render,train,diffusion,viz,...}  library code (every module starts with an ASCII sketch)
data/splits, data/labels, data/DATASETS.md      frozen splits, mask-fit labels, dataset card
figures/phaseN/      debug figures of every stage   figures/final/   the figures used here
results/             copies of the small result tables from outputs/phase1c, 5, 7, 7b, 8 (CSV, JSON, Markdown)
outputs/             checkpoints, renders, sets, predictions, tables (git-ignored; ≈ 38 GB, 27 GB of it ControlNet checkpoints)
dataset/             the real images and masks (git-ignored; not in the repository)
```
