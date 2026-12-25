# Full results

Tables, ablations, robustness checks and limitations for the [main README](../README.md).

Contents: [Setup](#setup) · [Main comparison](#main-comparison) · [Ablations](#ablations) ·
[Paired comparisons](#paired-comparisons) · [Self-check and realism](#self-check-and-realism) ·
[Discussion](#discussion) · [Robustness](#robustness-bounding-box-from-the-segmenter) · [Limitations](#limitations) ·
[Reproduce](#reproduce)

## Setup

```
real photos + masks ──► fine-tune SD 1.5 + ControlNet on (contour map → photo) ──┐
                                                                                 ├─► render ─► self-check ─► ViT ─► real test
analytic contours with exact θ_L, θ_R ──► the same contour-map format ───────────┘
```

**Data.** All real data (D0) are our own 448 × 448 side-view photos of sessile drops with hand-drawn silhouette masks:
4,655 frames of 650 samples, 7,309 drops. Splits are by sample id: 526 training samples (3,894 frames), 58 validation
samples (424 frames) and 66 test samples (189 frames). Eleven sample ids have frames in both original folders. All their
frames are in the test split. Real angles are fitted from the masks: sub-pixel contour, baseline, a local circle on each
side, θ = arccos(b/R). A drop is used only if both sides give a stable fit, which leaves 3,474 training, 293 validation
and 200 test drops. The primary test set is the 60 drops in the original `test/` folder. The
[data card](../data/DATASETS.md) has the details.

**Generator.** Stable Diffusion 1.5 with a ControlNet initialised from the canny ControlNet, fine-tuned on 3,894 pairs at
512 × 512. The condition is the drop arcs (1.5 px) and the substrate line, white on black. Training uses one fixed prompt,
"photo of a water droplet on a surface, side view", 3,000 steps, batch size 8 and learning rate 1e-5 (23 minutes on one
RTX 4090). A UNet LoRA (rank 16, 1,500 steps) on the frozen ControlNet is trained for the ablation.

**Analytic contours.** 8,000 contours with θ_L uniform in [10°, 170°]. 40% are symmetric secant circles. 60% are
asymmetric, with θ_R = θ_L + U[−30°, 30°], one circle per side, a shared apex with a horizontal tangent, and height
H = w / (cot(θ_L/2) + cot(θ_R/2)). Size, position, substrate height and tilt are sampled to match the training photos.
The function that draws the real training conditions also draws these.

**Renders.** UniPC, 25 steps, guidance 5.0, conditioning scale 1.0, the training prompt, a fixed negative prompt, and one
seed per contour. Contours 0 to 1999 are rendered with and without the LoRA. All 8,000 are rendered without it.

**Self-check.** A U-Net trained on the training masks (validation IoU 0.936) segments each render. A circle is fitted to
each side with the substrate line given, and θ is read where the circle meets the line. A render is kept if both sides can
be measured and max(|Δθ_L|, |Δθ_R|) ≤ τ, for τ = 3°, 5° or 8°. The rule used for the real labels, which also fits the
baseline, is too noisy on segmenter masks (90th percentile 69° against 6° on validation photos).

**Regressor.** DINOv2-S/14 with registers. The input is a square crop around the drop (1.5 × the longer side of its box,
resized to 224 × 224), and the class token and mean patch token go through an MLP to (θ_L, θ_R)/180°. Every training set
uses the same settings: 2,000 steps, batch size 64, AdamW (backbone 2e-5, head 5e-4), cosine schedule, smooth-L1 loss,
colour, blur, noise, scale and shift augmentation, and horizontal flips that swap θ_L and θ_R. The checkpoint is chosen on
real validation drops. Predictions are averaged over the crop and its mirror image.

**Evaluation.** Validation selects τ and the checkpoints. The test set was scored once for the main results and once more
for the bounding-box check. Confidence intervals are bootstrapped over sample ids, because frames of one drop are not
independent. FID and KID use Inception-v3 features against the real validation and test photos.

![Pipeline](../figures/final/final_01_pipeline.png)

## Main comparison

MAE of θ_L and θ_R in degrees, mean ± standard deviation over training seeds. "Test" is the 60 primary drops and "test-all"
is all 200 test drops, of which 127 are on porous or mortar surfaces and 73 on smooth ones. The confidence interval is for
the seed-0 run.

| training set | n train | seeds | validation | test | 95% CI | test-all | porous | smooth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| (a) silhouettes | 1790 | 3 | 9.10 ± 1.52 | 7.80 ± 1.63 | [7.13, 12.17] | 8.36 ± 1.63 | 9.71 ± 2.04 | 6.02 ± 0.92 |
| (b) unfiltered diffusion | 1790 | 3 | 5.04 ± 0.19 | 4.26 ± 0.21 | [3.30, 4.81] | 5.27 ± 0.34 | 5.93 ± 0.37 | 4.12 ± 0.32 |
| (b′) unfiltered, size-matched to (c) | 746 | 3 | 5.05 ± 0.26 | 4.34 ± 0.19 | [3.58, 5.10] | 5.47 ± 0.21 | 6.28 ± 0.27 | 4.06 ± 0.14 |
| (c) filtered, τ = 3° | 386 | 1 | 5.01 | 4.01 | [3.22, 4.94] | 5.43 | 6.22 | 4.05 |
| **(c) filtered, τ = 5° (selected)** | 746 | 3 | **4.74 ± 0.07** | **3.84 ± 0.23** | [3.26, 4.29] | 5.12 ± 0.64 | 5.81 ± 0.93 | 3.93 ± 0.17 |
| (c) filtered, τ = 8° | 1076 | 1 | 4.89 | 4.13 | [3.45, 4.85] | 5.31 | 6.17 | 3.82 |
| (d) filtered τ = 5° + 500 real | 1246 | 3 | 3.33 ± 0.04 | 2.61 ± 0.08 | [2.14, 3.05] | 3.42 ± 0.09 | 3.79 ± 0.07 | 2.76 ± 0.14 |
| the same 500 real drops only | 500 | 3 | 3.70 ± 0.13 | 2.84 ± 0.06 | [2.30, 3.42] | 3.70 ± 0.03 | 4.12 ± 0.03 | 2.98 ± 0.05 |
| all real drops | 3474 | 3 | 2.91 ± 0.03 | 2.12 ± 0.08 | [1.60, 2.51] | 3.11 ± 0.12 | 3.64 ± 0.15 | 2.17 ± 0.20 |
| U-Net mask + geometric fit, no learning (86% coverage) | n/a | n/a | 9.13 | 13.37 | [7.20, 21.53] | 8.22 | 5.76 | 13.15 |
| predict the train mean | n/a | n/a | 33.11 | 31.64 | [26.31, 37.39] | 24.45 | 23.01 | 26.95 |

![MAE by training set](../figures/final/final_20_mae_by_trainset.png)

## Ablations

One training seed unless the table says otherwise.

| ablation | validation | test | test-all |
|---|---:|---:|---:|
| filtered τ = 5° from the 8000-render pool, n = 500 / 1000 / 2000 / all 3047 | 5.08 / 4.41 / 4.35 / 4.12 | 4.24 / 3.21 / 3.66 / 3.58 | 5.73 / 4.30 / 4.21 / 4.05 |
| unfiltered, all 7170 training renders of the 8000 | 4.42 | 2.93 | 3.59 |
| 7170 silhouettes | 10.37 | 9.37 | 10.01 |
| ControlNet + UNet LoRA, unfiltered (1790, 3 seeds) | 5.03 ± 0.22 | 3.63 ± 0.27 | 4.59 ± 0.36 |
| ControlNet + UNet LoRA, filtered τ = 5° (711, 3 seeds) | 4.94 ± 0.22 | 4.11 ± 0.14 | 5.15 ± 0.43 |

![Ablations](../figures/final/final_22_ablations.png)

## Paired comparisons

MAE(A) − MAE(B) on the same drops, with the error of each drop averaged over seeds and a 95% bootstrap interval over
sample ids. Negative values mean A is better. The complete table is `results/comparisons.csv`.

| comparison (A vs B) | A − B | seeds | validation | test | test-all |
|---|---|---:|---:|---:|---:|
| renders vs silhouettes (same 2,000 contours) | `b_unfilt` − `a_geom` | 3/3 | −4.06 [−6.19, −2.14] | −3.54 [−5.34, −1.95] | −3.09 [−4.46, −1.94] |
| filtered vs unfiltered at equal size (746 each) | `c_filt_t5` − `b_unfilt_matched` | 3/3 | −0.30 [−0.71, +0.12] | −0.50 [−0.90, −0.10] | −0.35 [−0.72, +0.01] |
| filtered 746 vs all 1790 unfiltered | `c_filt_t5` − `b_unfilt` | 3/3 | −0.30 [−0.80, +0.32] | −0.42 [−0.87, −0.02] | −0.15 [−0.51, +0.20] |
| 500 real drops with vs without filtered renders | `d_filt_real500` − `e_real500` | 3/3 | −0.37 [−0.66, −0.07] | −0.23 [−0.52, +0.01] | −0.29 [−0.76, +0.07] |
| filtered renders vs all real drops | `c_filt_t5` − `e_real` | 3/3 | +1.83 [+1.02, +2.73] | +1.73 [+1.27, +2.19] | +2.02 [+1.42, +2.56] |
| UNet LoRA, unfiltered | `bl_unfilt` − `b_unfilt` | 3/3 | −0.02 [−0.39, +0.31] | −0.63 [−1.01, −0.27] | −0.68 [−1.12, −0.17] |
| UNet LoRA, filtered | `bl_filt` − `c_filt_t5` | 3/3 | +0.19 [−0.12, +0.55] | +0.27 [−0.13, +0.66] | +0.03 [−0.45, +0.50] |
| 8000 vs 2000 unfiltered renders | `unfilt_all` − `b_unfilt` | 1/3 | −0.63 [−1.42, +0.03] | −1.33 [−1.89, −0.80] | −1.68 [−2.34, −0.98] |
| 8000 vs 2000 silhouettes | `a_geom_all` − `a_geom` | 1/3 | +1.26 [+0.42, +2.09] | +1.57 [+0.85, +2.36] | +1.64 [+0.76, +2.63] |

![Paired differences](../figures/final/final_27_paired_differences.png)

## Self-check and realism

| renders | measurable both sides | median IoU vs analytic mask | median / p90 \|Δθ\| | kept at τ = 3° / 5° / 8° |
|---|---:|---:|---:|---:|
| ControlNet, contours 0–1999 | 1622 / 2000 | 0.920 | 3.09° / 10.14° | 22% / 42% / 60% |
| ControlNet + LoRA, contours 0–1999 | 1647 / 2000 | 0.919 | 3.25° / 10.71° | 20% / 40% / 58% |
| ControlNet, all 8000 contours | 6538 / 8000 | 0.920 | 3.06° / 10.52° | 23% / 43% / 60% |

The fitting code alone contributes a median error of 0.03°, and the segmenter about 1.6° on real validation photos.

| image set (n = 796 each, vs real validation and test photos) | FID full / crop | KID × 10³ full / crop |
|---|---:|---:|
| real training photos (reference) | 73.6 / 78.9 | 2.1 / 2.3 |
| silhouettes | 281.3 / 284.7 | 226.2 / 223.8 |
| diffusion, unfiltered / filtered τ = 5° | 108.3 / 111.9 · 105.4 / 111.7 | 26.9 / 28.5 · 25.5 / 27.7 |
| diffusion + LoRA, unfiltered / filtered τ = 5° | 108.5 / 108.5 · 106.2 / 108.0 | 27.4 / 23.6 · 26.8 / 23.7 |

| Figure | Shows |
|---|---|
| [final_14](../figures/final/final_14_selfcheck_dtheta_hist.png), [final_15](../figures/final/final_15_selfcheck_error_law.png), [final_16](../figures/final/final_16_selfcheck_best_worst.png), [final_17](../figures/final/final_17_selfcheck_acceptance.png) | Self-check: error histogram, error against angle, best and worst renders, share kept |
| [final_09](../figures/final/final_09_renders_cn.png), [final_10](../figures/final/final_10_renders_zoom_cn.png), [final_11](../figures/final/final_11_renders_cn_lora.png) | Renders, close-ups, renders with the LoRA |
| [final_23](../figures/final/final_23_realism.png) | Realism against accuracy |
| [final_24](../figures/final/final_24_test_overlays_best.png), [final_25](../figures/final/final_25_test_overlays_worst.png) | Best and worst test predictions |
| [final_26](../figures/final/final_26_environment_card.png) | Hardware and software |

## Discussion

1. **Renders against silhouettes.** On the same 2,000 contours, silhouettes give a test error of 7.8° and renders 4.3°.
   The silhouette model fits its own domain almost perfectly (0.35° on held-out silhouettes), so its error on photos is a
   domain gap. More silhouettes make it worse (+1.6° at 7,170), while more renders make the unfiltered model better
   (−1.3° on test, −0.6° on validation). KID on drop crops agrees: 224 × 10⁻³ for silhouettes, 24 to 28 × 10⁻³ for the
   diffusion sets, and 2.3 × 10⁻³ between real training photos and real validation and test photos.
2. **How well the angle survives.** Over 8,000 renders the median |Δθ| is 2.6° to 2.9° below 90°, 3.1° to 3.4° between 90°
   and 150°, and 5.3° between 160° and 170°, where renders come out 3.7° flatter than the label on average. The regressor
   is trained on the analytic label, so image and label disagree by about that much for steep drops. Training on the
   measured angle was not tried. The expected error law, Δθ ≈ κ·Δb / sin θ, holds only for steep drops. For flat drops the
   error is smaller than the law predicts ([final_15](../figures/final/final_15_selfcheck_error_law.png)).
3. **The filter.** At equal size, filtered renders beat unfiltered ones by 0.50° on test (CI [−0.90, −0.10]). On validation
   (−0.30°) and test-all (−0.35°) the intervals include zero. τ = 5° was best on validation (4.74° against 5.01° for 3° and
   4.89° for 8°), but the margin is about the size of the spread between seeds. The filter keeps 8% of renders
   between 160° and 170° but 54% to 55% between 30° and 90°, so filtered sets have few steep drops. This does not show up as
   extra bias: for labels of 120° or more (89 contact points) the mean signed error is −5.9 ± 2.2° for (c), −7.1 ± 1.1° for
   (b) and −7.8 ± 1.2° for (b′). At the largest sizes, with one seed each, validation prefers the filtered pool (4.12°
   against 4.42°) and test prefers the larger unfiltered pool (2.93° against 3.58°), so that comparison is not resolved.
4. **Gap to real data.** The synthetic set selected on validation is 1.73° worse than all real drops on test (CI [1.27,
   2.19]). The largest synthetic run (7,170 unfiltered renders, one seed) reaches 2.93° on test, close to 500 real drops
   (2.84°), but its validation error is higher (4.42° against 3.70°).
5. **Adding renders to real data.** The 746 filtered renders lower the error of 500 real drops by 0.37° on validation (CI
   [−0.66, −0.07]) and by 0.23° on test and 0.29° on test-all, where the intervals include zero. All 3,474 real drops are
   still 0.3° to 0.5° better.
6. **LoRA.** The self-check error is about the same (3.25° against 3.09°) and the crops are slightly more realistic (KID
   23.6 against 28.5 × 10⁻³). The regressor improves by 0.63° on test for the unfiltered set, but not on validation and not
   for the filtered set.
7. **Porous surfaces.** Every learned model is worse on porous and mortar surfaces: 5.81° against 3.93° for the selected
   synthetic set and 3.64° against 2.17° for all real drops.
8. **Steep drops.** Every model underestimates steep angles. For labels of 120° or more the mean signed error is −2.4° for
   all real drops, −3.7° for (d), −3.2° for 500 real drops, −5.9° for filtered renders, −7.1° for unfiltered renders and
   −15.5° for silhouettes ([final_21](../figures/final/final_21_error_vs_theta.png), `results/signed_error_by_theta.csv`).
9. **Regressor against the direct fit.** The U-Net masks with a circle fit and no regressor give 8.22° on test-all and
   13.37° on the primary test set, counting only the drops where the fit succeeds (86% of test-all, 48 of the 60 primary
   drops). The selected synthetic regressor gives 5.12° and 3.84° and always returns an answer. The direct fit fails mostly
   on smooth surfaces (13.15°). On porous ones it is about as good as the regressor (5.76° on the 114 drops it covers
   against 5.81° on all 127).

## Robustness: bounding box from the segmenter

The regressor's crop is centred on the bounding box of the manual mask. To see how much this helps, every checkpoint was
scored again with the box taken from the U-Net segmenter (`python -m src.bbox_check`). Nothing was retrained or reselected.
A labelled drop takes the segmented component whose box overlaps its manual box with IoU ≥ 0.5. This finds 285 of 293
validation drops and all 200 test drops (median IoU 0.95). The eight misses are five frames of sample 164, whose manual box
is shifted sideways from the drop, and three frames of one flat drop (sample 432) that the U-Net splits
([final_29](../figures/final/final_29_unet_bbox_examples.png)).

MAE on the matched drops, manual box → segmenter box, with the difference and its 95% interval:

| training set | seeds | validation, reported (all 293) | validation (285 matched) | test (60 of 60) | test-all (200 of 200) |
|---|---:|---:|---:|---:|---:|
| (a) silhouettes | 3 | 9.10 | 9.25 → 9.05 (−0.20 [−0.38, −0.06]) | 7.80 → 7.80 (−0.01 [−0.12, +0.11]) | 8.36 → 8.28 (−0.09 [−0.15, −0.01]) |
| (b) unfiltered diffusion | 3 | 5.04 | 4.98 → 5.00 (+0.02 [−0.12, +0.17]) | 4.26 → 4.24 (−0.03 [−0.16, +0.11]) | 5.27 → 5.29 (+0.02 [−0.05, +0.10]) |
| (c) filtered τ = 5° (selected) | 3 | 4.74 | 4.68 → 4.67 (−0.02 [−0.11, +0.07]) | 3.84 → 3.80 (−0.05 [−0.19, +0.09]) | 5.12 → 5.10 (−0.02 [−0.12, +0.08]) |
| (d) filtered + 500 real | 3 | 3.33 | 3.27 → 3.25 (−0.02 [−0.07, +0.04]) | 2.61 → 2.57 (−0.04 [−0.12, +0.03]) | 3.42 → 3.39 (−0.03 [−0.10, +0.03]) |
| the same 500 real only | 3 | 3.70 | 3.65 → 3.62 (−0.03 [−0.10, +0.02]) | 2.84 → 2.83 (−0.01 [−0.07, +0.05]) | 3.70 → 3.70 (0.00 [−0.05, +0.07]) |
| all real drops | 3 | 2.91 | 2.87 → 2.84 (−0.04 [−0.10, +0.02]) | 2.12 → 2.05 (−0.07 [−0.16, +0.01]) | 3.11 → 3.11 (0.00 [−0.07, +0.07]) |

The largest change is 0.20° (silhouettes, validation), or 0.24° for a single seed. The segmenter is itself trained on
training masks, so this check removes the manual annotation of the scored image, not the real data behind the segmenter.
Tables: `results/bbox_check.csv` and `results/bbox_check_runs.csv`.

![Segmenter box against manual box](../figures/final/final_28_unet_bbox_effect.png)

## Limitations

- **Labels are fitted.** There are no goniometer readings. The test shows how well a model reproduces mask-fitted angles.
  It cannot show absolute accuracy or a bias shared by the masks and the fit, such as contact-point placement or flattening
  by gravity. The self-check uses the same family of fits and a segmenter trained on the same kind of masks, so the filter
  and the test labels are not independent.
- **Real data is still used.** The ControlNet is fine-tuned on 3,894 real photos, the segmenter is trained on real masks,
  the contour sampler matches the size and position of real drops, and τ and the checkpoints are chosen on real validation
  labels. Several synthetic-only runs are best at an early evaluation: 5 of 26 at step 250 and 7 more at step 500.
- **The test set is small.** The 95% intervals are about ±0.5° to ±1°, so differences below about 1° between training sets
  are not resolved. The single-seed ablations carry extra uncertainty: the seed-to-seed spread of the synthetic-only runs
  is up to 1.5°.
- **The split is interleaved.** 65 of the 66 test ids are 1, 11, 21, …, 641, so training ids lie between them, and 120 of
  the 189 test frames come from ids 521 to 650. Shooting sessions were not recorded. In a pretrained DINOv2 embedding, test
  samples are no closer to their nearest training sample than validation samples are (median cosine distance 0.162 against
  0.164, difference −0.002, 95% CI [−0.043, +0.024]; [final_30](../figures/final/final_30_split_nn_distance.png)). For 85% of
  test samples the nearest training sample is within 10 ids, against 3% by chance, and such pairs often share the substrate
  and backdrop ([final_31](../figures/final/final_31_split_nn_examples.png)). Accuracy on a new session is probably lower.
- **Only reliable labels are scored.** Drops cut by the image border, very small arcs and unstable fits are excluded, which
  removes some of the hardest cases.
- **The crop needs a box.** The regressor is told where the drop is and how large it is, so a deployed version would need a
  detector. The check above shows that a segmenter box works about as well.
- **Porous or smooth is a visual tag.** It was assigned from one frame per sample, and 14 of the 66 tags are marked
  uncertain. Porous surfaces also occur in the training photos.
- **One rig.** The generator is fine-tuned on photos from the same rig as the test drops. Transfer to other cameras,
  shadowgraph lighting or other liquids is untested.
- **The filter is noisy.** Δθ includes the segmenter's own error (median 1.6° on real validation photos), so τ = 3° also
  rejects good renders.
- **Generator failures.** Flat drops (θ below about 25°) can render as dark lenses or merge with the substrate edge, 21% of
  renders contain an extra drop, usually outside the crop, and the substrate can bend near 170°.
- **The primary test set is easier than validation.** Every learned model has a 0.5° to 1.5° lower error on test than on
  validation. Compare training sets within a column, not across columns.
- **Test set use.** The evaluation code was tried once on the real-data reference model before the final runs. No choice was
  based on test numbers.

## Reproduce

```bash
conda create -n cs441final python=3.11 && conda activate cs441final
pip install -r requirements.txt
export PYTHONNOUSERSITE=1
```

The data goes in `dataset/{train,test}/{images,masks}/`. Weights come from the Hugging Face Hub:
`runwayml/stable-diffusion-v1-5`, `lllyasviel/control_v11p_sd15_canny` and `facebook/dinov2-with-registers-small`.
[`run_all.sh`](../run_all.sh) runs every stage with the settings used for these results. The original run used two RTX 4090s
for about 2.3 hours. Single stages:

```bash
python -m src.make_splits                       # frozen splits and checksums
python -m src.label_real_drops                  # angle labels from the masks, data figures
python -m src.train_controlnet pairs            # (contour map, photo) pairs
python -m src.train_controlnet train            # ControlNet fine-tuning
python -m src.train_lora                        # UNet LoRA for the ablation
python -m src.make_contours                     # 8,000 analytic contours, conditions and silhouettes
python -m src.train_segmenter --stage all       # U-Net used by the self-check
python -m src.render_drops --variant cn --start 0 --stop 2000 --shard 0 --nshards 1 --device cuda:0
python -m src.self_check --variant cn --limit 2000
python -m src.train_regressor --name c_filt_t5 --train set:filtered_cn_t5
python -m src.evaluate                          # all runs, FID/KID, figures
python -m src.evaluate --theta-table            # signed error by angle, from saved predictions
python -m src.bbox_check                        # crops from the segmenter box
python -m src.split_similarity                  # distance from test and validation samples to training samples
python -m src.environment_card                  # hardware, software and GPU memory per stage
python -m src.make_report                       # figures/final/ and the result tables
python -m pytest -q
```

Large outputs (checkpoints, renders, predictions; about 38 GB) are written to `outputs/`, which is not in the repository.
Copies of the result tables are in `results/`.
