<h1 align="center">Can Diffusion Preserve Geometry?<br>Synthetic Droplets with Analytic Contact Angles<br>for Training a Real-World Angle Estimator</h1>

<p align="center">
<b>Y. Achyuth Kumar Reddy</b><br>
Department of Civil and Environmental Engineering, University of Illinois Urbana-Champaign<br>
CS 441 Applied Machine Learning, Final Project, Fall 2026
</p>

<p align="center">
<a href="https://youtu.be/f65_niIbdOM"><img src="https://img.shields.io/badge/Video-YouTube-red" alt="Video"></a>
<a href="docs/FULL_RESULTS.md"><img src="https://img.shields.io/badge/Full%20results-docs-blue" alt="Full results"></a>
<a href="https://yachyuth.github.io/secant_explorer.html"><img src="https://img.shields.io/badge/Live%20demo-secant%20explorer-green" alt="Live demo"></a>
<a href="data/DATASETS.md"><img src="https://img.shields.io/badge/Data-card-orange" alt="Data card"></a>
<a href="#reproduce"><img src="https://img.shields.io/badge/Code-reproduce-lightgrey" alt="Reproduce"></a>
</p>

![pipeline](figures/final/final_01_pipeline.png)

## Abstract

Measuring the contact angle of a droplet by hand is slow, and labelled photos are scarce. We ask whether a
boundary-conditioned diffusion model keeps droplet geometry accurate enough that **synthetic images with
analytic angle labels** can train a real-world contact-angle estimator. We fine-tune Stable Diffusion 1.5 with
a ControlNet on 3,894 real drop photos, render 8,000 contours whose left and right angles are known exactly from
a secant-circle model, re-measure the angle in every render, and keep only renders that pass this self-check.
A DINOv2-small regressor trained on those renders, with **no real angle labels**, reaches
**3.84° mean absolute error** on 60 held-out real drops, against 7.80° for the same contours drawn as plain
silhouettes and 2.12° for a model trained on 3,474 real drops. Diffusion therefore preserves geometry
*partly*: enough to close most of the synthetic-to-real gap, not all of it. Our real labels are fitted from
hand-drawn masks, not instrument readings, so the test shows agreement with mask-fit angles, not absolute accuracy.

## Contributions

1. **Analytic labels.** Droplet contours with exactly known (θ_L, θ_R) from the secant-circle model
   θ = arccos(b/R), including asymmetric two-arc drops.
2. **A geometric self-check.** Each generated image is segmented and its angle is re-measured. Median error is
   3.1° (90th percentile 10.5°), and only renders within τ = 5° are kept.
3. **A controlled comparison.** Silhouettes, unfiltered renders, filtered renders, small real sets and all-real
   data are trained with identical settings, with paired bootstrap confidence intervals.
4. **An honest evaluation.** Circular labels, an interleaved split, a mask-derived crop and a small test set are
   each checked and reported (see [Limitations](#limitations)).

## Method

<table>
<tr>
<td width="50%" valign="top">

**Geometry.** Each drop side is a circle of radius *R* cut by the substrate at signed distance *b*, so
θ = arccos(*b*/*R*). We sample θ in [10°, 170°] and set *b* = *R* cos θ. A tilted drop uses two arcs that
share the contact points, one per side. Small errors in *b* matter most near 0° and 180°
(Δθ ≈ Δ*b* / (*R* sin θ)).

</td>
<td width="50%" valign="top">

[![secant explorer](figures/final/secant_explorer.gif)](https://yachyuth.github.io/secant_explorer.html)

*Click for the interactive explorer.*

</td>
</tr>
</table>

**Generator.** Stable Diffusion 1.5 plus a ControlNet (initialised from the canny ControlNet), fine-tuned on
(contour map → photo) pairs from the real photos. A UNet LoRA is tested as an ablation. Rendering uses UniPC,
25 steps, guidance 5.0.

**Self-check.** A U-Net segmenter (validation IoU 0.936) outlines each rendered drop, a side-circle fit with a
known baseline re-measures the angles, and we keep a render when max |Δθ| ≤ τ. τ = 5° was chosen on real
validation data.

**Estimator.** DINOv2-small (with registers) → [CLS ‖ mean patch] → MLP → (θ_L, θ_R) / 180, smooth-L1 loss.
Horizontal flip swaps θ_L and θ_R; no rotation is used, because it would change the angle to the substrate.

![renders](figures/final/final_09_renders_cn.png)

*Generated renders for analytic contours from θ = 10° to 170° (rows 2 and 4 overlay the contour in red).*

## Results

Mean absolute error in degrees on real held-out drops (mean ± sd over 3 training seeds; 95 % CI from a
bootstrap over samples).

| Training set | Real angle labels | n train | Val MAE | **Test MAE** | 95 % CI |
|---|:---:|---:|---:|---:|---:|
| Geometry-only silhouettes | no | 1,790 | 9.10 ± 1.52 | 7.80 ± 1.63 | [7.13, 12.17] |
| Unfiltered diffusion | no | 1,790 | 5.04 ± 0.19 | 4.26 ± 0.21 | [3.30, 4.81] |
| **Filtered diffusion (τ = 5°)** | **no** | 746 | **4.74 ± 0.07** | **3.84 ± 0.23** | [3.26, 4.29] |
| 500 real drops only | yes | 500 | 3.70 ± 0.13 | 2.84 ± 0.06 | [2.30, 3.42] |
| Filtered diffusion + 500 real | yes | 1,246 | 3.33 ± 0.04 | 2.61 ± 0.08 | [2.14, 3.05] |
| All real training drops | yes | 3,474 | 2.91 ± 0.03 | 2.12 ± 0.08 | [1.60, 2.51] |
| U-Net mask + geometric fit (no learning) | no | – | 9.13 | 13.37 | [7.20, 21.53] |

<p align="center"><img src="figures/final/final_20_mae_by_trainset.png" width="80%" alt="MAE by training set"></p>

**Findings.**

- **Diffusion is what makes the synthetic data useful.** On the same contours, renders beat silhouettes by
  3.5° on test (paired difference −3.54°, CI [−5.34, −1.95]). Distribution distance agrees (KID on drop crops:
  224 × 10⁻³ for silhouettes, about 25 × 10⁻³ for renders, 2.3 × 10⁻³ for real vs real).
- **Geometry survives, with a few degrees of error.** Median |Δθ| is 3.1° over 8,000 renders, and it grows to
  5.3° for steep drops (160–170°), where renders come out about 3.7° flatter than the label.
- **The self-check filter helps only a little.** At equal size it gains 0.50° on test (CI [−0.90, −0.10]), but the
  gain is not clear on validation or on all test drops (the intervals touch zero).
- **A gap to real data remains.** The best synthetic-only model is 1.73° behind all-real training
  (CI [1.27, 2.19]). Adding filtered renders to 500 real drops helps slightly (−0.23° test, CI touches zero).
- **Steep drops are hardest.** Every model under-predicts angles above 120°, and porous or mortar surfaces are
  harder than smooth ones (5.81° vs 3.93° for the main synthetic model on all test drops).
- **LoRA changes texture, not geometry.** It gives more realistic crops but no consistent accuracy gain, so we do
  not claim a LoRA benefit.

<p align="center">
<img src="figures/final/final_21_error_vs_theta.png" width="48%" alt="Error vs angle">
<img src="figures/final/final_28_paired_differences.png" width="48%" alt="Paired differences">
</p>

The full tables (ablations, paired differences, size study, porous vs smooth, FID/KID) are in
[`docs/FULL_RESULTS.md`](docs/FULL_RESULTS.md).

## Limitations

- **Labels are fitted, not measured.** The data has no goniometer readings, so every real angle is fitted from a
  hand-drawn mask. The test shows agreement with mask-fit angles, and a bias shared by the annotation and the
  fit would not be visible. The self-check shares the same fitting family, so filter and test labels are not
  independent.
- **Not purely synthetic.** The generator and the segmenter train on real photos, and the checkpoint and τ are
  chosen on real validation labels. Only the angle labels used to train the regressor are synthetic.
- **Small test set.** 60 primary test drops; confidence intervals are about ±0.5–1°, so differences below
  about 1° between training sets are not resolved.
- **The split is by sample id, interleaved with training.** A nearest-neighbour check shows test samples are no
  closer to training than validation samples, but neighbouring ids look alike, so accuracy on a new setup is
  probably lower.
- **The crop uses the mask's bounding box.** Taking the box from the segmenter instead changes every MAE by
  less than 0.3° (post-hoc check).
- **In-domain generator.** All data come from one rig; transfer to other cameras, lighting or liquids is untested.

Details and the remaining caveats: [`docs/FULL_RESULTS.md`](docs/FULL_RESULTS.md#honest-limitations-read-before-quoting-a-number).

## Reproduce

```bash
conda create -n cs441final python=3.11 && conda activate cs441final
pip install -r requirements.txt
bash run_all.sh                    # every stage, in order (about 3.5-4 h on one 24 GB GPU)
python -m pytest -q                # unit tests: closed-form θ, edge cases 10°/90°/170°, flip swap
```

The real images and masks are not in the repository; place them at `dataset/{train,test}/{images,masks}/`.
Pretrained weights: `runwayml/stable-diffusion-v1-5`, `lllyasviel/control_v11p_sd15_canny`,
`facebook/dinov2-with-registers-small`. Single stages are listed in
[`docs/FULL_RESULTS.md`](docs/FULL_RESULTS.md#reproduce).

## Repository

```
src/phaseN_*.py     one entry point per phase        configs/    one config per phase
tests/              pytest suite                     run_all.sh  full reproduction
data/               frozen splits, labels, data card figures/    debug figures; final/ = figures used here
results/            result tables (CSV, JSON)        docs/       full results, interactive explorer
WORKLOG.md          append-only log of every stage   CLAUDE.md   project brief
```

## Acknowledgments

Built on Stable Diffusion, ControlNet, LoRA, DINOv2 and U-Net. Code and write-up were developed with the help of
Claude (Anthropic) as an AI assistant. Course: CS 441, University of Illinois Urbana-Champaign.

## Citation

```bibtex
@misc{reddy2026droplets,
  title  = {Can Diffusion Preserve Geometry? Synthetic Droplets with Analytic Contact Angles
            for Training a Real-World Angle Estimator},
  author = {Reddy, Y. Achyuth Kumar},
  year   = {2026},
  note   = {CS 441 final project, University of Illinois Urbana-Champaign},
  howpublished = {\url{https://github.com/YAchyuth/droplet-cs441}}
}
```
