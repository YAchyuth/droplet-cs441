# WORKLOG.md — append-only project log (CS 441 final project)

Never edit or delete earlier entries; corrections are new entries. One entry per stage:
date, what was done, numbers, problems, next step.

---

## 2026-12-12 12:18 — Phase 0: setup
**Did:** Read CLAUDE.md. The user asked for a fully autonomous run ("do not stop for any reason, take any
decisions/assumptions needed"), so open CLAUDE.md questions are decided here and logged instead of asked.
- Found the user's earlier attempt at the same project, `/home/aky3/droplet` (Oct 27–28, 2026; same D0 data):
  it has a tested mask→angle instrument, geometry generator, conditioning maps, ControlNet fine-tune and a
  U-Net segmenter, but no angle regressor and no evaluation. **Decision:** build this repo fresh and
  self-contained, *porting* that code (copied into `src/`, imports `dropca.*` → `src.*`) and *inheriting* its
  user-approved frozen split; every model is retrained here.
- Env: new conda env `cs441final` = clone of `droplet-gen` (Python 3.11.16, torch 2.11.0+cu128,
  diffusers 0.40.0, transformers 5.17.0, accelerate 1.15.0) + `python-dateutil`, `peft 0.22.0`, `pyarrow 26.0.1`.
  Always run with `PYTHONNOUSERSITE=1 ~/miniconda3/envs/cs441final/bin/python` (user-site shadows conda here).
  Pinned: `requirements.txt` (pip freeze, 89 pkgs).
- Hardware: 2× RTX 4090 (24 GiB each), 32 CPU, 125 GiB RAM, 171 GiB free disk. All training on GPU.
- Cached (no downloads needed): runwayml/stable-diffusion-v1-5, lllyasviel/control_v11p_sd15_canny,
  facebook/dinov2-with-registers-{small,base}.
- Resolution 512×512 for the generator (D0 is 448²; VRAM is not tight). Seeds fixed (0) in every script.
- Layout: `src/` (package; `python -m src.phaseN_...`), `configs/`, `data/`, `outputs/` (git-ignored), `figures/phaseN/`, `tests/`.
**Numbers:** —
**Problems:** `droplet-gen` lacks `python-dateutil` once user-site is disabled (pandas import fails) → installed into `cs441final`.
**Next:** Phase 1 splits + labels; start Phase 2 immediately (critical path).

## 2026-12-12 12:18 — Phase 1a: splits frozen (inherited) + Phase 2 pairs; ControlNet training started
**Did:** `python -m src.phase1_splits` → `data/splits/d0_{train,val,test}.csv` + `SHA256SUMS`.
Assignment inherited unchanged from the 2026-10-27 freeze (split by sample id; test = all 66 ids that have an
image in the delivered `test/` folder, **including the 125 train-folder frames of the 11 ids that leak
across the delivered folders** (48, 521, 541, 551, 561, 571, 581, 591, 601, 611, 631); val = 10 % of the other ids).
Excluded everywhere: 80 misaligned masks (frame IoU < 0.90), 66 byte-identical duplicate frames, 2 manual.
`python -m src.phase2_controlnet pairs` → 3894 train / 424 val (condition, photo) pairs at 512².
**Numbers:** train 526 samples / 3894 kept imgs; val 58 / 424; test 66 / 189.
SHA-256: train 4ebab526…b33a4, val 70ccd622…a9550, test 1c280b13…aa5.
**Problems:** a few D0 drops are coloured liquids, not water (e.g. 429_3); kept (cannot be filtered reliably), noted in DATASETS.md.
**Figures:** figures/phase2/phase2_pairs_examples.png
**Next:** ControlNet fine-tune running on cuda:0 (0.46 s/step, batch 8, 3000 steps); in parallel: Phase 1 labels/figures,
Phase 3 contours, segmenter (cuda:1).

## 2026-12-12 12:30 — Phase 1b: real labels, audit, DATASETS.md
**Did:** `python -m src.phase1_audit` (new; CPU, 24 workers): ported mask→angle instrument (`src/measure/mask_fit.py`,
settings `configs/phase1_data.yaml → mask_fit`) on every frame of all three frozen splits → `data/labels/real_drops.csv`
(one row per drop; θ_L/θ_R = local-circle tangent, half-window/full-circle/poly reference columns, validity, confidence,
contact points, bbox, baseline origin + tilt, `label_ok` = both sides valid + confident + frame not excluded,
`gt_source = mask_fit`, `in_delivered_test`). Tagged the 66 test samples porous/smooth by eye (substrate crops at full
resolution) → `data/labels/test_substrate_tags.csv`. Wrote `data/DATASETS.md` (CLAUDE.md §2 table filled; roles →
D0 subsets; circularity flagged). Tests: adapted the ported tests (test_measure.py now inlines the two inherited configs;
test_smoke.py `src.__version__`); added tests/test_angle_edge_cases.py (closed form θ = arccos(b/R) exact at 10/90/170°
for 3 radii + sign convention; instrument on anti-aliased caps at 10/90/170° within 2°, L/R symmetric) and
tests/test_labels.py (split files ↔ dataset/, leaking ids in test, label-table consistency, every test sample tagged).
**Numbers:**
- 7309 drops in 4655 frames (7161 in kept frames). Regression vs 2026-10-27 run: 7309/7309 matched, max |Δθ| = 3e-14°.
- label_ok drops: train 3474 (480 samples), val 293 (48), test 200 (58); primary test (delivered `test/` frames) 60 drops / 57 samples.
- Valid sides 12760/14618 (87.3 %; 1820 border-cut, 14 circle misses base), confident 10478 (82.1 % of valid).
- θ (label_ok, both sides): median 81.3°, p5 34.2°, p95 149.5° (train 81.1°, val 75.5°, test 85.0° medians); |θ_L − θ_R| median 2.3°; |tilt| median 1.0°.
- Drop size (label_ok): bbox width median 133 px, height median 58 px at 448².
- Instrument on synthetic caps: error +0.004/+0.023° at 10° (13 px tall), +0.03/−0.02° at 90°, −0.30/−0.31° at 170°.
- Test substrate tags: 19 porous / 47 smooth samples (14 tags marked uncertain); label_ok test drops porous 127 / smooth 73
  (delivered frames: porous 17 / smooth 43).
- Tests: 100 passed (test_mask_fit, test_measure, test_splits, test_d0_audit, test_smoke, test_prompts, test_angle_edge_cases, test_labels).
**Problems:** no instrument-measured angles exist → real val/test labels are mask-fitted (circular w.r.t. the self-check
instrument; flagged in DATASETS.md §4). Primary test set is small (60 drops) → report bootstrap CIs by sample.
Porous tags are by eye; fine-grained grey blocks (ids 11/21/31/48/51) are the main uncertainty.
**Figures:** figures/phase1/phase1_grid16_{train,val,test}.png, phase1_image_sizes.png, phase1_theta_hist.png,
phase1_split_counts.png, phase1_maskfit_qa_00..09.png, phase1_test_porous_sheet_{1,2,3}.png
**Next:** use `label_ok` drops of val for model/threshold selection and of test (primary: `in_delivered_test`) for the single final report.

## 2026-12-12 12:33 — Phase 3: analytic contours
**Did:** `python -m src.phase3_contours` (new; `configs/phase3_contours.yaml`, seed 0, CPU pool). Analytic drops on the
512² canvas: `circle` (symmetric, 40 %) and `two_arc` (shared apex with horizontal tangent; per-side
R_side, b_side = R_side·cos θ_side; θ_R = θ_L + U[−30°, 30°] reflected into [10°, 170°]); θ_L ~ U[10°, 170°].
Size = max(bbox w, h) ~ log-normal fitted to complete real D0-train drops (data/inherited/d0_drops_2026-10-27.csv,
×512/448, n = 4915; μ = 5.000, σ = 0.464, clipped to p2–p98 = 68.9–387.4 px); apex height ≥ 12 px (flat drops
widened, θ untouched); substrate height = empirical real base rows + N(0, 4 px); tilt α ~ N(0, 1.5°) clipped ±5°
(drop + substrate rotated together); too big → shrink size only. Per id: `outputs/phase3/cond/<id>.png` via
`src.phase2_controlnet.render_condition` (the same function as the real pairs), `mask/<id>.png` (anti-aliased,
evaluated in the drop bbox ± 8 px — identical to the full-frame field, tested), `contour/<id>.npy`,
`silhouette/<id>.png` (geometry-only render, set (a): flat bg/substrate/drop levels, optional highlight, blur
σ 0.5–1.5 px, noise). `outputs/phase3/contours.parquet`: 8000 rows × 32 cols (id, split_syn, family, symmetric,
theta_L/R, R_L/R, b_L/R, H, base_width, size_px, tilt_deg, origin, cpL/cpR, bbox (image coords), paths,
mask_err_px, seed). ids are iid draws → any prefix is an unbiased subset. Tests: rewrote tests/test_geometry.py and
tests/test_conditioning.py for this repo (inherited configs inlined) + new: arccos(b/R) at 10/90/170°, contact
x = ±√(R² − b²), sign convention, two-arc side circles through contact + apex, numeric tangent incl. 10°/170° for
both families, tilt invariance, Phase-3 sampler (inside frame, θ_L/θ_R marginals uniform within 4 SE, family /
asymmetry rules, contacts on the tilted substrate, determinism, size tracks real), condition bright on arc and both
contacts and 0 elsewhere, condition == direct render_condition, mask iso-line < 1 px, bbox mask == full frame.
**Numbers:** n = 8000 (two_arc 4774, circle 3226); θ_L 10.01–170.00°; asymmetric |θ_L − θ_R| median 13.8°;
size median 152.6 px (real 140.6 px), apex height median 67.6 px, base width median 130.0 px; 149 drops shrunk
to fit; split_syn train 7170 / val 830. Mask 0.5 iso-line ↔ contour: median 0.101 px, p99 0.417 px, max 0.469 px
(< 1 px; largest at sharp low-θ corners). Condition line cross-section integral: synthetic 1.50 px vs real 1.48 px.
Render wall time 337 s (8000). Tests: 243 passed (test_geometry.py + test_conditioning.py).
**Problems:** first full render used 24 workers with multi-threaded BLAS (load ≈ 143, slowed GPU jobs); now 16
workers and OMP/MKL/OpenBLAS = 1 thread (set inside the module). Height/width distribution differs from real by
design (uniform θ vs real θ centred near 81–92°).
**Figures:** figures/phase3/phase3_contours_25.png, phase3_theta_coverage.png, phase3_size_match.png,
phase3_cond_vs_real.png, phase3_silhouettes_16.png, phase3_alignment.png
**Next:** Phase 4 — render cond/<id>.png with the fine-tuned ControlNet (first 2000 ids first; same seeds).

## 2026-12-12 12:50 — Phase 2 (step 1): ControlNet fine-tune finished
**Did:** `python -m src.phase2_controlnet train` (cuda:0): ControlNet initialised from `control_v11p_sd15_canny`,
SD 1.5 UNet/VAE/CLIP frozen, fixed prompt "photo of a water droplet on a surface, side view", bf16, batch 8,
lr 1e-5, 3000 steps (≈ 6 epochs of 3894 pairs), caption dropout 5 %, hflip. Held-out (D0 val, never trained on)
renders every 500 steps. → `outputs/phase2/controlnet/final`.
**Numbers:** 0.46 s/step, 12.5 GiB peak, 23 min. Held-out ε-MSE (fixed noise, 25 batches): 0.1227 (500) →
0.1224 (1000) → 0.1222 (1500) → 0.1220 (2000) → 0.1219 (2500) → 0.1218 (3000). The ε-loss is dominated by the
noise and barely moves; the held-out figures are the real check.
**Observed (figures):** from step 1000 on, drops follow the contour (arcs and contact points), the tilted
substrate line is followed, scenes look like D0 (backdrops, substrates, reflections). Failure modes, kept for
the self-check to catch: very flat drops (θ ≲ 25°) render as dark, low-contrast lenses or merge into the
substrate edge (352_4, 432_4); a near-180° drop can show a neck below the line (seen in the Phase 4 smoke test).
**Problems:** CPU oversubscription from the Phase 3 pool (BLAS threads) slowed training to ~1 s/step for a while
→ all pools now run with OMP/MKL/OPENBLAS = 1 thread.
**Decision:** ControlNet alone already looks D0-like, so per CLAUDE.md the LoRA step is run as an *ablation*
(with/without LoRA), not as the main generator.
**Figures:** figures/phase2/phase2_heldout_step{00500..03000}.png, phase2_loss_curve.png
**Next:** Phase 4 render of contours c000000–c001999 on both GPUs; then UNet LoRA (cuda:1).

## 2026-12-12 12:48 — Phase 5a: segmenter (self-check instrument)
**Did:** `python -m src.phase5_segmenter` (new; config `configs/phase5_segmenter.yaml`): ported U-Net (base 32, depth 4,
7.8 M params) trained on D0 train only (3894 frames; 384² aug. crops, batch 16, AdamW 1e-3 OneCycle, 40 epochs, bf16,
cuda:1, seed 0), best checkpoint by D0 val IoU → `outputs/phase5/segmenter/best.pt`. Then a noise-floor study on all 424
kept D0 val frames: θ from the U-Net mask vs θ from the GT JPEG mask (same `fit_mask` instrument, drops matched by bbox
IoU ≥ 0.5), at native 448² and with the photo resized to 512² (generator canvas) → `outputs/phase5/segmenter_val_angles.csv`,
`outputs/phase5/segmenter_eval.json`. Added `fit_known_baseline()` (per-side fits with the substrate line GIVEN) and
compared 6 estimator variants. tests/test_segmenter.py adapted (+ bbox matching, known-baseline fit on synthetic caps
θ = 30/90/150°): 7 passed.
**Numbers:**
- Training 18.8 min (21–39 s/epoch; CPU shared with other jobs), 3.4 GiB VRAM. Best val IoU 0.9348 (epoch 36/40, bf16).
  Eval (fp32 + hflip TTA): val IoU **0.9363 at 448²**, **0.9320 at 512²** → scale-robust.
- Instrument noise, default rule (Phase-1 local circle, baseline re-fitted on the predicted mask, both sides confident;
  825 GT valid+confident sides, 58 samples): 448²: median |Δθ| 2.60°, MAE 10.05°, p90 18.97°, coverage 44.2 %;
  512²: median 3.42°, MAE 16.64°, p90 68.9°, coverage 37.9 %. Heavy tail = gross θ → 0°/180° failures, mostly big drops (60–180 px tall).
- Cause (overlays): the U-Net follows the drop **arc** closely but its **bottom edge** along the substrate is wavy / has tails,
  so the baseline re-fitted from the predicted mask is tilted/offset.
- **Recommended for generated images** (substrate line known analytically; sides are exact circle arcs): side-circle fit,
  substrate line given, ignore contour points < 5 px (at 448², i.e. 5.7 px at 512²) above it:
  448²: median 1.61°, MAE 2.95°, p90 5.75°, bias −1.09°, coverage 96.7 %; **512²: median 1.56°, MAE 2.97°, p90 6.02°,
  bias −0.54°, coverage 96.2 %**. Share of real sides with |Δθ| ≤ 3° / 5° / 8° (512²): 73.6 % / 87.5 % / 93.8 %.
**Problems:** τ = 3° is below the instrument's own floor for ~1/4 of real sides (even a perfect generator would lose them);
τ = 5–8° is the meaningful range. Real-val "GT baseline" stands in for the analytic one here (mask annotation adds its own offset).
**Figures:** figures/phase5/phase5_segmenter_training.png, phase5_segmenter_val_examples.png, phase5_instrument_noise.png
**Next:** Phase 5 self-check on generated images with `fit_known_baseline(contour, contour_img, 512, 512,
dict(mask_fit, skip_px=5*512/448), analytic_origin, analytic_tilt)` and θ_circle per side vs the analytic labels.

## 2026-12-12 12:58 — Phase 4: renders of the first 2000 analytic contours (ControlNet only, `cn`)
**Did:** `python -m src.phase4_render --variant cn --start 0 --stop 2000 --shard {0,1} --nshards 2` (cuda:0 + cuda:1):
SD 1.5 + fine-tuned ControlNet, fp16, UniPC 25 steps, guidance 5.0, conditioning scale 1.0, fixed prompt,
negative prompt incl. "multiple droplets, extra droplets", seed = 1 000 000 + contour number, batch 8.
→ `outputs/phase4/cn/img/c000000–c001999.png` + `meta_*.jsonl`; `--figures` → grid + zoom figures.
**Numbers:** 0.70 s/img per GPU, 2000 images in 12 min, peak 4.0 GiB.
**Observed (figures):** θ ≳ 30° drops follow the contour closely; θ ≲ 25° drops often render as a dark thin lens
or vanish into the substrate edge; near 170° the substrate under the drop is sometimes not straight (leaf-like
edge). Extra drops appear despite the negative prompt (437 / 2000 images have ≥ 1 extra blob ≥ 50 px, counted
in Phase 5).
**Problems:** diffusers 0.40 removed `pipe.enable_vae_slicing()` → `pipe.vae.enable_slicing()` (first launch crashed, relaunched).
**Figures:** figures/phase4/phase4_samples_grid_cn.png, phase4_zoom_cn.png
**Next:** Phase 5 self-check of the 2000 renders; LoRA training (cuda:1) in parallel.

## 2026-12-12 13:05 — Phase 5b: geometric self-check of the cn renders (label filter) + training sets
**Decision (estimator):** Phase 5a showed that the Phase-1 label rule applied to *U-Net* masks (local circle with
the baseline re-fitted on the predicted mask) has heavy tails (D0 val at 512²: median |Δθ| 3.4°, p90 69°,
coverage 38 %), while a side-circle fit with the substrate line *given* has median 1.6°, p90 6.0°, coverage 96 %.
Renders have an exact analytic line and exactly circular sides, so the self-check now uses
`fit_known_baseline` (Phase 5a) with the analytic origin/tilt and a 5 px (at 448²) band → θ̂ = side-circle angle.
The Phase-1 rule is still computed on the same masks (`theta_p1_*`) for comparison. Unit tests:
`tests/test_selfcheck.py` (analytic mask as a perfect segmentation returns the labels within 0.5°; a mask
shifted 6 px is rejected) — 2 passed.
**Did:** `python -m src.phase5_selfcheck --variant cn --limit 2000` → `outputs/phase5/selfcheck_cn.csv`,
`selfcheck_cn_summary.json`, sets `outputs/phase5/sets/{geom_only, unfiltered_cn, filtered_cn_t3/t5/t8}.csv`.
**Numbers (2000 renders):** U-Net found the drop in 1995 (5 no_drop), median IoU vs analytic mask 0.920;
both sides measurable 1622; per-side coverage 86.3 % (Phase-1 rule: 73.6 %).
|Δθ| per contact point: median 3.09°, mean 5.11°, p90 10.14° (Phase-1 rule on the same masks: median 9.35°,
p90 75.9°). Instrument floor (same estimator on the analytic mask): median 0.028°, p90 0.147° → essentially
all of the 3° is diffusion + segmentation (U-Net alone on real val: median 1.6°, Phase 5a).
Kept: τ = 3° → 435 (21.8 %), τ = 5° → 834 (41.7 %), τ = 8° → 1203 (60.2 %). 148 of the 834 τ=5 images also
contain an extra drop elsewhere (the ViT crop is centred on the analytic drop).
By mean θ (keep τ=5): 10–30° 44 %, 30–60° 49 %, 60–90° 54 %, 90–120° 44 %, 120–140° 38 %, 140–150° 29 %,
150–160° 18 %, 160–170° 11 % → the filter **removes high-θ drops preferentially**; the filtered sets are no
longer uniform in θ.
**Error law (CLAUDE.md §3 hypothesis Δθ ≈ κ_c·Δb/sin θ):** soft-L1 fit c0 + Δb/(R sin θ): Δb = 1.00 px,
c0 = 2.35°. Binned median |Δθ|: 2.2° (10–20°), 3.0° (20–30°), 3.1° (30–60°), 2.7° (60–90°), 3.3° (90–120°),
3.3° (120–150°), 3.8° (150–160°), 4.3° (160–170°). Implied Δb = |Δθ|·R·sin θ is **not flat** (median 4.1–4.6 px
below 60°, 3.2–3.6 px at 60–120°, 2.0 px at 150–160°, 1.5 px at 160–170°): the 1/sin θ rise is seen only at
high θ; at low θ the error is smaller than the law predicts (flat drops are wide, R large). Law only partially
supported; reported as such.
**Problems:** `write_sets` crashed on `reset_index()` (id is index and column) → `reset_index(drop=True)`;
smoke-test outputs (96 images, tag `smoke`) moved to the scratchpad, not kept in the repo.
**Disclosure:** while the ViT runs were starting, `python -m src.phase7_eval --skip-fid` was smoke-tested on the
only finished model (e_real, the real-data reference); it prints test numbers. They were not used for any
choice: τ and the reported models are selected on D0 val only.
**Figures:** figures/phase5/phase5_dtheta_hist_cn.png, phase5_dtheta_vs_theta_cn.png, phase5_acceptance_cn.png,
phase5_best_worst_cn.png
**Next:** Phase 6 runs (a) geometry-only, (b) unfiltered, (c) filtered τ = 3/5/8 on the 2000-contour sets.

## 2026-12-12 13:10 — Phase 2 (step 2): UNet LoRA on the frozen ControlNet (ablation generator)
**Did:** `python -m src.phase2_lora` (cuda:1): peft LoRA rank 16 (alpha 16, gaussian init) on the UNet attention
projections (to_q/k/v/out.0; 3.19 M trainable params, fp32), fine-tuned ControlNet frozen in the loop, same
ε-MSE objective, pairs, prompt and caption dropout; batch 8, lr 1e-4, 50 warmup, 1500 steps
→ `outputs/phase2/lora/final/pytorch_lora_weights.safetensors` (loaded + fused at scale 1.0 for `cn_lora`).
A 10-step smoke run (outputs in the scratchpad) was done first.
**Numbers:** 0.44 s/step, 5.9 GiB peak, 12 min (12:57:51 → 13:09:52).
**Observed (figures, same seed per column):** the LoRA mostly changes substrate *texture* (grittier,
mortar-like surfaces, scratches); drop shape and placement are unchanged at this strength. No visible
improvement of the flat-drop failure (432_4, 352_4 still dark lens / merged edge).
**Figures:** figures/phase2/phase2_lora_heldout_step{00500,01000,01500}.png
**Next:** render c000000–c001999 with `cn_lora` (cuda:1), self-check, LoRA ablation ViT runs.

## 2026-12-12 13:21 — Phase 6 (round A): ViT on the 2000-contour sets, seed 0; τ* selected on D0 val
**Did:** `python -m src.phase6_vit` (cuda:0, two runs at a time), identical settings for every set
(`configs/phase6_vit.yaml`: DINOv2-S/14 + registers, 2000 steps, batch 64, AdamW 2e-5 / 5e-4, cosine, smooth-L1
β = 0.02, crops 1.5 × bbox → 224², colour/blur/noise + scale/shift jitter, hflip with θ_L ↔ θ_R swap, no
rotation; real-val MAE every 250 steps → best.pt). Synthetic sets use their `split_syn == train` part.
**Fix before these runs:** the crop size was read with `r.size` (= number of columns of a pandas row, ~50 px), so
every crop was a tiny zoom; the first real-only run sat at 25–26° real-val MAE (train-mean baseline 33°). Column
renamed `bsize` and read with `r["..."]` in angle_vit / phase6 / phase7; crops verified visually
(`figures/phase6/phase6_crops_augmentation.png`). The buggy run was discarded.
**Numbers (best real D0 val MAE, mean of θ_L/θ_R; n = training images):**
(a) geometry-only 10.74° (n 1790, step 1500; synthetic-val 0.35° → pure domain gap) ·
(b) unfiltered diffusion 4.83° (n 1790, step 500) ·
(c) filtered τ=3° 5.01° (n 386) · τ=5° 4.72° (n 746, step 250) · τ=8° 4.89° (n 1076) ·
(ref) real D0 train only 2.88° (n 3474).
**Selection:** τ* = 5° (lowest val MAE among τ ∈ {3, 5, 8}, seed 0; written to outputs/phase6/selected_tau.txt).
Caveat: the three filtered runs and (b) are within ~0.3° of each other and their val curves fluctuate by
±0.3° between evaluations (τ=5's best is its first evaluation) → seeds 1–2 are run for a, b, c(τ*), d, e.
**Problems:** queue scripts that waited with `pgrep -f <script name>` never released, because the tool's wrapper
shells keep the launch string in their command line; ~10 min of GPU0 idle; replaced by PID / done-file waits.
**Figures:** figures/phase6/phase6_run_{a_geom,b_unfilt,c_filt_t3,c_filt_t5,c_filt_t8,e_real}.png
**Next:** (d) filtered τ* + 500 real, (b') unfiltered size-matched to (c) (n = 746), seeds 1–2, 500-real-only
control, LoRA ablation, 8k renders for the size ablation.

## 2026-12-12 13:50 — Phase 4/5 (LoRA generator): cn_lora renders + self-check
**Did:** `python -m src.phase4_render --variant cn_lora --start 0 --stop 2000` (cuda:1, ControlNet + UNet LoRA
fused at scale 1.0, same prompt / seeds / sampler as `cn`, so every image differs from its `cn` twin only by the
LoRA) → `outputs/phase4/cn_lora/img/`; `--figures`. Then `python -m src.phase5_selfcheck --variant cn_lora --limit 2000`
(cuda:1, same segmenter, estimator and τ grid as `cn`) → `outputs/phase5/selfcheck_cn_lora*.{csv,json}`, sets
`unfiltered_cn_lora` (2000), `filtered_cn_lora_t{3,5,8}` (410 / 796 / 1162).
**Numbers (2000 renders, cn_lora vs cn):** no_drop 5 vs 5; both sides measurable 1647 vs 1622; median IoU vs analytic
mask 0.919 vs 0.920; median |Δθ| 3.25° vs 3.09°, mean 5.37° vs 5.11°, p90 10.71° vs 10.14°; kept τ = 3/5/8°:
20.5 / 39.8 / 58.1 % vs 21.8 / 41.7 / 60.2 %; extra drops in 324 vs 437 images; error-law fit Δb = 1.41 px vs 1.00 px.
Instrument floor identical (median 0.028°, p90 0.147°; it depends only on the analytic masks).
Render speed 0.70 s/img (one GPU), 22 min.
**Reading:** the LoRA does not make the geometry better or worse in a way the filter can see (all differences
≤ 0.6° in the medians/p90 and ≤ 2 points in acceptance); it mainly changes texture (fewer spurious extra drops,
grittier substrates). The same θ-dependence of acceptance appears (12 % kept at 160–170° for τ = 5°).
**Figures:** figures/phase4/phase4_samples_grid_cn_lora.png, phase4_zoom_cn_lora.png;
figures/phase5/phase5_{dtheta_hist,dtheta_vs_theta,acceptance,best_worst}_cn_lora.png
(acceptance figures of cn and cn_lora redrawn from the saved csv with `--figures-only` to add a suptitle;
sets and summaries untouched).
**Next:** LoRA ViT runs (bl_unfilt, bl_filt) — reported in the Phase 6 round-B entry.

## 2026-12-12 14:05 — Phase 6 (round B): seeds, (d), size-matched (b'), 500-real control, LoRA ablation
**Did:** `python -m src.phase6_vit` with the round-A settings unchanged (val-picked checkpoints, flip TTA in val):
(d) `d_filt_real500` = filtered τ* = 5° set (746) + 500 random D0-train real drops; (b') `b_unfilt_matched` =
746 random images of the unfiltered set (same n as (c)); control `e_real500` = the same 500 real drops alone
(`real:train:500`, the subset is drawn with the run seed, so d and e500 of one seed share the 500 drops);
LoRA ablation `bl_unfilt` (`unfiltered_cn_lora`, 1790) and `bl_filt` (`filtered_cn_lora_t5`, 711).
Training-seed repeats `<name>_s1/_s2` (seed 1, 2; seed also re-draws any random subset) for a, b, b', c(τ*), d,
e, e500, bl_unfilt, bl_filt → 3 seeds each; c τ=3°/8° stay single-seed. Two runs share a GPU (~4 min each).
**Numbers (best real D0-val MAE, mean ± sd over seeds; per-seed s0/s1/s2):**
- (ref) all real (3474): 2.91 ± 0.03 (2.88/2.94/2.92)
- (d) filtered + 500 real (1246): 3.33 ± 0.04 (3.36/3.34/3.28)
- (ref) 500 real only: 3.70 ± 0.13 (3.76/3.80/3.56) → adding the 746 filtered renders to 500 real drops lowers
  val MAE by ≈ 0.37° in every seed pair (paired by subset).
- (c) filtered τ=5° (746): 4.74 ± 0.07 (4.72/4.82/4.69)
- (b) unfiltered (1790): 5.04 ± 0.19 (4.83/5.20/5.10); (b') unfiltered, 746: 5.05 ± 0.26 (5.27/4.75/5.12)
  → at equal n the filter gains ≈ 0.3° on val, about one seed-sd of (b'); not a large effect.
- (a) geometry-only (1790): 9.10 ± 1.52 (10.74/7.74/8.83) — by far the largest seed spread.
- LoRA: unfiltered 5.03 ± 0.22 (4.78/5.09/5.20) vs 5.04 without; filtered 4.94 ± 0.22 (5.17/4.73/4.90, n 711)
  vs 4.74 without → no measurable benefit from the LoRA.
- Single seed: c τ=3° 5.01 (n 386), τ=8° 4.89 (n 1076).
Best checkpoints of the synthetic-only runs come early (step 250–1000 of 2000, except a and b'), i.e. real-val
error is lowest before the ViT fits renderer-specific detail; real-data runs peak late (1000–2000).
**Also:** queue F (extra seeds b'/bl, cuda:1) and a reverse-walking helper render (`--reverse`, cuda:1, waits for its
own shard; the two walkers meet in the middle, same images because seeds depend only on the id) were added so
both GPUs stay busy; `run_all.sh` lists the same runs sequentially. FID/KID (no model, no labels) was computed
early with `python -m src.phase7_eval --fid-only` while the renders ran; Phase 7 reuses `realism.csv`.
**Problems:** a background wait written with `pgrep -f <pattern>` matched its own shell again (same bug as round A;
it only delayed a notification, no job waited on it) → waits use files or `kill -0 <pid>`.
**Figures:** figures/phase6/phase6_run_<name>.png for every run; phase6_crops_augmentation.png redrawn (adds the
LoRA set row).
**Next:** 8000-render self-check (tag 8k) → size ablation n500/1000/2000/all, unfiltered-8k, geometry-only-8k;
then Phase 7 on all runs (test scored once).

## 2026-12-12 14:34 — Phase 4/5/6 (round C): 8000 renders, 8k self-check, size ablation
**Did:** `python -m src.phase4_render --variant cn --start 2000 --stop 8000` in two shards (cuda:0 / cuda:1; the
cuda:1 helper walked shard 0 from its end after finishing shard 1, 14:20:54 → 14:23:14) → all 8000 contours
rendered with `cn` (finished 14:23:15). `python -m src.phase5_selfcheck --variant cn --tag 8k` (all 8000, same
estimator/τ grid; the 2000-contour csv/sets are untouched) → `selfcheck_cn_8k*`, sets `geom_only_8k`,
`unfiltered_cn_8k`, `filtered_cn_8k_t{3,5,8}`. Then single-seed ViT runs: n500/n1000/n2000 (random subsets, seed 0)
and n_all of `filtered_cn_8k_t5`; `unfilt_all` (`unfiltered_cn_8k`); `a_geom_all` (`geom_only_8k`); `--summary`.
**Numbers (8000 renders):** no_drop 26; both sides measurable 6538; median IoU 0.920; |Δθ| median 3.06°, mean 5.29°,
p90 10.52° (2000-contour run: 3.09 / 5.11 / 10.14 → stable); kept τ = 3/5/8°: 23.1 / 42.6 / 60.2 % (1845 / 3411 / 4814;
train split 3047 at τ = 5°); extra drops in 1657 images (20.7 %); error-law fit Δb = 1.25 px, c0 = 2.08°.
By θ (per contact point): median |Δθ| 2.6° (10–20°), 2.9 (20–30), 2.9 (30–60), 2.6 (60–90), 3.1 (90–120), 3.4 (120–150),
3.9 (150–160), 5.3° (160–170°); mean signed error −3.7° at 160–170° (renders measure flatter than the label there),
+1 to +2° at 60–150°. Keep rate (τ = 5°) by mean θ: 43 % (10–30°), 55, 54, 45, 34, 32, 21, 8 % (160–170°).
**ViT size ablation (best real D0-val MAE, seed 0):** filtered τ=5° from the 8k pool: n=500 5.08°, 1000 4.41°,
2000 4.35°, all 3047 4.12° (best synthetic-only val so far; its checkpoint is at step 250) · unfiltered, 7170
renders: 4.42° (2000-pool unfiltered: 5.04 ± 0.19) · geometry-only, 7170 silhouettes: 10.37° (2000: 9.10 ± 1.52).
→ more diffusion renders help (filtered or not); more silhouettes do not; at the largest sizes the filtered set
(3047) is still ≈ 0.3° better on val than 2.4× as many unfiltered renders. Single seeds; the seed sd of the
synthetic runs is 0.07–0.26° (1.5° for geometry-only).
**Problems:** none in the jobs. The session was idle from 14:34 to 16:59 (no work lost; the GPUs simply waited).
**Figures:** figures/phase5/phase5_{dtheta_hist,dtheta_vs_theta,acceptance,best_worst}_cn_8k.png,
figures/phase6/phase6_run_{n500,n1000,n2000,n_all,unfilt_all,a_geom_all}.png, phase6_val_summary.png
**Next:** Phase 7 on all 35 runs (test scored once), FID/KID reused from 13:51.

## 2026-12-12 17:05 — Phase 7: evaluation on real D0 (test scored once) + realism + paired comparisons
**Did:** `python -m src.phase7_eval --config configs/phase7_eval.yaml --device cuda:0 --reuse-fid` (16:59–17:01)
on all 35 runs (+ two references), FID/KID from the 13:51 `--fid-only` run (`outputs/phase7/realism.csv`).
Code changes before this run (no test numbers had been looked at except the disclosed 12:55 smoke test):
(1) the overlay figures and the Phase 8 pipeline panel use the synthetic-only training set with the lowest
**mean val** MAE among the 3-seed synthetic sets {a, b, b', c τ*} (rule in `configs/phase7_eval.yaml →
synthetic_candidates`) → **c_filt_t5** (val 4.74, written to `outputs/phase7/selected_synthetic_run.txt`);
(2) test whiskers = seed-0 bootstrap CI half-widths centred on the seed mean (was: CI endpoints vs the mean);
(3) new paired comparisons (`comparisons.csv`, `phase7_paired_differences.png`): per-drop |error| averaged over
each set's seeds, A − B on the same drops, 95 % CI by bootstrap over sample ids, on val / test / test-all;
(4) error-vs-θ panel restricted to 6 runs (`theta_runs`); ablation panels without lines between unrelated sets,
n in the tick labels, one shared legend (redrawn from `results_by_trainset.csv` after a legend covered points);
(5) `--fid-only` / `--reuse-fid`. Tests: tests/test_phase7_aggregate.py (base names, seed aggregation, seed-0 CI,
half-widths) — 2 passed; the figure code was also dry-run on random numbers in the scratchpad.
**Numbers (MAE °, mean ± sd over seeds; test = 60 drops of the delivered test frames; test-all = 200 drops):**
- (a) geometry-only 1790: val 9.10 ± 1.52, test 7.80 ± 1.63, test-all 8.36 · (b) unfiltered 1790: 5.04 ± 0.19,
  4.26 ± 0.21, 5.27 · (b') unfiltered 746: 5.05 ± 0.26, 4.34 ± 0.19, 5.47 · (c) τ=3° 386: 5.01, 4.01, 5.43 ·
  **(c) τ=5° 746: 4.74 ± 0.07, 3.84 ± 0.23 [seed-0 CI 3.26, 4.29], 5.12** · (c) τ=8° 1076: 4.89, 4.13, 5.31 ·
  (d) τ=5° + 500 real: 3.33 ± 0.04, 2.61 ± 0.08, 3.42 · 500 real only: 3.70 ± 0.13, 2.84 ± 0.06, 3.70 ·
  all real 3474: 2.91 ± 0.03, 2.12 ± 0.08 [1.60, 2.51], 3.11 · U-Net + fit (no learning): 9.13, 13.37 (coverage
  86 %), 8.22 · train mean: 33.11, 31.64, 24.45.
- Ablations: 8k pool filtered n=500/1000/2000/3047: val 5.08/4.41/4.35/4.12, test 4.24/3.21/3.66/3.58;
  unfiltered 7170: 4.42 / 2.93; geometry-only 7170: 10.37 / 9.37; LoRA unfiltered 5.03 ± 0.22 / 3.63 ± 0.27;
  LoRA filtered 4.94 ± 0.22 / 4.11 ± 0.14.
- Paired (A − B, CI): diffusion − silhouettes −4.06 [−6.19, −2.14] val, −3.54 [−5.34, −1.95] test;
  filter at equal n −0.30 [−0.71, +0.12] val, −0.50 [−0.90, −0.10] test, −0.35 [−0.72, +0.01] test-all;
  (d) − 500 real −0.37 [−0.66, −0.07] val, −0.23 [−0.52, +0.01] test; c τ* − all real +1.73 [+1.27, +2.19] test;
  LoRA unfiltered −0.02 (val, n.s.) / −0.63 [−1.01, −0.27] (test); LoRA filtered +0.19 / +0.27 (n.s.);
  8k vs 2k unfiltered −1.33 [−1.89, −0.80] test; 8k vs 2k silhouettes +1.57 [+0.85, +2.36] test.
- Porous vs smooth (test-all): every model is worse on porous (c τ* 5.81 vs 3.93; all real 3.64 vs 2.17).
- Mean signed error on test-all: −1.3° (all real) … −8.6° (silhouettes); all models under-predict θ > 90°.
- Realism (n = 796 per set; vs real D0 val+test photos): KID×10³ crops: real-train reference 2.3, silhouettes 223.8,
  diffusion 27.7–28.5, diffusion+LoRA 23.6–23.7; FID crops 78.9 / 284.7 / 111.7–111.9 / 108.0–108.5.
**Reading:** see README "Results" (findings 1–9). The primary test split is easier than val for every learned
model (0.5–1.5° lower MAE). Single-seed val and test rankings disagree for the two largest synthetic pools;
reported as unresolved.
**Problems:** a background wait again used `pgrep -f` on a pattern contained in its own command line (it only
delayed my notification; Phase 7 itself ran normally).
**Figures:** figures/phase7/phase7_{mae_by_trainset,error_vs_theta,ablations,realism,paired_differences,
test_overlays_best,test_overlays_worst}.png
**Next:** Phase 8 (final figures, tables, README), full test suite.

## 2026-12-12 17:15 — Phase 8: report, final figures, Phase 0 card, compute timeline
**Did:** `python -m src.phase0_env` (new: `outputs/phase0/env.json`, `figures/phase0/phase0_environment_card.png` —
versions, chosen batch sizes/resolutions, per-stage peak VRAM parsed from the logs: ControlNet 12.5 GiB, LoRA
5.9, segmenter 3.4, render 4.0, ViT 3.7 of 23.5 GiB). `python -m src.phase8_report` → 28 figures in
`figures/final/` (final_01 pipeline drawn by the script; panel ⑥ now uses the val-selected synthetic set;
final_14–17 switched to the 8000-render self-check; new final_26 compute timeline = Gantt of every logged job by
device from log creation/modification times, final_27 environment card, final_28 paired differences),
`outputs/phase8/results_tables.md`, `outputs/phase8/compute_timeline.csv` (cuda:0 busy 2.12 h, cuda:1 2.11 h,
CPU 0.10 h; idle 14:33–16:59 shaded). Also: `outputs/phase5/selfcheck_<variant>_by_theta.csv` (numbers behind the
error-law / acceptance figures, written by `--figures-only`), phase4 render grid redrawn with all 8000 renders,
`python -m src.phase6_vit --summary` refreshed. README: results (main table, ablations, paired differences,
self-check, realism, 9 findings, what the test can / cannot show), updated limitations (easier test split,
single-seed val/test disagreement, FID reference = real val+test photos), exact commands; `run_all.sh` extended
(Phase 0, e500, b' and LoRA seeds, phase0 refresh before Phase 8).
**Numbers:** see the Phase 7 entry; `outputs/` is 38 GB (27 GB ControlNet checkpoints).
**Figures:** figures/final/final_01 … final_28; figures/phase8/phase8_compute_timeline.png
**Next:** final pytest run; done.

## 2026-12-13 09:37 — Repository: git + private GitHub remote
**Did:** `.gitignore` += `dataset/`, `*.pt`, `*.safetensors`, `*.ckpt`, `.env` (already had `outputs/`, `__pycache__/`,
`*.pyc`, `.pytest_cache/`). `outputs/` (38 GB) stays local, so the small result tables were copied into the tracked
`results/` folder: `outputs/phase7/*.csv`, `outputs/phase5/selfcheck_*.{csv,json}`, `outputs/phase8/results_tables.md`.
README now points to `results/` and lists `results/` and `dataset/` in its repository tree. `git init -b main`; first
commit = 233 files (152 MB, 129 of them figure PNGs; `.git` 107 MB). Audit of the staged files: nothing under
`dataset/` or `outputs/`, no checkpoints, no `.env`, no images outside `figures/`, no token/key patterns; every file
in src/, tests/, configs/, figures/, data/, results/ is tracked. Remote `origin` = `git@github.com:YAchyuth/droplet-cs441.git`
(SSH; the local key authenticates as YAchyuth). `gh` is not installed, so the empty private repo is created on github.com.
**Next:** push `main` once the private repo exists.

## 2026-12-13 10:09 — Review follow-up, Part A: README wording
**Did:** README wording from the outside review (REVISIONS.md, Part A); text only, plus one table built from saved
predictions. Title: "exact contact angles" → "analytic contact-angle labels". Results lead (A8/A5/A2): median
3.1° (p90 10.5°) angle preservation; **3.84° (95 % CI [3.26, 4.29], seed-0 bootstrap over samples; seed sd 0.23)**
vs 7.80° silhouettes, 1.7° behind all-real; "no real *labels* in ViT training" plus where real data does enter:
ControlNet on 3894 D0 train photos, segmenter on D0 train masks, checkpoint and τ chosen on D0 val labels (5 of the
26 synthetic-only runs peak at step 250, 7 more at 500; the selected set's seeds at 250/500/500; best_step in
results/results_table.csv), and (added, not in the review list) the Phase-3 sampler matched to D0 train
size/position/tilt. Finding 9 (A1): classical U-Net + fit 8.22° test-all / 13.37° primary (CI [7.20, 21.53]),
coverage 86 % test-all, 48/60 primary, 76 % val; val-selected synthetic-only ViT 3.1° / 9.5° better; classical
fails mostly on smooth samples (13.15° vs 5.76° porous) and on porous drops is about as good as the synthetic-only
ViT (5.76° on the 114 it covers vs 5.81° on all 127). A3: ViT crops come from the manual-mask bbox → in "What this
test can and cannot show" and a Limitations bullet. A4 (checked on data/splits/*.csv): session_id == sample_id in
all three splits; 65/66 test ids ≡ 1 mod 10 (1 … 641; the other is 48), no train id ≡ 1 mod 10, val ids spread
over all residues (10 % random, stratified by family); 120 of the 189 kept test frames are n-series → Limitations
bullet; "other samples of the same rig" / "drops it never saw" softened to held-out drops with interleaved ids.
A7: finding 2 notes the ViT trains on the analytic label although steep renders measure 3.7° flatter.
**Deviation (A6):** the suggested "−2.5° filtered vs −3.8° unfiltered" are the overall test-all signed errors of the
seed-0 runs (legend of phase7_error_vs_theta.png), not steep-drop numbers, and no CSV held them. New
`python -m src.phase7_eval --theta-table` → outputs/phase7/signed_error_by_theta.csv (from the saved per-drop test
predictions; no model run, nothing re-scored; a full Phase 7 run writes it too). Label θ ≥ 120° (89 contact
points), mean ± sd over 3 seeds: filtered (c) −5.9 ± 2.2°, unfiltered (b) −7.1 ± 1.1°, size-matched (b′)
−7.8 ± 1.2°. The filtered set is not more biased on steep drops, so "under-representation is a likely
contributor" is not supported and was not written; the README says it does not show up as extra bias and that a
θ-balanced set was not tried. Finding 8 now quotes seed means (−1.5° all-real … −7.0° silhouettes; θ ≥ 120°:
−2.4° … −15.5°) instead of unlabelled seed-0 values; the figure still draws seed 0 and the README says so. All 17
training sets have negative signed error at θ ≥ 120°. Keep rates: 8 % / 54–55 % (finding 3) is the 8000-render
pool, 11 % / 54 % (limitation) the 2000-render pool that (c) comes from; both now say which.
**Tests:** tests/test_review_checks.py (theta_table: bins, seed mean, seed 0, sd).
**Next:** Part B (segmenter-box crops, post-hoc), Part C (split similarity).

## 2026-12-13 10:22 — Review follow-up, Part B: crops from the U-Net box (post hoc, test scored a second time)
**Did:** `python -m src.phase7b_unet_bbox --device cuda:0` (new module + configs/phase7b_unet_bbox.yaml; inference only,
cuda:0, 10:12–10:14). The Phase 5a U-Net (best.pt, hflip TTA) segments the 423 val + test frames that hold label_ok
drops; components follow the mask_fit rule (round(255·p) > 127, ≥ 50 px); each labelled drop takes the component
whose box has IoU ≥ 0.5 with its manual box (used only to attach the label); the ViT crop uses the predicted box
with the real_table rule (centre, side 1.5 × max(w, h), 224²). All 35 Phase 6 checkpoints re-scored unchanged (no
retraining, no reselection; flip TTA). Checks: re-cropping with the manual box reproduces the saved Phase 7
predictions to 5e-6°, and the manual-box MAEs equal results_table.csv (asserted for every run and split).
**Numbers:** coverage val 285/293 (97.3 %), test 60/60, test-all 200/200; median box IoU 0.953 / 0.956; no two
drops share a component. Δ = U-Net − manual on the matched drops (mean over 3 seeds, 95 % bootstrap CI over sample
ids): val-selected (c) −0.02 [−0.11, +0.07] val, −0.05 [−0.19, +0.09] test, −0.02 [−0.12, +0.08] test-all; all-real
−0.04 / −0.07 / 0.00; largest |Δ| 0.20° per training set (geometry-only, val), 0.24° per run (a_geom_s2, val). Every
MAE moves < 0.3° → the bbox concern is small (README says so and quotes the table). Unmatched val drops: sample 164
frames 1–5 (manual box offset sideways from the drop, IoU 0.46–0.47: probably a misregistered manual mask; labels
stay frozen, nothing changed) and the flat drop 432 frames 1/5/6 (the U-Net splits it).
**Label:** post hoc; the test split is scored a second time; no choice depends on it (README section "Robustness:
bounding box from the segmenter", the A3 caveat and the "Test-set touch" limitation say so).
**Figures:** figures/phase7/phase7b_bbox_effect.png, figures/phase7/phase7b_bbox_examples.png
**Outputs:** outputs/phase7b/{matches_val,matches_test,unet_bbox,unet_bbox_runs}.csv, preds/, summary.json;
results/phase7b_unet_bbox.csv (per training set), results/phase7b_unet_bbox_runs.csv (per run).

## 2026-12-13 10:22 — Review follow-up, Part C: split-independence check
**Did:** `python -m src.phase1c_split_similarity --device cuda:0` (new module + configs/phase1c_split_similarity.yaml).
One kept frame per sample → pretrained DINOv2-S/14 + registers (the ViT backbone, not fine-tuned), CLS of the full
448² frame resized to 224² (full frame, not the drop crop: sessions and setups show in the scene). Cosine distance
from every val / test sample to its nearest train sample (reference: train → nearest other train), the |id gap| to
that neighbour, and the share expected by chance if the neighbour were a random train sample.
**Deviation:** the review suggested frame 1 / the first kept frame. 54 of the 65 test samples with a kept frame
have only their delivered frame, and that is frame 3 (64 of 65), so frame 1 compares different backdrops. A first
run with the first-kept-frame rule gave test *farther* from train than val (median 0.191 vs 0.124): an artifact of
that mismatch, discarded. Final rule: the plain full frame 3 in every split (train 501/526, val 53/58, test 65/65
in slot 3, otherwise the nearest plain frame). Test sample 211 has no kept frame → 65 test samples.
**Numbers:** median nearest-train cosine distance test 0.162 vs val 0.164 (difference −0.002, 95 % CI
[−0.043, +0.024], Mann–Whitney p = 0.14; train → other train 0.156). Nearest train sample within 10 ids: test 85 %,
val 81 %, train → other train 79 %; chance 3 %. → No evidence that test sits closer to train than val (no extra
leakage at the embedding level), but neighbouring ids look alike (same substrate, often the same backdrop in the
example pairs): val and test are interleaved with train in the same way and probably both overstate accuracy on a
new session or setup. Independence is not claimed (README limitation updated).
**Figures:** figures/phase1/phase1c_nn_distance.png, figures/phase1/phase1c_nn_examples.png
**Outputs:** outputs/phase1c/split_similarity{,_samples}.csv; results/phase1c_split_similarity{,_samples}.csv.
**Also:** run_all.sh: phase1c after Phase 1, phase7b after Phase 7, results/ refresh at the end;
tests/test_review_checks.py: box IoU, component rule, label matching, crop rule = real_table, nearest neighbour with
self-exclusion, chance share, frame-slot rule.
**Next:** full pytest, commit, push.

## 2026-12-13 10:36 — Review-check figures added to figures/final
**Did:** configs/phase8_report.yaml copies four more figures: figures/phase7/phase7b_bbox_effect.png →
final_29_unet_bbox_effect.png, phase7b_bbox_examples.png → final_30_unet_bbox_examples.png,
figures/phase1/phase1c_nn_distance.png → final_31_split_nn_distance.png, phase1c_nn_examples.png →
final_32_split_nn_examples.png. New timeline rule skips the phase1c_/phase7b_ logs: phase1c_split_similarity.log
would otherwise match `^phase[13]` → cpu (wrong lane, it ran on cuda:0) and stretch the Dec 12 axis into Dec 13;
phase7b matched no rule and was already skipped. Re-ran `python -m src.phase8_report`: 32 final figures; the
other 28, the compute timeline and results_tables.md are byte-identical to the committed versions.
README: the Phase 7b / 1c figure links now point at the figures/final copies (robustness section, interleaved-split
limitation), "More figures" lists final_29–final_32; wording unchanged apart from line wrapping. No number changed.
**Next:** commit, push.

## 2026-12-13 11:12 — README: Geometry subsection
**Did:** README gets a short "Geometry" subsection after the Question paragraph (user's text: θ = arccos(b/R),
sample θ uniformly and set b = R·cos θ, sensitivity Δθ ≈ Δb/(R·sin θ) behind the error-law test) and the figure
figures/final/secant_explorer.png. The figure and docs/secant_explorer.html (the interactive page) come from the
user's commit 46dbacd, pushed to GitHub directly; this copy had not pulled it, so a first local commit that used a
locally rendered screenshot was rejected on push (remote ahead), dropped before it was pushed, and the branch
fast-forwarded to 46dbacd. The figure shows the explorer in its default state (b/R = 0.35 → θ = 69.5°, Δθ = 0.61°
for Δb = 1 % of R). It is not drawn by src.phase8_report (which deletes nothing in figures/final, so a re-run
keeps it). Checked against Phase 3: θ_L ~ U[10°, 170°] (configs/phase3_contours.yaml) and b_side = R_side·cos θ_side
(src/phase3_contours.py), so the sentence matches what the sampler does; the sign convention (b > 0 when the centre
is below the line, θ < 90°) matches CLAUDE.md §3. No number changed.
**Next:** commit, push.

## 2026-12-13 16:00 — README rewritten as a paper-style project page
**Did:** Old README (375 lines) moved unchanged to `docs/FULL_RESULTS.md` (image/link paths adjusted, pointer line added at top). New short `README.md`: title block, links, pipeline figure, abstract, contributions, method (with explorer GIF), main results table, findings, limitations, reproduce, repository, acknowledgments, BibTeX. All numbers copied from the old README; no results, splits, labels or checkpoints changed.
**Problems:** none. Video/PDF links not added yet (not available).
**Next:** add report PDF and video links when they exist.

## 2026-12-13 19:45 — Video link added
**Did:** Added the unlisted YouTube video link (https://youtu.be/f65_niIbdOM) to the README badges. Page opens without sign-in; YouTube was still processing it at 19:39.
**Next:** report PDF link once exported.
