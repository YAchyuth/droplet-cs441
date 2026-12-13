# CLAUDE.md — Droplet Generator → Synthetic Contact-Angle Dataset → ViT Regressor

Read this file at the start of every session. Keep `WORKLOG.md` (append-only) up to date after every stage.

## 1. Goal (one paragraph)

1. Fine-tune an image generator on real **water-droplet** images so it can render realistic droplets **from a given boundary (contour)**.
2. Build droplet contours with **exactly known contact angles** from the math in Section 3, and render them with the generator.
3. Check each generated image (re-measure the angle). Keep only images whose angle still matches.
4. Train a **ViT** that takes the RGB droplet image and outputs **(θ_L, θ_R)**.
5. Test on **real** droplet images with independently measured angles.

Research question for the course (CS 441): *does conditional diffusion preserve measurable geometry well enough that synthetic images with analytic labels can train a real-world angle estimator?*

Deadline: **Dec 13, 2026**. Favor a small end-to-end result over a big unfinished one.

## 2. Datasets (USER FILLS THIS IN — do not guess paths)

| Role | Name | Path | Has images | Has masks/contours | Has angle labels | Notes |
|---|---|---|---|---|---|---|
| Generator training | `TODO` | `TODO` | yes | `TODO` | no need | water droplets only |
| FID reference (real) | `TODO` | `TODO` | yes | optional | optional | |
| ViT validation (real) | `TODO` | `TODO` | yes | optional | yes | |
| ViT test (real, held out) | `TODO` | `TODO` | yes | optional | yes | never used in any training |
| Hardest test (own data) | mortar / porous drops | `TODO` | yes | `TODO` | `TODO` | label source must be independent of mask fitting |

Rules:
- Before Phase 1, write `data/DATASETS.md` with: image count, resolution, label source, license, train/val/test split. Ask the user if any cell above is still `TODO`.
- **Never** train on the test set. Split by source/session, not by random image, to avoid leakage.
- If a dataset has no masks, get contours with SAM (or the best available segmenter), save overlays, and have the user spot-check 20 images.
- Record whether each angle label is **instrument-measured** or **fitted from a mask**. Mask-fitted labels make the final test circular. Flag this in the results.

## 3. Math (source of truth for all labels)

**Secant-circle model.** A droplet is the part of a circle of radius `R` above the substrate line. Let `b` be the signed distance from the circle center to the substrate line (positive when the center is below the line).

```
            ___---___
         .-'         '-.
        /               \
       |        O        |       O = circle center, radius R
  ─────┴────────┼────────┴─────  substrate line
     θ_L        b        θ_R

        cos θ = b / R     →     θ = arccos(b / R)
```

- Contact points are at `x = ± sqrt(R² − b²)` from the center's x.
- θ in (0°, 180°). θ < 90° when the center is below the line (b > 0), θ > 90° when above (b < 0).
- **Asymmetric drop (tilted plate):** two circular arcs sharing the two contact points, one per side, with independent θ_L and θ_R. Build each arc from its own (R_side, b_side) so both pass through the same contact points, then join at the apex.
- **Other profiles (ellipse, parabola):** use local tangent angle at the contact point. Curvature error law to test (hypothesis, not proven): `Δθ ≈ κ_c · Δb / sin θ`. Error is largest near 0° and 180°.
- Every function that computes θ gets a unit test against the closed form. Include edge cases: θ = 10°, 90°, 170°.

## 4. Pipeline and phases

```
real droplet images ─► [P2 generator fine-tune] ─┐
                                                 ├─► [P4 render] ─► [P5 self-check] ─► certified synthetic set ─► [P6 ViT] ─► [P7 real test]
analytic contours (θ_L, θ_R) ─► [P3 conditioning]┘
```

### Phase 0 — Setup
- Python env, pinned `requirements.txt`, fixed seeds, `figures/`, `data/`, `outputs/`, `tests/`.
- Check GPU, VRAM, disk. Record in `WORKLOG.md`. Choose batch sizes and resolution (start at 512×512, or 256×256 if VRAM is tight).

### Phase 1 — Data audit
- Fill `data/DATASETS.md`. Make splits (Section 2 rules).
- Figures: grid of 16 random images per dataset, histogram of image sizes, histogram of angles (if labels exist).

### Phase 2 — Droplet generator (boundary-conditioned)
Plain fine-tuning cannot take a boundary. Use **Stable Diffusion + ControlNet**.
- Conditioning image = droplet contour/edge map (and optionally filled mask + substrate line), extracted from the real training images.
- Train in this order, stopping at the first that looks good enough:
  1. ControlNet only, on top of a frozen SD base.
  2. Add LoRA on the UNet for the water-droplet look.
- Prompts: short and fixed, e.g. `"photo of a water droplet on a surface, side view"`. Keep prompt variation small.
- Hold out 5% of real images. Every 500 steps, render the held-out contours and save side-by-side figures (condition | generated | real).
- Fallback if time is short: use a pretrained ControlNet (canny or seg) with LoRA only, and say so in the report.

### Phase 3 — Analytic contours with known angles
- Sample θ_L, θ_R uniformly in [10°, 170°] (also include a symmetric-only subset θ_L = θ_R). Sample drop size, position, and substrate-line height to match the real data.
- Render conditioning images in the **same format** used in Phase 2 training (same line width, same canvas, same crop). Mismatch here is the most likely silent failure.
- Save `contours.parquet`: id, θ_L, θ_R, R, b, contact points, conditioning image path.
- Figures: 25 sample contours with the angle drawn on each.

### Phase 4 — Render synthetic images
- Run the generator on the Phase 3 conditioning images. Fixed seeds. Save images next to their labels.
- Target size: start with ~2k images, scale up only if time allows.

### Phase 5 — Geometric self-check (label filter)
- Segment each generated drop, extract the contour, refit the secant-circle model, recompute θ_L and θ_R.
- Compute `Δθ = θ_measured − θ_label` per side. Reject images with `|Δθ|` above a threshold (try 3°, 5°, 8°).
- Figures: Δθ histogram, Δθ vs θ (check the `1/sin θ` trend), examples of the best and worst renders with the contour overlaid.
- Output three sets: **geometry-only** (Phase 3 shapes rendered as plain masks/silhouettes with no diffusion), **unfiltered diffusion**, **filtered diffusion**.

### Phase 6 — ViT angle regressor
- Backbone: pretrained ViT (DINOv2-small/base or ViT-B/16). Head: 2 outputs (θ_L, θ_R). Normalize targets to [0, 1] by dividing by 180°.
- Loss: L1 or smooth L1.
- Augmentation: color jitter, blur, small crop. **Horizontal flip must swap θ_L and θ_R.** No rotation (it changes the angle relative to the substrate).
- Train four models with identical settings: (a) geometry-only, (b) unfiltered diffusion, (c) filtered diffusion, (d) filtered diffusion + small amount of real data (optional).
- Save checkpoints, loss curves, and per-angle error.

### Phase 7 — Evaluation
- Real validation set: pick threshold/model with it. Real test set: report once.
- Metrics: MAE for θ_L, θ_R, and mean; error vs θ plot; FID/KID between filtered synthetic and real sets.
- Ablations: filter threshold, number of synthetic images, with/without LoRA.
- Report on the own-data mortar/porous set separately.
- Check circularity (Section 2) and say what the test can and cannot show.

### Phase 8 — Report and repo
- Final figures into `figures/final/`. Short `README.md` with results table, honest limitations, and exact commands to reproduce.

## 5. Illustration rules (apply everywhere)

- Every module starts with a docstring containing an **ASCII sketch** of the geometry or data flow it handles (circle, baseline, `b`, `R`, `θ`, contact points).
- Every stage saves at least one **debug figure** to `figures/<phase>/`, named `<phase>_<what>_<id>.png`.
- Figures must have axis labels, units (degrees), and titles. Overlay contours and angles on images wherever possible.
- Never report a number without a figure or table in `outputs/` that backs it.

## 6. Working rules

- Work phase by phase. After each phase: run its tests, save its figures, append to `WORKLOG.md` (date, what was done, numbers, problems, next step). Never edit old log entries.
- Ask the user before: downloading large files, deleting anything, or changing the dataset split.
- Do not invent datasets, paths, or results. If something is missing, write it in `WORKLOG.md` under **Blocked** and ask.
- Keep scripts runnable from the repo root with a single command each (`python -m src.phaseN_...`) and config in `configs/*.yaml`.
- Prefer small, fast runs first (100 images, 200 steps) to catch bugs before long jobs.

## 7. Time-boxed plan (adjust to the real deadline)

| Block | Work |
|---|---|
| 1 | Phases 0–1, Phase 3 (math + tests) in parallel with Phase 2 start |
| 2 | Phase 2 training and sanity renders |
| 3 | Phases 4–5 |
| 4 | Phase 6 |
| 5 | Phases 7–8 |

## 8. Risks

| Risk | Mitigation |
|---|---|
| Generated drop ignores the contour | Stronger conditioning scale, more ControlNet steps, check condition format match |
| Diffusion adds no value over plain renders | Keep the geometry-only baseline; report honestly |
| Real labels are mask-derived (circular test) | Use instrument-measured labels for the headline result |
| Small real test set | Report confidence intervals; do not over-claim |
| Domain gap synthetic → real | Add small real fine-tune (model d); try stronger augmentation |
| Time runs out | Ship Phases 0–6 on a smaller scale; keep the report short and honest |
