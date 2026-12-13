# DATASETS.md — real data used in this project (Phase 1)

All real data is **D0**: the user's own side-view photos of sessile drops with hand-drawn silhouette masks
(`dataset/`, a copy of `/home/aky3/ViT/Droplet/dataset`). No other dataset was available, so every role in
CLAUDE.md §2 maps to a disjoint subset of D0 (decided autonomously on 2026-12-12; the user asked for no stops).

## 1. Role table (CLAUDE.md §2, filled)

| Role | Name | Path | Has images | Has masks/contours | Has angle labels | Notes |
|---|---|---|---|---|---|---|
| Generator training | D0 train | `data/splits/d0_train.csv` → `dataset/` | yes (3894 frames) | yes (silhouettes) | no need | 526 samples; mostly water, a few coloured liquids (e.g. 429_3) |
| FID reference (real) | D0 val + D0 test | `data/splits/d0_{val,test}.csv` | yes (424 + 189 frames) | yes | yes (mask_fit) | never used to train the generator |
| ViT validation (real) | D0 val, `label_ok` drops | `data/labels/real_drops.csv` (`split == val`) | yes | yes | yes, **mask_fit** | 293 drops / 262 frames / 48 samples; model + threshold selection only |
| ViT test (real, held out) | D0 test, `label_ok` drops | `data/labels/real_drops.csv` (`split == test`) | yes | yes | yes, **mask_fit** | primary: drops in the 66 delivered `test/` frames (`in_delivered_test`): **60 drops / 57 samples**; secondary: all 189 test frames: 200 drops / 58 samples. Never used in any training |
| Hardest test (own data) | D0 test, porous-tagged | `data/labels/test_substrate_tags.csv` | yes | yes | yes, **mask_fit** | 19 porous (concrete/mortar) samples: 127 label_ok drops (17 in delivered frames). Label source is the same mask fit — not independent (see §4) |

## 2. Content

- **4655 frames** (delivered: `train/` 4589, `test/` 66), all **448 × 448 RGB JPEG**; masks are 448 × 448
  **JPEG** grayscale (lossy → thresholded at 127; the sub-pixel contour is the 127 iso-line).
- **650 sample ids.** File name `<sample>_<frame>` (frame 1–6 = the *same drop* photographed in front of 6
  different backdrop displays) or `<sample>_<frame>n_<L|R>` (L/R crops of a wider frame, ids 521–650, mostly
  concrete/mortar). Frames of one sample share the drop geometry → **splits are by sample id**.
- Drops per kept frame: 1 drop 2846, 2 drops 851, 3 drops 647, 4 drops 143, 5 drops 20 → labels are **per drop**.
- 7309 drops in all frames (7161 in kept frames). Label_ok drops: bounding box width median 133 px,
  height median 58 px (at 448²). Substrate tilt |α| median 1.0°.
- Substrates: concrete/mortar, metal, glass, plastic plates, wood, textiles, foams; backdrops are blurred
  colourful prints/screens. Front-lit, transparent drops refracting the backdrop (not shadowgraphs).
- **License:** the user's own data (private; no public license). Do not redistribute.

## 3. Splits (frozen, `data/splits/`, SHA-256 in `SHA256SUMS`)

Inherited unchanged from the user-approved freeze of 2026-10-27 (`/home/aky3/droplet`), paths rewritten to
`dataset/` by `python -m src.phase1_splits`.

| split | samples | frames kept | frames excluded | drops (kept frames) | label_ok drops | label_ok samples |
|---|---|---|---|---|---|---|
| train | 526 | 3894 | 126 | 6182 | 3474 | 480 |
| val | 58 | 424 | 20 | 634 | 293 | 48 |
| test | 66 assigned (65 with kept frames) | 189 | 2 | 345 | 200 (60 in delivered `test/` frames) | 58 (57) |

- **test** = every sample id with an image in the delivered `test/` folder (66 ids), *with all their frames*.
- **val** = 10 % of the remaining sample ids, stratified by family (plain / n-series), seed 0. **train** = rest.
- **Leakage in the delivered folders, and how it is handled:** 11 sample ids (48, 521, 541, 551, 561, 571, 581,
  591, 601, 611, 631) have frames in both delivered folders (same physical drops, other backdrops/crops).
  All 125 train-folder frames of these ids are assigned to **test**, so nothing of a test drop is ever trained on.
- **Exclusions (148 frames, never used anywhere):** 80 `mask_misaligned` (frame IoU vs the sample's majority
  mask < 0.90 — the mask belongs to another drop position), 66 `duplicate_image` (every member of a
  byte-identical image group: the image/mask pairing cannot be trusted), 2 manual (`train/48_1` mask tail along
  the substrate; `test/211_3` mask shifted off the drop).
- Kept frames by family: train 3030 plain / 864 n; val 328 / 96; test 69 / 120.

## 4. Angle labels (`data/labels/real_drops.csv`, `gt_source = mask_fit`)

- Produced by `python -m src.phase1_audit` with the instrument in `src/measure/mask_fit.py`
  (settings: `configs/phase1_data.yaml → mask_fit`): sub-pixel mask contour → baseline (longest straight run,
  tilt ±15°) → per side, a **local circle** on the lowest 50 % of the side arc → θ = arccos(b / R).
  A side is invalid if its arc touches the image border (1820 sides) or the circle misses the baseline (14);
  confident if |θ − θ(half window)| ≤ 4° and RMS ≤ 1 px. **label_ok** = both sides valid + confident and frame
  not excluded.
- Valid sides 12760 / 14618 (87.3 %), confident 10478 (82.1 % of valid). label_ok drops: 3967.
- θ of label_ok drops (both sides pooled): **median 81.3°, p5 34.2°, p95 149.5°**
  (train 81.1°, val 75.5°, test 85.0°). |θ_L − θ_R| median 2.3°.
- Instrument check on synthetic anti-aliased caps (tests/test_angle_edge_cases.py, test_mask_fit.py):
  error +0.00/+0.02° at θ = 10° (13 px tall), ±0.03° at 90°, −0.3° at 170°; ≤ 1° over 30–150° with tilt.
- Regression: identical to the 2026-10-27 run (7309 / 7309 drops matched, max |Δθ| = 3e-14°).

### ⚠ Label source and circularity (CLAUDE.md §2)

- **No instrument-measured (goniometer) angles exist for D0.** Every real label is **fitted from a manual mask**.
  The final real-test MAE therefore measures agreement with *mask-fit angles*, not with true contact angles.
- The Phase 5 self-check measures generated images with the same fitting code (its side-circle variant with
  the analytic substrate line given, on segmenter masks — chosen in Phase 5a because re-fitting the baseline
  on segmenter masks is too noisy), and the segmenter is trained on the same kind of masks → the filter and
  the test labels share one family of instruments and one annotation style.
  What the test **can** show: whether a model trained only on synthetic images reproduces the mask-fit
  geometry of real drops. What it **cannot** show: absolute accuracy vs a goniometer, or bias common to the
  mask annotation and the fitter (e.g. the annotators' contact-point placement, gravity-flattened drops).
- The "hardest test" (porous) set uses the same mask-fit labels, so it is equally circular; its value is the
  substrate shift (rough, pinned contact lines), not an independent label source.

## 5. Hardest test: porous / mortar samples (`data/labels/test_substrate_tags.csv`)

Tagged by eye from `figures/phase1/phase1_test_porous_sheet_{1,2,3}.png` (one delivered frame per test
sample): **porous** = concrete / mortar / cementitious / porous mineral; **smooth** = everything else
(metal, glass, plastic, painted, wood, textile, foam). 19 porous / 47 smooth samples; 14 tags are marked
*uncertain* in the `note` column (mainly fine-grained grey blocks 11/21/31/48/51 and foams/boards).
Porous substrates also occur in D0 train, so the generator has seen porous *scenes*, just never these samples.

## 6. Known issues

- A few drops are coloured liquids (yellow/orange, e.g. 429_3), not water. Kept (no reliable filter).
- Single-frame test samples (most delivered `test/` frames) could not be checked for misaligned masks by frame
  consistency; all 191 test frames were hand-reviewed on 2026-10-27 (2 excluded).
- Masks are lossy JPEGs; the 127 iso-line is used as the silhouette boundary everywhere.
