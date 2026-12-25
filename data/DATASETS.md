# Data card

All real data in this project is D0: our own side-view photos of sessile drops with hand-drawn silhouette masks. The photos
and masks are private. This repository contains only the split lists and the fitted angle labels. Do not redistribute the
photos.

## Use in this project

| Use | Data | Size | Labels |
|---|---|---|---|
| Generator and segmenter training | D0 train, `data/splits/d0_train.csv` | 3,894 frames, 526 samples | masks |
| FID and KID reference | D0 validation and test | 424 + 189 frames | none needed |
| Model and threshold selection | D0 validation, drops with `label_ok` | 293 drops, 262 frames, 48 samples | fitted from masks |
| Test, primary | D0 test, `label_ok` drops in the original `test/` folder | 60 drops, 57 samples | fitted from masks |
| Test, all | D0 test, all `label_ok` drops | 200 drops, 58 samples | fitted from masks |
| Test, porous surfaces | D0 test samples tagged porous in `data/labels/test_substrate_tags.csv` | 127 drops, 19 samples | fitted from masks |

The test set is never used for training.

## Content

- 4,655 frames (4,589 in `train/`, 66 in `test/`), 448 × 448 RGB JPEG. The masks are 448 × 448 grayscale JPEG, thresholded
  at 127.
- 650 sample ids. A file is named `<sample>_<frame>`, where frames 1 to 6 show the same drop in front of six different
  backdrops, or `<sample>_<frame>n_<L|R>` for the left and right crops of a wider frame (ids 521 to 650, mostly concrete
  and mortar). Frames of one sample share the drop, so the splits are by sample id.
- 7,309 drops, of which 7,161 are in kept frames. Kept frames show one drop (2,846), two (851), three (647), four (143) or
  five (20).
- Drops with `label_ok` have a median bounding box of 133 × 58 px. The median substrate tilt is 1.0°.
- Substrates are concrete, mortar, metal, glass, plastic, wood, textile and foam. Backdrops are blurred colourful prints or
  screens. The drops are transparent and lit from the front, so these are not shadowgraphs. A few drops are coloured liquids
  (for example 429_3).

## Splits

The splits were frozen on 2026-10-27. `python -m src.make_splits` writes the lists and `data/splits/SHA256SUMS`.

| Split | Samples | Frames kept | Frames excluded | Drops in kept frames | `label_ok` drops | `label_ok` samples |
|---|---:|---:|---:|---:|---:|---:|
| train | 526 | 3,894 | 126 | 6,182 | 3,474 | 480 |
| validation | 58 | 424 | 20 | 634 | 293 | 48 |
| test | 66 (65 with kept frames) | 189 | 2 | 345 | 200 (60 in the original `test/` folder) | 58 (57) |

- **Test** is every sample id with an image in the original `test/` folder, with all frames of those ids. Validation is 10%
  of the other ids, stratified by file-name family, with seed 0. Training is the rest.
- **Leakage.** Eleven sample ids (48, 521, 541, 551, 561, 571, 581, 591, 601, 611, 631) have frames in both original folders.
  Their 125 training-folder frames are assigned to test, so no test drop is ever trained on.
- **Excluded frames (148).** 80 have a mask that belongs to another drop position (frame IoU below 0.90 against the sample's
  majority mask), 66 belong to groups of byte-identical images, so their masks cannot be trusted, and 2 were excluded by
  inspection (`train/48_1`, `test/211_3`).

## Angle labels

`python -m src.label_real_drops` writes `data/labels/real_drops.csv` with the method in `src/measure/mask_fit.py` and the
settings in `configs/data.yaml`:

1. Take the sub-pixel mask contour.
2. Fit the baseline to its longest straight run (tilt up to ±15°).
3. Fit a circle to the lowest 50% of each side and compute θ = arccos(b/R).

A side is invalid if its arc touches the image border (1,820 sides) or the circle misses the baseline (14 sides). It is
stable if halving the fitting window changes θ by at most 4° and the RMS residual is at most 1 px. `label_ok` means both
sides are valid and stable and the frame is not excluded.

- Valid sides: 12,760 of 14,618 (87.3%). Stable sides: 10,478 (82.1% of the valid ones). `label_ok` drops: 3,967.
- θ over `label_ok` drops, both sides: median 81.3°, 5th percentile 34.2°, 95th percentile 149.5°. The medians are 81.1° for
  train, 75.5° for validation and 85.0° for test. The median |θ_L − θ_R| is 2.3°.
- On synthetic caps the method is within 0.02° at θ = 10°, 0.03° at 90° and 0.3° at 170°, and within 1° from 30° to 150° with
  tilt.

### What the labels can and cannot show

No instrument-measured (goniometer) angles exist for these photos. Every real label is fitted from a hand-drawn mask, so a
test error measures agreement with mask-fitted angles. The self-check measures the renders with the same family of fits and a
segmenter trained on the same masks. An error shared by the masks and the fit, such as the placement of contact points or the
flattening of large drops by gravity, would not be visible. The porous test set uses the same labels, so it tests a change of
surface and not an independent label source.

## Porous and smooth surfaces

Each test sample was tagged from one frame (`figures/data/test_porous_sheet_{1,2,3}.png`). Porous means concrete, mortar or
another porous mineral. Smooth is everything else. There are 19 porous and 47 smooth samples, and 14 tags are marked uncertain
in the `note` column, mainly fine-grained grey blocks (11, 21, 31, 48, 51), foams and boards. Porous surfaces also occur in the
training split.

## Known issues

- Most samples in the original `test/` folder have a single frame, so their masks could not be compared across frames. All
  191 test frames were inspected, and 2 were excluded.
- The masks are lossy JPEGs. The contour at gray level 127 is used as the boundary throughout.
