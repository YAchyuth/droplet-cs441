#!/usr/bin/env bash
# Reproduce the whole pipeline from the repo root (2× RTX 4090; ≈ 2.5 h wall clock). Exactly the commands that
# produced the reported results (the original run interleaved them over the two GPUs; see WORKLOG.md).
#
#   real D0 ─► P1 splits/labels ─► P2 ControlNet (+LoRA) ─┐
#   analytic contours ─► P3 ────────────────────────────────┼─► P4 render ─► P5 self-check ─► P6 ViT ─► P7 eval ─► P8 report
#   D0 masks ─► P5a U-Net segmenter ───────────────────────────────────────────┘
#
# Every python call uses the project env with the user site disabled (it shadows conda on this machine).
set -euo pipefail
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
PY=${PY:-/home/aky3/miniconda3/envs/cs441final/bin/python}
CPU1="env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"   # for multiprocessing pools
mkdir -p outputs/logs

# Phase 0 — environment card (re-run at the end to fill in the measured per-stage peak VRAM)
$PY -m src.phase0_env

# Phase 1 — splits (inherited sample-level freeze) + mask-fitted real labels + audit figures + DATASETS.md
$PY -m src.phase1_splits --config configs/phase1_data.yaml
$CPU1 $PY -m src.phase1_audit --config configs/phase1_data.yaml
# review check: nearest-train distance of every val / test sample (pretrained DINOv2, full frame 3; no choice uses it)
$PY -m src.phase1c_split_similarity --config configs/phase1c_split_similarity.yaml --device cuda:0

# Phase 2 — ControlNet on D0 train pairs, then UNet LoRA with the ControlNet frozen (ablation generator)
$CPU1 $PY -m src.phase2_controlnet pairs --config configs/phase2_controlnet.yaml
$PY -m src.phase2_controlnet train --config configs/phase2_controlnet.yaml          # cuda:0, 23 min
$PY -m src.phase2_lora --config configs/phase2_lora.yaml                            # cuda:1, 12 min

# Phase 3 — 8000 analytic contours with exact θ_L, θ_R (+ conditions, masks, silhouettes)
$CPU1 $PY -m src.phase3_contours --config configs/phase3_contours.yaml

# Phase 5a — U-Net segmenter (the self-check's eye) + its angle-noise study on D0 val
$PY -m src.phase5_segmenter --config configs/phase5_segmenter.yaml --stage all

# Phase 4 — renders (two shards = two GPUs)
$PY -m src.phase4_render --variant cn --start 0 --stop 2000 --shard 0 --nshards 2 --device cuda:0 &
$PY -m src.phase4_render --variant cn --start 0 --stop 2000 --shard 1 --nshards 2 --device cuda:1 &
wait
$PY -m src.phase4_render --variant cn_lora --start 0 --stop 2000 --shard 0 --nshards 2 --device cuda:0 &
$PY -m src.phase4_render --variant cn_lora --start 0 --stop 2000 --shard 1 --nshards 2 --device cuda:1 &
wait
$PY -m src.phase4_render --variant cn --start 2000 --stop 8000 --shard 0 --nshards 2 --device cuda:0 &
$PY -m src.phase4_render --variant cn --start 2000 --stop 8000 --shard 1 --nshards 2 --device cuda:1 &
wait
# (optional speed-up used in the original run: a free GPU can walk a shard from its end with --reverse;
#  seeds depend only on the contour id, so the images are the same)
for v in cn cn_lora; do $PY -m src.phase4_render --variant $v --figures; done

# Phase 5 — geometric self-check (Δθ filter) → training sets in outputs/phase5/sets/
$CPU1 $PY -m src.phase5_selfcheck --variant cn --device cuda:0 --limit 2000         # 2000-contour sets
$CPU1 $PY -m src.phase5_selfcheck --variant cn_lora --device cuda:0 --limit 2000
$CPU1 $PY -m src.phase5_selfcheck --variant cn --tag 8k --device cuda:0             # all 8000 → *_8k sets

# Phase 6 — ViT regressors, identical settings (configs/phase6_vit.yaml); checkpoint picked on D0 val
v6() { $PY -m src.phase6_vit --device cuda:0 "$@"; }
$PY -m src.phase6_vit --crops-figure
v6 --name a_geom   --train set:geom_only
v6 --name b_unfilt --train set:unfiltered_cn
for t in 3 5 8; do v6 --name c_filt_t$t --train set:filtered_cn_t$t; done
v6 --name e_real   --train real:train
# τ* = the threshold whose (c) run has the lowest D0-val MAE (seed 0); n_train of that set for the matched control
TAU=$($PY -c 'import json; print(min((json.load(open(f"outputs/phase6/c_filt_t{t}/result.json"))["best_val_mae"], t) for t in (3, 5, 8))[1])')
NT=$($PY -c "import json; print(json.load(open('outputs/phase6/c_filt_t$TAU/result.json'))['n_train'])")
echo "$TAU" > outputs/phase6/selected_tau.txt
v6 --name d_filt_real500   --train set:filtered_cn_t$TAU --train real:train:500
v6 --name b_unfilt_matched --train set:unfiltered_cn:$NT
v6 --name e_real500 --train real:train:500                                        # control for (d): its 500 real drops alone
for s in 1 2; do                                                                     # training-seed repeats
  v6 --name a_geom_s$s   --seed $s --train set:geom_only
  v6 --name b_unfilt_s$s --seed $s --train set:unfiltered_cn
  v6 --name c_filt_t${TAU}_s$s --seed $s --train set:filtered_cn_t$TAU
  v6 --name d_filt_real500_s$s --seed $s --train set:filtered_cn_t$TAU --train real:train:500
  v6 --name e_real_s$s   --seed $s --train real:train
  v6 --name e_real500_s$s --seed $s --train real:train:500
  v6 --name b_unfilt_matched_s$s --seed $s --train set:unfiltered_cn:$NT
done
for s in 0 1 2; do                                                                   # LoRA ablation (3 seeds)
  sfx=$([ $s = 0 ] && echo "" || echo "_s$s")
  v6 --name bl_unfilt$sfx --seed $s --train set:unfiltered_cn_lora
  v6 --name bl_filt$sfx   --seed $s --train set:filtered_cn_lora_t$TAU
done
for n in 500 1000 2000; do v6 --name n$n --train set:filtered_cn_8k_t$TAU:$n; done   # size ablation (8k pool)
v6 --name n_all      --train set:filtered_cn_8k_t$TAU
v6 --name unfilt_all --train set:unfiltered_cn_8k
v6 --name a_geom_all --train set:geom_only_8k
$PY -m src.phase6_vit --summary

# Phase 7 — evaluation on real D0 val/test (test reported once), FID/KID, ablations; Phase 8 — final figures + tables
$PY -m src.phase7_eval --config configs/phase7_eval.yaml --device cuda:0   # also writes signed_error_by_theta.csv
# review check, post hoc (test scored a second time, no choice depends on it): crops from the U-Net box
$PY -m src.phase7b_unet_bbox --config configs/phase7b_unet_bbox.yaml --device cuda:0
$PY -m src.phase0_env                                                     # refresh the VRAM budget panel
$PY -m src.phase8_report --config configs/phase8_report.yaml
# results/ = tracked copies of the small tables (outputs/ is git-ignored; phase1c and phase7b copy their own)
mkdir -p results
cp outputs/phase7/*.csv outputs/phase5/selfcheck_*.csv outputs/phase5/selfcheck_*.json outputs/phase8/results_tables.md results/
$PY -m pytest -q
