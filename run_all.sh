#!/usr/bin/env bash
# Runs the whole pipeline from the repository root, with the settings used for the reported results.
#
#   real photos ─► splits, labels ─► ControlNet (+ LoRA) ─┐
#   analytic contours ────────────────────────────────────┼─► renders ─► self-check ─► ViT ─► evaluation ─► report
#   masks ─► U-Net segmenter ─────────────────────────────┘        (the segmenter is used by the self-check)
#
# Uses two GPUs for rendering. With one GPU, set GPU1=cuda:0.
set -euo pipefail
export PYTHONNOUSERSITE=1
PY=${PY:-python}
GPU0=${GPU0:-cuda:0}
GPU1=${GPU1:-cuda:1}
CPU1="env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"   # one thread per worker process
LOG=outputs/logs
mkdir -p $LOG
run() { local name=$1; shift; "$@" 2>&1 | tee "$LOG/$name.log"; }      # run NAME COMMAND...

# Data: splits, angle labels, split check
run splits $PY -m src.make_splits
run labels $CPU1 $PY -m src.label_real_drops
run split_similarity $PY -m src.split_similarity --device $GPU0

# Generator: ControlNet on real training pairs, then a UNet LoRA for the ablation
run pairs $CPU1 $PY -m src.train_controlnet pairs
run controlnet_train $PY -m src.train_controlnet train
run lora_train $PY -m src.train_lora

# Analytic contours, conditions, masks and silhouettes
run contours $CPU1 $PY -m src.make_contours

# Segmenter used by the self-check, and its angle noise on validation photos
run segmenter $PY -m src.train_segmenter --stage all

# Renders, two shards at a time
render() {  # render VARIANT START STOP
  run "render_$1_$2_$3_s0" $PY -m src.render_drops --variant "$1" --start "$2" --stop "$3" --shard 0 --nshards 2 --device $GPU0 &
  local a=$!
  run "render_$1_$2_$3_s1" $PY -m src.render_drops --variant "$1" --start "$2" --stop "$3" --shard 1 --nshards 2 --device $GPU1 &
  local b=$!
  wait $a && wait $b
}
render cn 0 2000
render cn_lora 0 2000
render cn 2000 8000
for v in cn cn_lora; do $PY -m src.render_drops --variant $v --figures; done

# Self-check: measure the angle in every render and write the training sets
run self_check_cn $CPU1 $PY -m src.self_check --variant cn --device $GPU0 --limit 2000
run self_check_cn_lora $CPU1 $PY -m src.self_check --variant cn_lora --device $GPU0 --limit 2000
run self_check_cn_8k $CPU1 $PY -m src.self_check --variant cn --tag 8k --device $GPU0

# Regressors, same settings for every training set; checkpoints are chosen on real validation drops
vit() { local name=$1; shift; run "regressor_$name" $PY -m src.train_regressor --device $GPU0 --name "$name" "$@"; }
$PY -m src.train_regressor --crops-figure
vit a_geom   --train set:geom_only
vit b_unfilt --train set:unfiltered_cn
for t in 3 5 8; do vit c_filt_t$t --train set:filtered_cn_t$t; done
vit e_real   --train real:train

# τ is the threshold whose run has the lowest validation error; NT is the size of that training set
TAU=$($PY -c 'import json; print(min((json.load(open(f"outputs/regressor/c_filt_t{t}/result.json"))["best_val_mae"], t) for t in (3, 5, 8))[1])')
NT=$($PY -c "import json; print(json.load(open('outputs/regressor/c_filt_t$TAU/result.json'))['n_train'])")
echo "$TAU" > outputs/regressor/selected_tau.txt

vit d_filt_real500   --train set:filtered_cn_t$TAU --train real:train:500
vit b_unfilt_matched --train set:unfiltered_cn:$NT
vit e_real500        --train real:train:500
for s in 1 2; do                                                       # more training seeds
  vit a_geom_s$s           --seed $s --train set:geom_only
  vit b_unfilt_s$s         --seed $s --train set:unfiltered_cn
  vit c_filt_t${TAU}_s$s   --seed $s --train set:filtered_cn_t$TAU
  vit d_filt_real500_s$s   --seed $s --train set:filtered_cn_t$TAU --train real:train:500
  vit e_real_s$s           --seed $s --train real:train
  vit e_real500_s$s        --seed $s --train real:train:500
  vit b_unfilt_matched_s$s --seed $s --train set:unfiltered_cn:$NT
done
for s in 0 1 2; do                                                     # LoRA ablation, three seeds
  sfx=$([ $s = 0 ] && echo "" || echo "_s$s")
  vit bl_unfilt$sfx --seed $s --train set:unfiltered_cn_lora
  vit bl_filt$sfx   --seed $s --train set:filtered_cn_lora_t$TAU
done
for n in 500 1000 2000; do vit n$n --train set:filtered_cn_8k_t$TAU:$n; done   # size ablation, 8,000-render pool
vit n_all      --train set:filtered_cn_8k_t$TAU
vit unfilt_all --train set:unfiltered_cn_8k
vit a_geom_all --train set:geom_only_8k
$PY -m src.train_regressor --summary

# Evaluation, bounding-box check, report
run evaluate_all $PY -m src.evaluate --device $GPU0
run bbox_check $PY -m src.bbox_check --device $GPU0
$PY -m src.environment_card
$PY -m src.make_report

# Copies of the small tables for the repository (split_similarity and bbox_check write their own)
mkdir -p results
cp outputs/evaluation/*.csv outputs/self_check/selfcheck_*.csv outputs/self_check/selfcheck_*.json outputs/report/results_tables.md results/
$PY -m pytest -q
