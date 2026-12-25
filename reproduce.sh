#!/usr/bin/env bash
# From the official files to the submitted predictions. Run from the repository root.
# Needs data/train.json, data/testp2.json (links in README.md) and one 16 GB NVIDIA GPU.
# Training takes about 20 hours on an RTX 5060 Ti. Each step can also be run alone.
set -euo pipefail
PY=${PY:-python}
T=data/testp2.json
mkdir -p experiments/logs results models

# 1. Models, at the exact revisions we used
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir models/Qwen3.5-4B

# 2. Clean the training set (reads only data/train.json) and measure the surface features on it
$PY src/prepare_data.py
$PY src/exp_surface.py --stats --out results/surface_stats

# 3. Train the submitted detector on all 57,468 usable texts
A=results/A_qwen3.5-4b_all
COMMON="--bf16-frozen --fold 0 --train-all --val-groups 5000 --max-len 1536 --batch 4 --accum 4 --dist-weight 0"
USE_HUB_KERNELS=NO $PY src/train_clf.py --model models/Qwen3.5-4B $COMMON --seed 43 --out $A 2>&1 | tee experiments/logs/A_qwen3.5-4b_all.log

# 4. Reload check on the fold-0 rows, then the test file (each text on its own)
for K in "" "--test $T"; do
  USE_HUB_KERNELS=NO $PY src/predict_windows.py --run $A --k 1 $K
done

# 5. Mix in the surface-feature model (weight 0.2)
# The scores printed here are on texts the detectors were trained on: they are NOT validation scores.
O=results/final
$PY src/exp_surface.py --weight 0.2 --runs ${A}_win_k1 --out $O/fusion
FA=$O/fusion/$(basename $A)_win_k1_fused
$PY src/exp_surface.py --fused $FA --test $T
$PY src/check_submission.py $FA/testp2_submission.zip $T
echo "predictions: $FA/testp2_submission.zip"
