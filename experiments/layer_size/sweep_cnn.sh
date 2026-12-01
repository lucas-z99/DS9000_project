#!/bin/bash
# CNN layer-size sweep (same sizes/seeds as the MLP): 6 sizes x 3 seeds, 200 epochs max (early stop by patience).
# Re-running skips any (size, seed) that already finished, so it is safe to restart.
# Run from anywhere:  bash experiments/layer_size/sweep_cnn.sh > experiments/layer_size/cnn_sweep_log.txt
cd "$(dirname "$0")/../.."  # project root: src/, data/ and the runs paths are relative to it
RUNS=experiments/layer_size/runs
SIZES="128:64 256:128 512:256 1024:512 2048:1024 4096:2048"
for seed in 1 2 3; do
  for size in $SIZES; do
    n1=${size%:*}; n2=${size#*:}
    # old run names have no b3k0 part, new ones do
    if grep -ls '"finished": true' $RUNS/cnn_48_3922_${n1}-${n2}_s${seed}_*/config_preview.json \
        $RUNS/cnn_48_3922_b3k0_${n1}-${n2}_s${seed}_*/config_preview.json >/dev/null 2>&1; then
      echo "skip ${n1}-${n2} seed ${seed} (done)"; continue
    fi
    echo "===== $(date '+%F %T') start ${n1}-${n2} seed ${seed}"
    python3 -u src/CNN_Classifier.py --n1 "$n1" --n2 "$n2" --seed "$seed" --epochs 200 --runs-dir $RUNS
    echo "===== $(date '+%F %T') end ${n1}-${n2} seed ${seed} (exit $?)"
  done
done
echo "ALL DONE $(date '+%F %T')"
