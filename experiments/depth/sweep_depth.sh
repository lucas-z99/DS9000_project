#!/bin/bash
# Depth experiment: what does adding conv layers add, compared with adding FC layers?
# Every model has the same 512-256 head and the same training setup as the layer-size sweep.
#
#   b0k0             shared start point: the head alone on raw pixels (3 layers)
#   b1k0 b2k0 b4k0   A: + 1, 2, 4 conv blocks  (b3k0 = CNN 512-256 of experiments/layer_size, reused)
#   b0k1 b0k2 b0k3   B: + 1, 2, 3 FC layers of width 512
#   b3k0 seed 1      check: should land close to the layer-size CNN 512-256 seed 1
#
# 3 seeds each, 200 epochs max (early stop by patience). 22 runs, about 10 hours.
# Re-running skips any run that already finished, so it is safe to stop and restart.
#
# Run from anywhere:  bash experiments/depth/sweep_depth.sh
# Log (appended):     experiments/depth/sweep_log.txt
# Then summarize:     python3 experiments/depth/summarize_depth.py

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../.."  # project root: src/, data/ and the runs paths are relative to it
RUNS=experiments/depth/runs
exec > >(tee -a "$HERE/sweep_log.txt") 2>&1

run() {  # run <n_blocks> <n_front_fc> <seed>
  local b=$1 k=$2 seed=$3 name="b$1k$2"
  if grep -ls '"finished": true' $RUNS/cnn_48_3922_${name}_512-256_s${seed}_*/config_preview.json >/dev/null 2>&1; then
    echo "skip ${name} seed ${seed} (done)"; return
  fi
  echo "===== $(date '+%F %T') start ${name} seed ${seed}"
  python3 -u src/CNN_Classifier.py --n1 512 --n2 256 --n-blocks "$b" --n-front-fc "$k" \
    --seed "$seed" --epochs 200 --runs-dir $RUNS
  echo "===== $(date '+%F %T') end ${name} seed ${seed} (exit $?)"
}

CONFIGS="0:0 1:0 2:0 4:0 0:1 0:2 0:3"  # n_blocks:n_front_fc
for seed in 1 2 3; do  # seed 1 of everything first, so a first picture comes early
  for c in $CONFIGS; do
    run "${c%:*}" "${c#*:}" "$seed"
  done
  if [ "$seed" = 1 ]; then run 3 0 1; fi  # reproduce check
done
echo "ALL DONE $(date '+%F %T')"
