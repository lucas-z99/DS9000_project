#!/bin/bash
# Small augmentation on the best plain CNN of the depth experiment (b4k0: 4 conv blocks,
# 512-256 head):
#
#   b4k0_aug   + small augmentation on a random half of the train batches' images: rotation
#                +-5 deg, whole-pixel shift +-2 px (see AUGMENT in CNN_Classifier.py). Tests the
#                proposal's hypothesis: augmentation helps on writers the model has not seen.
#
# The control (b4k0, no augmentation, 3 seeds) is reused from experiments/depth/runs.
# 3 seeds, 200 epochs max (early stop by patience). 3 runs, about 4 hours.
# Re-running skips any run that already finished, so it is safe to stop and restart.
#
# Run from anywhere:  bash experiments/augmentation/sweep_augmentation.sh
# Log (appended):     experiments/augmentation/sweep_log.txt
# Then summarize:     python3 experiments/augmentation/summarize_augmentation.py

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../.."  # project root: src/, data/ and the runs paths are relative to it
RUNS=experiments/augmentation/runs
exec > >(tee -a "$HERE/sweep_log.txt") 2>&1

run() {  # run <seed>
  local seed=$1
  if grep -ls '"finished": true' $RUNS/cnn_48_3922_b4k0_aug_512-256_s${seed}_*/config_preview.json >/dev/null 2>&1; then
    echo "skip b4k0_aug seed ${seed} (done)"; return
  fi
  echo "===== $(date '+%F %T') start b4k0_aug seed ${seed}"
  python3 -u src/CNN_Classifier.py --n1 512 --n2 256 --n-blocks 4 --n-front-fc 0 --augment \
    --seed "$seed" --epochs 200 --runs-dir $RUNS
  echo "===== $(date '+%F %T') end b4k0_aug seed ${seed} (exit $?)"
}

for seed in 1 2 3; do
  run "$seed"
done
echo "ALL DONE $(date '+%F %T')"
