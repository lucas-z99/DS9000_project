#!/bin/bash
# The 35-layer ResNet of sweep_resnet34.sh (3-4-6-3 ResBlocks with shortcuts + the 512-256
# head) trained with the small augmentation (--augment: rotation +-5 deg and whole-pixel
# shift +-2 px on a random half of the train images). Candidate for the final model;
# compare with res3463 (same network, no augmentation). 1 seed, ~8+ h.
#
# Waits until sweep_resnet34.sh has finished (the two runs would share the GPU otherwise).
#
# Run from anywhere:  bash experiments/resnet34/sweep_resnet34_aug.sh
# Log (appended):     experiments/resnet34/sweep_log.txt

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../.."  # project root
RUNS=experiments/resnet34/runs

while pgrep -f "sweep_resnet34.sh" >/dev/null; do sleep 60; done

exec > >(tee -a "$HERE/sweep_log.txt") 2>&1
seed=1
if grep -ls '"finished": true' $RUNS/cnn_48_3922_b4k0_res3463_aug_512-256_s${seed}_*/config_preview.json >/dev/null 2>&1; then
  echo "skip res3463_aug seed ${seed} (done)"; exit 0
fi
echo "===== $(date '+%F %T') start res3463_aug seed ${seed}"
python3 -u src/CNN_Classifier.py --n1 512 --n2 256 --n-blocks 4 --n-front-fc 0 \
  --residual --stage-blocks 3,4,6,3 --augment --seed "$seed" --epochs 200 --runs-dir $RUNS
echo "===== $(date '+%F %T') end res3463_aug seed ${seed} (exit $?)"
