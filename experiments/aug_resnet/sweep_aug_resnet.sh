#!/bin/bash
# Two changes to the best plain CNN of the depth experiment (b4k0: 4 conv blocks, 512-256 head):
#
#   b4k0_aug   + small augmentation on a random half of the train batches' images: rotation
#                +-5 deg, whole-pixel shift +-2 px (see AUGMENT in CNN_Classifier.py). Tests the
#                proposal's hypothesis: augmentation helps on writers the model has not seen.
#   b4k0_res   ResNet-style blocks (two conv3x3 + 1x1 shortcut per block), no augmentation.
#
# The control (b4k0, no augmentation, 3 seeds) is reused from experiments/depth/runs.
# 3 seeds each, 200 epochs max (early stop by patience). 6 runs, about 8 hours.
# Re-running skips any run that already finished, so it is safe to stop and restart.
#
# Run from anywhere:  bash experiments/aug_resnet/sweep_aug_resnet.sh
# Log (appended):     experiments/aug_resnet/sweep_log.txt
# Then summarize:     python3 experiments/aug_resnet/summarize_aug_resnet.py

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../.."  # project root: src/, data/ and the runs paths are relative to it
RUNS=experiments/aug_resnet/runs
exec > >(tee -a "$HERE/sweep_log.txt") 2>&1

run() {  # run <variant: aug|res> <seed>
  local variant=$1 seed=$2 flag
  case $variant in
    aug) flag=--augment ;;
    res) flag=--residual ;;
  esac
  if grep -ls '"finished": true' $RUNS/cnn_48_3922_b4k0_${variant}_512-256_s${seed}_*/config_preview.json >/dev/null 2>&1; then
    echo "skip b4k0_${variant} seed ${seed} (done)"; return
  fi
  echo "===== $(date '+%F %T') start b4k0_${variant} seed ${seed}"
  python3 -u src/CNN_Classifier.py --n1 512 --n2 256 --n-blocks 4 --n-front-fc 0 $flag \
    --seed "$seed" --epochs 200 --runs-dir $RUNS
  echo "===== $(date '+%F %T') end b4k0_${variant} seed ${seed} (exit $?)"
}

for seed in 1 2 3; do  # seed 1 of both first, so a first picture comes early
  run aug "$seed"
  run res "$seed"
done
echo "ALL DONE $(date '+%F %T')"
