#!/bin/bash
# Skip connections at ResNet-34 depth (He et al. 2016, "plain" vs "residual" networks).
#
# Both networks: 4 stages (32, 64, 128, 256 channels) of 3, 4, 6, 3 ResBlocks, a maxpool
# after each stage, then the same 512-256 head as every other experiment:
# 32 conv layers + 3 FC layers. No augmentation, same training rule (patience 5).
#
#   res3463      with shortcuts (identity, 1x1 conv where the channel count changes)
#   noskip3463   the same blocks without shortcuts (a plain 35-layer network)
#
# He et al. found that the plain network trains WORSE than a shallower one (higher training
# error, "degradation") and the residual one does not. Compare the training loss curves
# (TensorBoard) as well as val accuracy. About 13 min per epoch, ~5 h per run, so 1 seed.
# Re-running skips any run that already finished, so it is safe to stop and restart.
#
# Run from anywhere:  bash experiments/resnet34/sweep_resnet34.sh
# Log (appended):     experiments/resnet34/sweep_log.txt

HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE/../.."  # project root
RUNS=experiments/resnet34/runs
exec > >(tee -a "$HERE/sweep_log.txt") 2>&1

run() {  # run <variant: res|noskip> <seed>
  local variant=$1 seed=$2 flag=""
  [ "$variant" = noskip ] && flag=--no-skip
  if grep -ls '"finished": true' $RUNS/cnn_48_3922_b4k0_${variant}3463_512-256_s${seed}_*/config_preview.json >/dev/null 2>&1; then
    echo "skip ${variant}3463 seed ${seed} (done)"; return
  fi
  echo "===== $(date '+%F %T') start ${variant}3463 seed ${seed}"
  python3 -u src/CNN_Classifier.py --n1 512 --n2 256 --n-blocks 4 --n-front-fc 0 \
    --residual --stage-blocks 3,4,6,3 $flag --seed "$seed" --epochs 200 --runs-dir $RUNS
  echo "===== $(date '+%F %T') end ${variant}3463 seed ${seed} (exit $?)"
}

run noskip 1
run res 1
echo "ALL DONE $(date '+%F %T')"
