#!/bin/bash
# Move 4a value-aware PIMC coarse sweep (NN-only PIMC, B-1k territory).
# n=200, seed=42, checkpoint=Move 2 base, prior_temperature=1.0.
set -u
cd /mnt/d/dev/Gigi

CKPT=checkpoints_run19_move2/model_distill_complete.pt

for PW in 0.0 0.1 0.3 1.0 3.0; do
  TAG=$(echo $PW | tr '.' 'p')
  LOG=eval_move4a_pw${TAG}_n200.log
  echo "===== $(date) starting prior_weight=$PW =====" >> "$LOG"
  python -m rlbridge.scripts.evaluate_vs_ben \
    --checkpoint "$CKPT" \
    --games 200 \
    --pimc \
    --pimc-prior-weight "$PW" \
    --seed 42 >> "$LOG" 2>&1
  echo "===== $(date) finished prior_weight=$PW =====" >> "$LOG"
done
echo "SWEEP DONE $(date)" > eval_move4a_DONE.flag
