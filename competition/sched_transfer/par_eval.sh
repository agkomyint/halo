#!/usr/bin/env bash
# Parallel eval: one detached Modal container (H100) per seed, so 3 seeds finish in the time of one.
# Same GPU-hours as a sequential run. Results land in /ckpt/eval/<name>-s<seed>/summary.json.
# Usage: par_eval.sh NAME MODEL ADAPTER "SEEDS" [EXTRA]   e.g. par_eval.sh v-G /ckpt/stage1v2-merged /ckpt/runG-lora/checkpoint-110 "0 1 2"
set -u
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8 PYTHONUTF8=1
NAME=$1; MODEL=$2; ADAPTER=$3; SEEDS=$4; EXTRA=${5:---max_new_tokens 32768}
LOGDIR=${LOGDIR:-.}
cd "$(dirname "$0")/../.."
for s in $SEEDS; do
  ARGS=(--name "$NAME-s$s" --model "$MODEL" --extra "$EXTRA --seeds $s")
  [ -n "$ADAPTER" ] && ARGS+=(--adapter "$ADAPTER")
  (nohup modal run --detach competition/sched_transfer/modal_app.py::evaluate_fast "${ARGS[@]}" > "$LOGDIR/log_$NAME-s$s.txt" 2>&1 &)
done
echo "launched $NAME seeds: $SEEDS"
