#!/usr/bin/env bash
# Puzzle-reasoning chain for one stage-1 variant: merge -> puzzle eval (seed 0) + stage-2 on DeepSeek rota data -> eval seed 0.
# Usage: chain_GH.sh S1NAME RUNNAME   e.g. chain_GH.sh stage1v2 runG   (run with nohup so a shell kill does not stop it)
set -u
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8 PYTHONUTF8=1
S1=$1; RUN=$2; LOGDIR=${LOGDIR:-.}
HERE="$(cd "$(dirname "$0")" && pwd)"; cd "$HERE/../.."
A=competition/sched_transfer/modal_app.py
ck() { modal volume ls rota-ckpt "$1" 2>/dev/null | grep -o "checkpoint-[0-9]*" | sort -t- -k2 -n | tail -1; }
log() { echo "$(date -u +%H:%M) $*" >> "$LOGDIR/chain_$RUN.txt"; }

# wait for stage-1 checkpoint (training runs detached on Modal)
until [ -n "$(ck $S1-lora)" ]; do sleep 60; done
sleep 120  # let the final checkpoint finish writing
C1=$(ck $S1-lora); log "stage1 $S1 done: $C1"
modal run --detach $A::merge_one --adapter /ckpt/$S1-lora/$C1 --out /ckpt/$S1-merged > "$LOGDIR/log_merge_$S1.txt" 2>&1 || { log "merge failed"; exit 1; }
log "merged"
# puzzle-only check (seed 0, 16K cap) and stage-2 training run in parallel
LOGDIR=$LOGDIR bash competition/sched_transfer/par_eval.sh "v-$S1-puz" /ckpt/$S1-merged "" "0" "--splits puzzles --max_new_tokens 16384"
modal run --detach $A::train_one --config stage2-distill.yaml --out /ckpt/$RUN-lora --model /ckpt/$S1-merged > "$LOGDIR/log_$RUN.txt" 2>&1
C2=$(ck $RUN-lora); [ -n "$C2" ] || { log "$RUN training failed"; exit 1; }
log "$RUN trained: $C2"
LOGDIR=$LOGDIR bash competition/sched_transfer/par_eval.sh "v-$RUN" /ckpt/$S1-merged /ckpt/$RUN-lora/$C2 "0"
log "$RUN eval seed 0 launched"
