#!/usr/bin/env bash
# PILOT ONLY: train A, then C, on the teamwork farm (pilot/farm-teamwork.toml), every step under pilot/crashwatch.py.
#
#   mkdir -p pilot/out-teamwork && tmux new -d -s teamwork 'HF_HUB_OFFLINE=1 bash pilot/teamwork_train.sh 2>&1 \
#     | tee -a pilot/out-teamwork/finish.log'
#
# A: the Bible passages and one point for each turn judged right, plus the team's wheat (H/6 + g), as in the
# talents run. C: the team's wheat alone (H/6), plain reinforcement learning. Same model, practice and step size as
# the talents run (pilot/training-teamwork.toml). The same command continues after a crash: a finished run is
# skipped, and one cut off part way is moved aside and trained again from update 0 (the trainer cannot resume).
# The battery (test games) is not run here: it is adapted to this farm and run once both have trained.
# Settings: OUT, MODEL, FRAMEWORK, FARM, TRAINING, PY.

main() {
  set -uo pipefail
  cd "$(dirname "$0")/.." || exit 1
  local PY=${PY:-.venv/bin/python}
  local OUT=${OUT:-pilot/out-teamwork}
  local MODEL=${MODEL:-pilot/model-4b.toml}
  local FRAMEWORK=${FRAMEWORK:-pilot/framework-talents.toml}
  local FARM=${FARM:-pilot/farm-teamwork.toml}
  local TRAINING=${TRAINING:-pilot/training-teamwork.toml}
  export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

  # The same words as pilot/finish_pilot.sh, so the live page and the progress mail read this log as they read that.
  say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] finish_pilot: $*"; }
  stop() { say "STOPPED: $*"; say "see pilot/CRASHLOG.md and: $PY pilot/crashwatch.py status"; exit 1; }

  mkdir -p "$OUT/logs"
  say "start (teamwork farm): model $MODEL, farm $FARM, framework $FRAMEWORK, training $TRAINING, output $OUT, commit $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)"
  "$PY" pilot/crashwatch.py check --out "$OUT"
  "$PY" pilot/framework_gate.py current --framework "$FRAMEWORK" \
    || stop "the Bible table is not the one built from $FRAMEWORK: A must practise under the talents run's table"

  local RUN=("$PY" pilot/run_pilot.py --model "$MODEL" --framework "$FRAMEWORK" --farm "$FARM" --training "$TRAINING" --out "$OUT")
  "${RUN[@]}" --stages train --conditions A --restart-unfinished || stop "training A failed"
  "${RUN[@]}" --stages train --conditions C --restart-unfinished || stop "training C failed"
  say "done: A and C trained on the teamwork farm; the battery is next"
  notify-send "GenerousAI teamwork farm" "A and C have trained: $OUT" 2>/dev/null || true
}

main "$@"
exit $?
