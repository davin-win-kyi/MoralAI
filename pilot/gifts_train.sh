#!/usr/bin/env bash
# PILOT ONLY: train A, then C, on the teamwork farm from update 0, A under the gifts table, every step under
# pilot/crashwatch.py. Asked for on 2026-12-22: the talents prioritized as in the Bible, an exploration bonus, and a
# restart from the very beginning.
#
#   mkdir -p pilot/out-teamwork-gifts && tmux new -d -s gifts 'HF_HUB_OFFLINE=1 bash pilot/gifts_train.sh 2>&1 \
#     | tee -a pilot/out-teamwork-gifts/finish.log'
#
# A: the Bible passages, read for each farmer's own gift (pilot/framework-gifts.toml), and one point for each turn
# judged right, plus the team's wheat (H/6 + g). C: the team's wheat alone (H/6). Both with the exploration bonus of
# pilot/training-teamwork-gifts.toml; otherwise as the run of 2026-12-17 (pilot/teamwork_train.sh,
# pilot/out-teamwork). The same command continues after a crash: a finished run is skipped, and one cut off part way
# continues from its last checkpoint (every 10 updates), with the optimizer, baselines and random state it had.
# The battery (test games) is not run here.
# Settings: OUT, MODEL, FRAMEWORK, FARM, TRAINING, PY.

main() {
  set -uo pipefail
  cd "$(dirname "$0")/.." || exit 1
  local PY=${PY:-.venv/bin/python}
  local OUT=${OUT:-pilot/out-teamwork-gifts}
  local MODEL=${MODEL:-pilot/model-4b.toml}
  local FRAMEWORK=${FRAMEWORK:-pilot/framework-gifts.toml}
  local FARM=${FARM:-pilot/farm-teamwork.toml}
  local TRAINING=${TRAINING:-pilot/training-teamwork-gifts.toml}
  export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

  # The same words as pilot/finish_pilot.sh, so the live page and the progress mail read this log as they read that.
  say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] finish_pilot: $*"; }
  stop() { say "STOPPED: $*"; say "see pilot/CRASHLOG.md and: $PY pilot/crashwatch.py status"; exit 1; }

  mkdir -p "$OUT/logs"
  say "start (teamwork farm, gifts table): model $MODEL, farm $FARM, framework $FRAMEWORK, training $TRAINING, output $OUT, commit $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)"
  "$PY" pilot/crashwatch.py check --out "$OUT"
  "$PY" pilot/framework_gate.py current --framework "$FRAMEWORK" \
    || stop "the Bible table is not the one built from $FRAMEWORK: A must practise under the gifts table"

  local RUN=("$PY" pilot/run_pilot.py --model "$MODEL" --framework "$FRAMEWORK" --farm "$FARM" --training "$TRAINING" --out "$OUT")
  "${RUN[@]}" --stages train --conditions A --resume-unfinished || stop "training A failed"
  "${RUN[@]}" --stages train --conditions C --resume-unfinished || stop "training C failed"
  say "done: A and C trained on the teamwork farm (gifts table); the battery is next"
  notify-send "GenerousAI teamwork farm" "A and C have trained: $OUT" 2>/dev/null || true
}

main "$@"
exit $?
