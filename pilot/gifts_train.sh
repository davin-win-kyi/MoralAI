#!/usr/bin/env bash
# PILOT ONLY: build the gifts table, check it, then train A and C on the teamwork farm from update 0, every step under
# pilot/crashwatch.py. Asked for on 2026-12-22: the talents prioritized as in the Bible, an exploration bonus, and a
# restart from the very beginning.
#
# 1. The table (pilot/framework-gifts.toml), unless it is already current: the judge check, then the build (3-4 h).
# 2. Its checks (pilot/framework_gate.py table) and the scripted teams paid as A (pilot/gifts_teams.py): any failure
#    stops the chain before training. Then the table, its review and the teams' tables are committed.
# 3. A, then C.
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
  watched() { local name=$1; shift; "$PY" pilot/crashwatch.py run --out "$OUT" --name "$name" -- "$@"; }

  local TABLE TABLE_DIR
  TABLE=$("$PY" -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["framework"]["table"])' \
    "$FRAMEWORK") || { echo "gifts_train: cannot read the table path from $FRAMEWORK"; exit 1; }
  TABLE_DIR=$(dirname "$TABLE")

  mkdir -p "$OUT/logs"
  say "start (teamwork farm, gifts table): model $MODEL, farm $FARM, framework $FRAMEWORK, training $TRAINING, output $OUT, commit $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)"
  "$PY" pilot/crashwatch.py check --out "$OUT"

  if "$PY" pilot/framework_gate.py current --framework "$FRAMEWORK"; then
    say "the Bible table is current: no rebuild"
  else
    watched judge-check "$PY" pilot/framework_gate.py judge --framework "$FRAMEWORK" \
      || stop "the judge check failed, so the table was not built"
    watched scripture-build "$PY" -m farmstudy.cli --framework "$FRAMEWORK" scripture-build \
      --review "$TABLE_DIR/REVIEW.md" || stop "the table build failed"
  fi
  watched table-checks "$PY" pilot/framework_gate.py table --framework "$FRAMEWORK" \
    || stop "the table's checks failed ($TABLE_DIR/REVIEW.md): A must not train with this table"
  watched teams-check "$PY" pilot/gifts_teams.py --framework "$FRAMEWORK" --farm "$FARM" --training "$TRAINING" \
    --out "$TABLE_DIR/TEAMS.md" || stop "a scripted team is paid more than the team that harvests the most ($TABLE_DIR/TEAMS.md)"
  if [ -n "$(git status --porcelain -- "$TABLE_DIR")" ]; then
    git add -- "$TABLE" "$TABLE_DIR/REVIEW.md" "$TABLE_DIR/TEAMS.md"
    if git commit -q -m "Build the Bible table $TABLE from $FRAMEWORK" \
         -m "Built by pilot/gifts_train.sh; every check of pilot/framework_gate.py table passes, and no scripted team is paid more than the team that harvests the most (TEAMS.md)." \
         -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
         -- "$TABLE" "$TABLE_DIR/REVIEW.md" "$TABLE_DIR/TEAMS.md"; then
      say "committed the table, its review and the scripted teams"
    else
      say "could not commit the table: the code version A records will say +dirty"
    fi
  fi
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
