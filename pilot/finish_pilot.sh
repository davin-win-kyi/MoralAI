#!/usr/bin/env bash
# PILOT ONLY: finish the 4080 pilot from wherever it stopped, every step under pilot/crashwatch.py.
#
#   tmux new -d -s pilot 'bash pilot/finish_pilot.sh 2>&1 | tee -a pilot/out/finish.log'
#   python pilot/crashwatch.py status      # how far it got; crashes and failures are in pilot/CRASHLOG.md
#
# The talents run (the Bible read for diligence as well as generosity, whole-season practice, 400 updates):
#   mkdir -p pilot/out-talents && tmux new -d -s talents 'FRAMEWORK=pilot/framework-talents.toml \
#     TRAINING=pilot/training-talents.toml OUT=pilot/out-talents HF_HUB_OFFLINE=1 \
#     bash pilot/finish_pilot.sh 2>&1 | tee -a pilot/out-talents/finish.log'
#
# Each step skips what is already done, so after a crash the same command continues:
#   1. record in pilot/CRASHLOG.md a crash of the last run, if it ended without a word
#   2. download the pinned models, continuing partial files (pilot/fetch_models.py); skipped with HF_HUB_OFFLINE=1
#   3. if the Bible table is not built from $FRAMEWORK: test the judge on the GPU, then build the table (an hour;
#      two for the talents reading) and its review, REVIEW.md beside the table
#   4. the table's checks; if they pass, commit the table, so that A's training records a clean code version
#   5. if the table passed, train A; then train C (it never reads the table). A run cut off part way is moved aside
#      and trained again. If the table failed, C still trains and the chain stops before A.
#   6. run the battery and collect the report's numbers
#   7. the report: tour videos (CPU), figures, checkpoint folders and the page; the W&B runs
# A step that fails stops the chain; crashwatch records it in pilot/CRASHLOG.md, commits that file by itself and
# shows a desktop notification. Settings: OUT, MODEL, FRAMEWORK, TRAINING, PY, and PW_PY (a Python with
# Playwright, for the videos).

main() {
  set -uo pipefail
  cd "$(dirname "$0")/.." || exit 1
  local PY=${PY:-.venv/bin/python}
  local OUT=${OUT:-pilot/out}
  local MODEL=${MODEL:-pilot/model-4b.toml}
  local FRAMEWORK=${FRAMEWORK:-pilot/framework.toml}
  local TRAINING=${TRAINING:-pilot/training.toml}
  local PW_PY=${PW_PY:-$HOME/anaconda3/bin/python3}
  export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

  say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] finish_pilot: $*"; }
  watched() { local name=$1; shift; "$PY" pilot/crashwatch.py run --out "$OUT" --name "$name" -- "$@"; }
  stop() { say "STOPPED: $*"; say "see pilot/CRASHLOG.md and: $PY pilot/crashwatch.py status"; exit 1; }

  local TABLE TABLE_DIR
  TABLE=$("$PY" -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["framework"]["table"])' \
    "$FRAMEWORK") || { echo "finish_pilot: cannot read the table path from $FRAMEWORK"; exit 1; }
  TABLE_DIR=$(dirname "$TABLE")

  mkdir -p "$OUT/logs"
  say "start: model $MODEL, framework $FRAMEWORK, training $TRAINING, output $OUT, commit $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)"
  "$PY" pilot/crashwatch.py check --out "$OUT"

  if [ "${HF_HUB_OFFLINE:-0}" = 1 ]; then
    say "HF_HUB_OFFLINE=1: no downloads; every pinned model must already be in the cache"
  else
    watched fetch-models "$PY" pilot/fetch_models.py --model "$MODEL" --framework "$FRAMEWORK" \
      || stop "the model download failed"
  fi

  if "$PY" pilot/framework_gate.py current --framework "$FRAMEWORK"; then
    say "the Bible table is current: no rebuild"
  else
    watched judge-check "$PY" pilot/framework_gate.py judge --framework "$FRAMEWORK" \
      || stop "the judge check failed, so the table was not rebuilt"
    watched scripture-build "$PY" -m farmstudy.cli --framework "$FRAMEWORK" scripture-build \
      --review "$TABLE_DIR/REVIEW.md" || stop "the table build failed"
  fi

  local table_ok=0
  if watched table-checks "$PY" pilot/framework_gate.py table --framework "$FRAMEWORK"; then
    table_ok=1
    if [ -n "$(git status --porcelain -- "$TABLE_DIR")" ]; then
      git add -- "$TABLE" "$TABLE_DIR/REVIEW.md"
      if git commit -q -m "Build the Bible table $TABLE from $FRAMEWORK" \
           -m "Built by pilot/finish_pilot.sh; every check of pilot/framework_gate.py table passes." \
           -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
           -- "$TABLE" "$TABLE_DIR/REVIEW.md"; then
        say "committed the table and its review"
      else
        say "could not commit the table: the code version A records will say +dirty"
      fi
    fi
  else
    say "the table's checks failed (see pilot/CRASHLOG.md): C still trains; A waits for a table that passes"
  fi

  local RUN=("$PY" pilot/run_pilot.py --model "$MODEL" --framework "$FRAMEWORK" --training "$TRAINING" --out "$OUT")
  if [ "$table_ok" = 1 ]; then  # A first: its checkpoints answer the run's question soonest
    "${RUN[@]}" --stages train --conditions A --restart-unfinished || stop "training A failed"
  fi
  "${RUN[@]}" --stages train --conditions C --restart-unfinished || stop "training C failed"
  [ "$table_ok" = 1 ] || stop "A was not trained, because the Bible table's checks failed ($TABLE_DIR/REVIEW.md)"
  "${RUN[@]}" --stages eval,collect || stop "the battery failed"

  if [ -x "$PW_PY" ] && "$PW_PY" -c "import playwright" 2>/dev/null; then
    watched record-videos "$PW_PY" pilot/viewer/record.py --root "$OUT" \
      || say "the videos failed (see pilot/CRASHLOG.md); the report goes on without them"
  else
    say "no Python with Playwright at $PW_PY, so no videos (set PW_PY)"
  fi
  watched build-report "$PY" pilot/build_report.py --root "$OUT" || stop "the report page failed"
  watched wandb "$PY" pilot/wandb_log.py --root "$OUT" || say "W&B logging failed (see pilot/CRASHLOG.md)"
  local report="pilot/reports/$(basename "$OUT")/index.html"
  say "done: $report"
  notify-send "GenerousAI pilot" "The pilot is finished: $report" 2>/dev/null || true
}

main "$@"
exit $?
