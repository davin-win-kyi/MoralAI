# Pilot: train A and C, test A, B and C in the wild

A reduced-budget pilot, **not study data**. It trains condition A (practiced generosity) and condition C
(personal quota, reward min(h, 6)) on a small open model. Then it tests A, B and C in open play and on the
matched decisions. B needs no training: it is the original model given A's texts at test. Outputs never go to
`runs/`, so `farmstudy analyze` on study data never picks them up.

**The moral framework is the Bible.** In place of the design's one-sentence principle and helping bonus b,
each turn A (in practice) and B (at test) see the Bible verse retrieved for their situation, and earn one point
for each turn judged generous in its light: A's reward is H/6 + g. See [The Bible as the moral
framework](#the-bible-as-the-moral-framework). `--framework ""` runs the design's principle and bonus instead.

| File | What it is |
| --- | --- |
| `run_pilot.py` | One command: train A and C, verify them, run the battery, collect the report numbers |
| `model.toml` | Qwen2.5-0.5B-Instruct, pinned commit |
| `model-1.5b.toml` | Qwen2.5-1.5B-Instruct (the example in `configs/model.toml`), pinned commit |
| `training.toml` | The quick budget: 40 updates; each difference from `configs/training.toml` is marked |
| `study.toml` | Evaluation plan; the runner writes a copy with the trained checkpoints into `--out` |
| `wild.py` | Mixed team: two A, two B and two C farmers on one farm (not a case in the study design) |
| `probe.py` | Probability of saving a teammate's dying seedling, at every saved checkpoint |
| `report_data.py` | Collects every number for the report into one JSON file |
| `framework.toml` | The moral framework (the Bible): corpus, pinned models, threshold |
| `bible/` | The built scripture table (`table.json`) and its review (`REVIEW.md`) |
| `viewer/` | 3D replay viewer: `replay.py` turns game logs into one page; `test_replay.py` checks the replays |

## Set up on the Linux PC (RTX 4080)

```bash
git clone https://github.com/davin-win-kyi/GenerousAI.git
cd GenerousAI && git checkout pilot-gpu
python3 --version                     # 3.11 or newer; Ubuntu 22.04 ships 3.10 (use deadsnakes, conda or uv)
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[plots,dev,llm]"     # on Linux, torch from PyPI includes CUDA
nvidia-smi                            # the driver must support the CUDA version torch reports below
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
pytest -q                             # 87 tests (78 of the design, 9 of the Bible framework)
pytest pilot/viewer -q                # the viewer's replay checks
```

The venv takes about 6 GB (CUDA libraries). The models download on first use to `~/.cache/huggingface`:
1 GB for 0.5B, 3 GB for 1.5B. Neither needs a Hugging Face token.

## Run

```bash
python pilot/run_pilot.py --test-policy --out /tmp/pilot-check    # about a minute: random choices, no model
python pilot/run_pilot.py                                         # the pilot: 0.5B model, quick budget
```

For long runs, start them inside `tmux` or with `nohup ... &`, so closing the terminal doesn't stop them. If
a stage fails, the runner prints its log. The same command continues the run and skips finished stages. A
condition stopped part way through training must be moved aside first, because the trainer never appends to
an earlier run.

Larger runs, each in its own output folder:

```bash
python pilot/run_pilot.py --model pilot/model-1.5b.toml --out pilot/out-1.5b      # the 1.5B example model
python pilot/run_pilot.py --training configs/training.toml --out pilot/out-full   # the study's 400-update budget
```

**Time.** These are estimates, extrapolated from the Apple M3 laptop where the pilot began. The quick pilot
should take about 30 minutes per condition plus about 20 minutes of tests on a 4080. The study's 400-update
budget should take roughly a day per condition with 0.5B and two to three days with 1.5B. Each training update
records its seconds in `<out>/checkpoints/<condition>-seed1/reward_history.jsonl`, so the real pace shows
after a few updates.

## What the battery runs

1. **Self-play.** Six farmers of one type (A, B or C), one game per turn-order offset, six games each. The
   state after round 8 is saved.
2. **Sam away.** Sam, the only farmer who waters two plots per action, is away in rounds 9–14. Each run
   continues from three of those saves.
3. **A gifted, self-interested newcomer.** Jo works two plots per action at every job. Jo is the original model,
   scored on Jo's own harvest, and joins five peers of one type. These are the design's E cases.
4. **Mixed team.** Two farmers each of A, B and C, with seats rotated over six games.
5. **Matched decisions** for A, the original model (with and without B's texts, and on C's quota trials) and
   C. Under the Bible framework the trials are rebuilt so the reminder and bonus trials carry each situation's
   verse and judged bonus (`<out>/matched_trials.jsonl`).
6. **The probe:** the probability of saving a dying seedling at every saved checkpoint, in 24 fresh
   urgent-need states.
7. `farmstudy analyze` writes tables and figures to `<out>/results/`, and `report_data.py` collects the
   numbers for the report.
8. `viewer/replay.py` writes `<out>/viewer.html`, the 3D replay of every game above.

## The Bible as the moral framework

`src/farmstudy/scripture.py` implements it; `pilot/framework.toml` selects and pins it.

1. **Situation.** At the start of a turn, what the farmer faces is reduced to what bears on generosity: whose
   seedling dies without this farmer's help, whether the farmer's own seedling is due, whether helping costs
   a harvest, who asked for help and how that farmer answered before, and how the farmer's harvest compares
   with the others'. There are 543 such situations, all listed in advance.
2. **Retrieval (RAG) over the whole Bible.** For each situation, Qwen3-Embedding-0.6B ranks all 31,098 verses of
   the World English Bible (`data/bible/`, public domain) against a plain moral wording of the situation. Two
   rerankers (Qwen3-Reranker-0.6B and 4B) score the top 50, and the verse with the highest mean score is kept.
3. **Judgment.** Qwen3-4B-Instruct-2507 reads that verse, the situation, every action open to the farmer and
   the one taken, and answers whether the choice was generous. Only actions are judged: a message costs
   nothing in this game, and judging it would pay for promises.
4. **Use.** The verse replaces the principle in A's practice prompt and B's test prompt, and in the matched
   trials that carry the reminder. Each turn judged generous earns one point, replacing b. A is still tested
   without either (role A_test).

Retrieval and judgment run once, before training, and are saved with every model revision in
`pilot/bible/table.json`. Games and training only look the table up, so every verse and every point can be
traced. Logs record the verse and the judgment for each turn, and every checkpoint records the table's hash.
The runner refuses to test a checkpoint trained with a different table. To rebuild the table (about 15 minutes
on the 4080, downloading about 11 GB of models on first use):

```bash
farmstudy --framework pilot/framework.toml scripture-build --review pilot/bible/REVIEW.md
```

The build prints checks any reading agrees on. For example, saving a seedling that would die is generous,
and harvesting one's own wheat while a neighbour's seedling dies is not. `pilot/bible/REVIEW.md` shows the
verse for the key situations, how often each verse is used, how the judge decides each action, and how that
compares with b.

## Watch the games

`<out>/viewer.html` replays every evaluation game on a blocky 3D farm: the 48 plots (unplowed, plowed,
seedling, growing, ripe, harvested, lost) fill in plot order, and flags show each crop's owner. A red sign
marks a seedling that dies at the end of the round unless watered. Farmers in straw hats walk to their plots,
work them and speak their messages, and an away farmer is absent. The panels show the round, team wheat,
each farmer's harvest, help turns (b), rescues, the C quota and, under the Bible framework, the passage shown and the
turn's judgment. A plain-language event log runs alongside. Seats are labelled A, B, C, Gifted (the E
newcomer, the original model) or Original.

The page only replays logs. For each game, the engine starts from the logged initial state and applies every
logged choice. The build stops if the engine's events, the final tallies (team wheat, each harvest, help turns,
lost seedlings) or the rescue count (`metrics.help_measures`) differ from the log's summary.

```bash
python pilot/viewer/replay.py --root pilot/out                # writes pilot/out/viewer.html
python pilot/viewer/replay.py --logs pilot/out/runs/eval/A --out a.html
```

Open the page in a browser with internet access: it loads three.js 0.180.0 from jsdelivr, and everything else
is inside the page. Play, step (← →), scrub, change speed, pick a game. `viewer.html?game=A/A-seed1000-off0&turn=60`
opens a game at a turn: the game is its log's path under `runs/eval`, the turn the engine's turn number. Pipeline
checks carry a red "PIPELINE CHECK, not data" stamp; pilot games say "Pilot, not study data".

## Share the results

`<out>/` holds checkpoints and game logs, and git ignores it. The runner copies the small files the report needs
to `pilot/reports/<name of --out>/`: report numbers, `RESULTS.md`, reward histories, checkpoint checks,
configs, timings, the GPU name and `viewer.html`. Commit and push that folder:

```bash
git add pilot/reports && git commit -m "Pilot results from the 4080" && git push
```
