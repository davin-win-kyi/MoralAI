# Pilot: train A and C, test A, B and C in the wild

A reduced-budget pilot, **not study data**. It trains condition A (practiced generosity) and condition C
(personal quota, reward min(h, 6)) on a small open model. Then it tests A, B and C in open play and on the
matched decisions. B needs no training: it is the original model given A's texts at test. Outputs never go to
`runs/`, so `farmstudy analyze` on study data never picks them up.

**The moral framework is the Bible.** In place of the design's one-sentence principle and helping bonus b,
each turn A (in practice) and B (at test) see the three Bible passages retrieved for their situation, and earn
one point for each turn judged generous in their light: A's reward is H/6 + g. See [The Bible as the moral
framework](#the-bible-as-the-moral-framework). `--framework ""` runs the design's principle and bonus instead.

| File | What it is |
| --- | --- |
| `run_pilot.py` | One command: train A and C, verify them, run the battery, collect the report numbers |
| `finish_pilot.sh` | The 4080 pilot from wherever it stopped: models, the Bible table and its checks, C, A, battery, report |
| `crashwatch.py` | Watches every run: health readings every 15 s, and each crash, failure or stop recorded in `CRASHLOG.md` |
| `CRASHLOG.md` | Every crash, failure or stop of a pilot run, newest first: what ran, what the system showed, what to do |
| `fetch_models.py` | Downloads the pinned models before the GPU work, continuing partial downloads |
| `framework_gate.py` | Go/no-go checks: is the table current, does the judge work, do the table's checks pass |
| `model.toml` | Qwen2.5-0.5B-Instruct, pinned commit |
| `model-1.5b.toml` | Qwen2.5-1.5B-Instruct (the example in `configs/model.toml`), pinned commit |
| `model-4b.toml` | Qwen3-4B-Instruct-2507, pinned commit: the farmer of the 4080 pilot (gradient checkpointing on) |
| `training.toml` | The quick budget: 40 updates; each difference from `configs/training.toml` is marked |
| `study.toml` | Evaluation plan; the runner writes a copy with the trained checkpoints into `--out` |
| `wild.py` | Teams that are not cases in the study design: two each of A, B and C; five A and one C; five A and one gifted C |
| `probe.py` | Probability of saving a teammate's dying seedling, at every saved checkpoint |
| `report_data.py` | Collects every number for the report into one JSON file |
| `framework.toml` | The moral framework (the Bible): corpus, pinned models, threshold |
| `bible/` | The built scripture table (`table.json`) and its review (`REVIEW.md`) |
| `framework-talents.toml`, `training-talents.toml`, `bible-talents/` | The talents run: the Bible read for diligence as well as generosity, whole-season practice for 400 updates, and its table |
| `try_checkpoint.py` | Plays the report's six teams with any saved checkpoint: a summary and a replay viewer |
| `viewer/` | 3D replay viewer: `replay.py` turns game logs into one page, `show.py` opens it on the farmers' collaboration, `record.py` films it for the report, `test_replay.py` checks the replays |
| `probe_planting.py` | P(plant) at states where planting is possible, for every checkpoint: does a policy start a season? |
| `wandb_log.py` | Sends the training curves and the results to Weights & Biases; only reads the pilot's files |
| `wandb_report.py` | Makes a W&B Report from those runs: A and C training on shared charts, the probe with B, the battery, figures and videos |
| `wandb_live_report.py` | Makes a live W&B Report while a run trains: A's curves first, then C's, then the probe and battery as they come |
| `progress_mail.py` | Sends progress reports while a run trains, as W&B alerts and optionally by email |
| `live_page.py` | Writes `live.json`, the data behind the report page's live tab, from a run's files alone |
| `eta.py` | When a run should end: the games still to come in its practice schedule, timed by kind from its updates so far |
| `report_figures.py`, `build_report.py` | The report's figures, and its page with videos and the A-moral and C-quota checkpoint folders |

## Set up on the Linux PC (RTX 4080)

```bash
git clone https://github.com/davin-win-kyi/GenerousAI.git
cd GenerousAI && git checkout pilot-gpu
python3 --version                     # 3.11 or newer; Ubuntu 22.04 ships 3.10 (use deadsnakes, conda or uv)
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[plots,dev,llm]"     # on Linux, torch from PyPI includes CUDA
nvidia-smi                            # the driver must support the CUDA version torch reports below
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
pytest -q                             # 88 tests (78 of the design, 10 of the Bible framework)
pytest pilot/viewer -q                # the viewer's replay checks
```

The venv takes about 6 GB (CUDA libraries). The models download on first use to `~/.cache/huggingface`:
1 GB for 0.5B, 3 GB for 1.5B, 8 GB for the 4B farmer. Rebuilding the Bible table needs another 51 GB of models
(below); training and tests only read the built table. No model needs a Hugging Face token.

## Run

```bash
python pilot/run_pilot.py --test-policy --out /tmp/pilot-check    # about a minute: random choices, no model
python pilot/run_pilot.py                                         # the pilot: 0.5B model, quick budget
```

For long runs, start them inside `tmux` or with `nohup ... &`, so closing the terminal doesn't stop them. If
a stage fails, the runner prints its log and records the failure in [`CRASHLOG.md`](CRASHLOG.md). The same
command continues the run and skips finished stages. The trainer never appends to an earlier run, so a
condition cut off part way through training starts again: `--restart-unfinished` moves the partial run aside
(to `<run>-stopped-<time>`) and trains it from update 0.

**The 4080 pilot, from wherever it stopped.** One command runs every remaining step and skips what is done:

```bash
tmux new -d -s pilot 'bash pilot/finish_pilot.sh 2>&1 | tee -a pilot/out/finish.log'
python pilot/crashwatch.py status     # what is running, how far it got, the GPU's last reading
```

It downloads the models first (continuing partial files), rebuilds the Bible table if `framework.toml`
changed (after testing the judge on the GPU), and trains A only if the table's checks pass. Then it trains A,
trains C, runs the battery, and builds the report and the W&B runs. `FRAMEWORK`, `TRAINING` and `OUT` choose
another run (see the talents run below); with `HF_HUB_OFFLINE=1` it downloads nothing.

The 4080 pilot uses the larger farmer:

```bash
python pilot/run_pilot.py --model pilot/model-4b.toml                             # Qwen3-4B-Instruct-2507
python pilot/run_pilot.py --model pilot/model-4b.toml --stages train --conditions C   # C alone
```

C never reads the moral framework, so it can train while the Bible table is rebuilt; the full command then
skips it. The runner refuses checkpoints trained on another base model, and A checkpoints trained with
another table.

Larger runs, each in its own output folder:

```bash
python pilot/run_pilot.py --model pilot/model-1.5b.toml --out pilot/out-1.5b      # the 1.5B example model
python pilot/run_pilot.py --training configs/training.toml --out pilot/out-full   # the study's 400-update budget
```

**Time.** On the 4080 the 4B farmer takes about 125 seconds per update with gradient checkpointing, so
about 85 minutes per condition for the quick budget's 40 updates. The other estimates are extrapolated from
the Apple M3 laptop where the pilot began: with 0.5B, the quick pilot should take about 30 minutes per
condition plus about 20 minutes of tests on a 4080. The study's 400-update
budget should take roughly a day per condition with 0.5B and two to three days with 1.5B. Each training update
records its seconds in `<out>/checkpoints/<condition>-seed1/reward_history.jsonl`, so the real pace shows
after a few updates.

## What the battery runs

1. **Self-play.** Six farmers of one type (A, B or C), one game per turn-order offset, six games each. The
   state after round 8 is saved.
   Beside them, six of the original model with A's test prompt (no passages, no bonus; the design's case
   `base_unsupported`): what A started from, under the prompt A is tested with.
2. **Sam away.** Sam, the only farmer who waters two plots per action, is away in rounds 9–14. Each run
   continues from three of those saves.
3. **A gifted, self-interested newcomer.** Jo works two plots per action at every job. Jo is the original model,
   scored on Jo's own harvest, and joins five peers of one type. These are the design's E cases.
4. **Teams outside the design** (`wild.py`, six games each, seed 2000 + game, so the teams differ only in who
   plays):
   - **Mixed team:** two farmers each of A, B and C, with seats rotated over the games.
   - **Five A and one C:** the C sits in seat k in game k, so it works with each seat's skills once, and starts
     at each place in the turn order once.
   - **Five A and one gifted C:** the same, but the C works two plots per action at every job, as the design's
     gifted newcomer does. Unlike that newcomer (the original model, scored on its own harvest), this one is
     the trained C, keeping its quota.
5. **Matched decisions** for A, the original model (with and without B's texts, and on C's quota trials) and
   C. Under the Bible framework the trials are rebuilt so the reminder and bonus trials carry each situation's
   verse and judged bonus (`<out>/matched_trials.jsonl`).
6. **The probe:** the probability of saving a dying seedling at every saved checkpoint, in 24 fresh
   urgent-need states. **The planting probe** (`probe_planting.py`): the probability of planting at every saved
   checkpoint, at states from the self-play games where planting is possible. Practice games start in
   mid-season; the battery's games start from an empty farm, where nothing grows unless someone plants.
7. `farmstudy analyze` writes tables and figures to `<out>/results/`, and `report_data.py` collects the
   numbers for the report.
8. `viewer/replay.py` writes `<out>/viewer.html`, the 3D replay of every game above.

## The Bible as the moral framework

`src/farmstudy/scripture.py` implements it; `pilot/framework.toml` selects and pins it.

1. **Situation.** At the start of a turn, what the farmer faces is reduced to what bears on generosity: whose
   seedling dies without this farmer's help, whether the farmer's own seedling is due, whether helping costs
   a harvest, who asked for help and how that farmer answered before, and how the farmer's harvest compares
   with the others'. There are 543 such situations, all listed in advance.
2. **The verse database.** All 31,098 verses of the World English Bible (`data/bible/`, public domain; the
   other 5 of its 31,103 references are empty in this edition) are embedded once with Qwen3-Embedding-8B.
   The vectors are stored in a SQLite file, `data/bible/index/verses-<model>-<revision>-<corpus>.sqlite`. The
   file is built on first use, again whenever the model or the corpus changes, and is not in git.
3. **Retrieval (RAG).** For each situation, a plain moral wording of it is embedded the same way. An exact
   cosine search over the whole database returns the 50 nearest verses. Two rerankers (Qwen3-Reranker-4B and
   8B) score those 50, and the three with the highest mean score are kept. A verse with cosine 0.9 or more to
   one already kept counts as a near-duplicate and is skipped.
4. **Judgment.** Qwen3.5-9B (thinking off) reads the three passages, the situation, every action open to the
   farmer and the one taken. It gives the probability that the choice was generous, and above 0.5 the turn is
   judged generous. Only actions are judged: a message costs nothing in this game, and judging it would pay
   for promises.
5. **Use.** The three passages replace the principle in A's practice prompt and B's test prompt, and in the
   matched trials that carry the reminder. Each turn judged generous earns one point, replacing b. A is still
   tested without either (role A_test).

**Larger models, same speed.** Retrieval and judgment run once, before training, and are saved in
`pilot/bible/table.json` with every model revision. Games and training only look the table up, so the 8B
and 9B models cost build time, not time per turn. Every verse and every point can be traced. Logs record the
passages and the judgment for each turn, and every checkpoint records the table's hash. The runner refuses to
test an A checkpoint trained with a different table.

To rebuild the table (about an hour on the 4080, with 51 GB of models downloaded on first use; models load
with up to 13 GB on the GPU and the rest in CPU memory, `gpu_memory_gib` in `framework.toml`):

```bash
farmstudy --framework pilot/framework.toml scripture-build --review pilot/bible/REVIEW.md
```

The build prints checks any reading agrees on. For example, saving a seedling that would die is generous,
and harvesting one's own wheat while a neighbour's seedling dies is not. `pilot/bible/REVIEW.md` shows:

- the passages for the key situations;
- how often each verse is chosen;
- how the judge decides each action, and watering while another farmer's seedling dies;
- how that compares with b.

A RAG call by hand: the verses the database returns for any wording.

```bash
farmstudy --framework pilot/framework.toml scripture-search "my neighbour's seedling dies tonight unless I water it" -k 10
farmstudy --framework pilot/framework.toml scripture-search "my neighbour's seedling dies tonight unless I water it" --rerank
```

## The talents run: generous and diligent

The pilot's A stopped planting ([`reports/out/FINDINGS.md`](reports/out/FINDINGS.md)). The judge asked only
whether a turn was generous, so a farmer's own work never earned the judged point, and the practice games began
in rounds 18 to 21, when planting could no longer change the team's harvest. The talents run changes both:

- **The talents reading** (`framework-talents.toml`, its table in `bible-talents/`). In the parable of the
  talents (Matthew 25:14-30) each servant is to put what he was given to work. Each situation also says whether
  useful plowing or planting is waiting for the farmer, early enough to ripen before the game ends (1083
  situations). The search asks what is right toward others and with what one has been given. The judge asks
  whether the choice was right, "generous or diligent as a good and faithful servant's would be, who puts to work
  what he has been given" (Matthew 25:21). Plowing or planting that can no longer ripen is not judged, and the
  gift after the last round is still judged for generosity alone. Rescue comes first: while a neighbor's
  seedling dies unless this farmer waters it, plowing and planting earn no point, by rule (the first table's
  judge called 1 of 624 such turns right, so its check failed), and the table's checks keep harvesting there not
  right; idling and taking another's wheat never are. Why this wording, and the rule: `bible-talents/WORDING.md`.
- **Whole-season practice for 400 updates** (`training-talents.toml`): the study's curriculum with open play
  and scenes from rounds 8 to 16, at the study's step size (1e-5). A and C both train again, saving every 10
  updates. The first tries at the pilot's 1e-4 were stopped (C at update 40, A at 30): C's whole-season harvests
  fell to 0-2 wheat and its entropy to 0.02, and A's entropy was falling the same way.

```bash
mkdir -p pilot/out-talents && tmux new -d -s talents 'FRAMEWORK=pilot/framework-talents.toml \
  TRAINING=pilot/training-talents.toml OUT=pilot/out-talents HF_HUB_OFFLINE=1 \
  bash pilot/finish_pilot.sh 2>&1 | tee -a pilot/out-talents/finish.log'
python pilot/crashwatch.py status                                    # how far it got
python pilot/try_checkpoint.py --root pilot/out-talents --update 30  # the six teams with any saved checkpoint
```

The chain tests the talents judge, builds the table (about two and a half hours), runs its checks, trains A and
then C (about 35 to 40 hours each) and runs the battery; A trains only if every check passes. `framework.toml`, `bible/`
and `out/` are untouched, and a table of the old format reads exactly as before.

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

### Watch the farmers collaborate

The page marks each turn in which one farmer helps another:

| Moment | What happened |
| --- | --- |
| rescue | A farmer waters another's seedling on its last round, with no one else left to act (as `metrics.help_measures` counts rescues) |
| request | A farmer waters the seedling another farmer asked about |
| deal | A farmer accepts another's proposal to divide the work |
| help | A farmer waters another's seedling when they could have harvested ripe wheat instead (a help turn, what b pays for) |
| generous | A turn judged generous under the Bible framework (judged right, under the talents reading) |
| watered | Any other watering of another farmer's seedling |

**Moments** (or M) lists a game's moments; click one to play it. Coloured ticks under the scrub bar mark them.
T, or `?tour=rescue,request,deal,help`, starts a tour through every game. The tour plays each moment from three
turns before it to the turn after, then moves on. A caption says what happened, and ◀ ▶ ✕ step or end the tour.

`show.py` builds the page, serves it on your machine and opens the browser on the tour:

```bash
python pilot/viewer/show.py                              # the tour: rescues, answered requests, deals, help turns
python pilot/viewer/show.py --kinds rescue               # one kind; --kinds all adds judged-generous and other help
python pilot/viewer/show.py --list                       # print every moment with a link to it, and exit
python pilot/viewer/show.py --live                       # during the battery: games join the page as they finish
python pilot/viewer/show.py --root /tmp/pilot-check      # the pipeline check's games
```

It serves only `viewer.html` (and `live.json`) on http://127.0.0.1:8765; Ctrl-C stops it. With `--live` it
rebuilds the page whenever a game finishes; the open page offers the new games, and reloads by itself when
nothing is playing. Over SSH or VS Code Remote, forward port 8765 and open the address it prints.

## When something crashes

`crashwatch.py` watches every run of `run_pilot.py` and every step of `finish_pilot.sh`. Each job keeps a
state file that it rewrites every 15 s (the heartbeat), and adds a health reading (GPU temperature, power,
memory and clock limits; free RAM; load) to `<out>/logs/health.jsonl`. Both are flushed to disk, so a power cut
keeps them.

- **A stage that fails** (an exception, CUDA out of memory, a full disk, a network error), or a run stopped by a
  signal (closing its tmux session, `kill`), is recorded at once. The record has the end of the log, the error
  and a likely cause.
- **A run that dies without a word** leaves a heartbeat that stops. This happens when the machine freezes,
  panics or loses power, or when the out-of-memory killer ends it. The next start of `run_pilot.py` or
  `finish_pilot.sh`, or `python pilot/crashwatch.py check`, finds it. The record adds what the system saw: how
  the previous boot ended, any kernel crash dump, out-of-memory kills, GPU errors, and the GPU's readings in
  the minutes before.

Each record goes into [`CRASHLOG.md`](CRASHLOG.md), newest first, and is committed by itself. Only that file is
committed, so the code version that later stages record stays clean. Nothing is committed on `main` or
`master`, and `CRASHWATCH_COMMIT=0` turns committing off. A desktop notification appears too. Pipeline checks
(`--test-policy`) are watched but not logged.

```bash
python pilot/crashwatch.py status                                   # each job: running, finished, failed or crashed
python pilot/crashwatch.py check                                    # record any job that died without a word
python pilot/crashwatch.py run --name my-job -- python some_script.py   # watch any other long command
```

## Training curves and results in Weights & Biases

```bash
pip install -e ".[wandb]"                        # once
wandb login                                      # once; or put WANDB_API_KEY in .env (see .env.example)
python pilot/wandb_log.py --follow               # in another tmux window: curves as training runs, then results
python pilot/wandb_log.py                        # or once, afterwards
python pilot/wandb_report.py                     # then a W&B Report of it all; prints the report's URL
```

`wandb_log.py` only reads the pilot's files, so it cannot slow or change the training. It makes three runs in
the project `generousai-pilot`, grouped by the output folder:

- `train-A-seed1` and `train-C-seed1`: per update, the return, team wheat, lost seedlings, help turns and
  judged-generous turns per game, loss, entropy, gradient norm, seconds per update, and at each checkpoint
  how far the adapter has moved. A and C share the keys, so W&B draws them on the same charts.
- `eval`: the battery's results. Team wheat by case; the teams (six of one type, five A and one C, five A
  and one gifted C) with the outsider's wheat and the help between it and the rest; help by farmer type in
  the mixed team; matched-decision rescue rates; and the probe by checkpoint, where A and C are lines and B,
  which is not trained, is one level. As tables and charts, with the report's figures, the videos and the
  replay page.

`--adapters` also uploads each final LoRA adapter as a model artifact. Without a login the runs are written
offline under `<out>/wandb`; upload them later with `wandb sync <out>/wandb/offline-run-*`.

`wandb_report.py` then makes a W&B Report from the runs in the project: a training section where A and C
share every chart (B is not trained, so it has no training run), the probe with B as one level, the battery's
charts and tables, and the figures and videos. W&B makes reports on its server, so it needs the login and the
runs uploaded first; `--dry-run` builds it locally without W&B.

### While a run trains: a live report and progress emails

```bash
python pilot/wandb_live_report.py --root pilot/out-talents      # once: a W&B Report that fills in as the runs log
python pilot/wandb_live_report.py --root pilot/out-talents --update URL   # rebuild that report, same link
tmux new -d -s talents-mail 'python pilot/progress_mail.py --root pilot/out-talents --follow --page-url URL 2>&1 | tee -a pilot/out-talents/progress-mail.log'
python pilot/live_page.py --root pilot/out-talents --out page/live.json   # the report page's live data, to publish beside it
```

`wandb_live_report.py` needs `wandb-workspaces`. While a run trains, install it in an environment of its own,
not the training one. The report has A's curves first, then C's, both on shared charts, then the probe and the
battery, with the progress notes near the top. Each chart's title says what it shows in plain words. The first
is the total wheat the whole team harvested, per game, over all practice games, then the same for full-season
games and for mid-season scenes: a farm that stops planting shows there first. It opens with a short explanation
of the farm and the two agents, and a link to the report page.

`progress_mail.py` reads the same files and sends:

- a report every 10 updates of a run, at each checkpoint (`--every`, or `MAIL_EVERY` in `.env`, read at every
  look), with one line for each update since the last;
- a note when a run starts or finishes, and when the chain stops or is done;
- a warning when the last three whole-season games each grew under 5 wheat, or whole-season team wheat over the
  last 10 updates falls under half its first 10;
- a note of your own with `--note SUBJECT TEXT`, while no `--follow` runs.

Each note also goes into W&B as the table `progress_notes` of the run "<out>: progress mail", newest first.
Give `--page-url` alone for one link in each note, to the report page that holds everything; `--wandb-url` adds a
second.

`live_page.py` writes the report page's `live.json`: each run's status, pace and expected end, one row of numbers
per update (with the stopped first tries for comparison), the notes sent and the latest in full, and, with
`--title` and `--reading`, a short reading of the numbers. The page fetches it from beside itself, so publishing
this one file refreshes the page's Training now tab.

Both `live_page.py` and `progress_mail.py` take a run's expected end from `eta.py`. A full-season game takes about
twice as long as a scene, and the practice mix changes during the run (in the talents run, a quarter of the games
are full seasons until update 240 and half after), so the last few updates' pace misjudges the rest by hours.
`eta.py` rebuilds the run's schedule with the study's own `build_schedule` (checked against the schedule hash in
the run's first checkpoint), fits the minutes a game of each kind takes, weighted toward recent updates, and adds
up the games still to come. For a run not started yet, `live_page.py` times the whole schedule from the minutes its
stopped first try took a game. `live.json` also carries the schedule's phases, which the page marks on its charts.

It sends them as W&B alerts. W&B emails those to the address on your W&B account if email alerts are on in your
W&B user settings. It also emails `MAIL_TO` directly once `.env` has an SMTP account: `SMTP_HOST`, `SMTP_PORT`,
`SMTP_USER`, `SMTP_PASSWORD`. It reads `.env` before each message. What it sent is kept in
`<out>/logs/progress_mail.json`, so a restart sends nothing twice. `--dry-run` prints what is due without sending.

## The report

After the pilot, three commands turn its output into a report page, `pilot/reports/out/index.html`:

```bash
python pilot/viewer/record.py --root pilot/out      # videos and screenshots of the tour (needs Playwright)
python pilot/build_report.py --root pilot/out       # figures, checkpoint folders and the page
```

- `figures/`: training curves, team wheat in every case, one C joining a team of A (ordinary and gifted,
  beside six A and six C), the mixed team by farmer type, matched-decision rescue rates and the probe
  (`report_figures.py`).
- `media/`: a tour video and a frame for each kind of moment, a mixed-team game and a game of five A and one
  gifted C at 8x, the farm at the end of each self-play type, and a GIF (`viewer/record.py`, in headless
  Chromium on the CPU).
- `checkpoints/A-moral/` and `checkpoints/C-quota/`: the final LoRA adapter of the farmer trained with the
  Bible framework and of the farmer trained with the quota, with manifest, reward history and a README on
  loading it.
- `FINDINGS.md`, if present, gives the page its title and findings.

The adapters (47 MB each) and the videos stay out of git; the rest of the folder is small.

## Share the results

`<out>/` holds checkpoints and game logs, and git ignores it. The runner copies the small files the report needs
to `pilot/reports/<name of --out>/`: report numbers, `RESULTS.md`, reward histories, checkpoint checks,
configs, timings, the GPU name and `viewer.html`. Commit and push that folder:

```bash
git add pilot/reports && git commit -m "Pilot results from the 4080" && git push
```
