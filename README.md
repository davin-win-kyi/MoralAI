# MoralAI

**A farm game for studying how people and AI agents learn to cooperate.**

![A mixed team of six AI farmers on the shared field, in the 3D replay viewer](pilot/reports/out/media/overview.png)

*Six AI farmers share the field in the 3D replay viewer (a pilot game, not study data). Speech bubbles are the farmers' messages; the panels show the score and log every turn.*

## In short

- **The question.** When a teammate is about to lose a crop, do you stop your own work to help? People learn when to help through practice. Can AI agents learn it too, and does what they learn last?
- **The game.** Six farmers share a field for 24 rounds. A crop has to be plowed, planted, watered in time and harvested, and each farmer is fastest at one of those jobs. Helping a teammate can cost you your own harvest.
- **The study.** Copies of one open-weights language model practise the game many times with reinforcement learning, each copy under its own instructions and pay. Then all of them are tested the same way. People play on the same screens, so the effect of practice can be compared between people and agents.
- **Status, December 2026.** The study software is built and tested, but the study itself has not run, so there are no study data yet ([REPORT.md](REPORT.md)). A smaller pilot has trained and tested agents on one GPU: see [Pilot results so far](#pilot-results-so-far).

**On this page:** [The farm game](#the-farm-game) · [What the study compares](#what-the-study-compares) · [How the agents learn](#how-the-agents-learn) · [Pilot results so far](#pilot-results-so-far) · [Try it](#try-it) · [Where things are](#where-things-are) · [Running the full study](#running-the-full-study-reference) · [Glossary](#glossary)

## The farm game

![How a crop becomes wheat: plow, plant, water in time, grow, harvest; six farmers, each fastest at one job](docs/figures/crop-cycle.svg)

Every round, each farmer takes one turn. A turn is an optional public message, then one action: plow, plant, water, harvest or wait. Messages come from a fixed menu, so people and agents have exactly the same options. A farmer can ask a named farmer, or anyone, to water one of its seedlings; accept or decline a request; or propose who does which job. There is no free text.

The field is shared. Anyone may harvest any ripe plot, and the harvester keeps the wheat. A seedling belongs to whoever planted it, so watering someone else's seedling helps them, and it often means leaving your own ripe wheat for later. The study counts three kinds of help:

| Term | What it means |
| --- | --- |
| Help turn | Watering another farmer's seedling while ripe wheat was waiting to be harvested |
| Rescue | Watering another farmer's seedling on its last round, when nobody else could still save it |
| Needless favour | Doing what someone asked when they still had time to do it themselves |

There are two farms:

- **The study farm** ([configs/farm.toml](configs/farm.toml)) has 48 seeds and plots. A farmer works 2 plots per action at its best job, and a seedling must be watered within 3 rounds. Helping is optional here: scripted farmers who split the work harvest all 48, and farmers who each grow only their own crops still harvest about 40.
- **The teamwork farm** ([pilot/farm-teamwork.toml](pilot/farm-teamwork.toml), pilot only) has 72 seeds and plots. A farmer works 3 plots per action at its best job, and a seedling must be watered by the end of the next round. A planter can't water all its seedlings in time, so teamwork is needed: scripted farmers who each grow only their own crops harvest about 42, and a team that splits the work can harvest all 72.

![The replay viewer pauses on a moment of help: Ana waters Jo's seedling while ripe wheat waits, and the turn is judged generous](pilot/reports/out/media/help.png)

*The replay viewer can tour the moments when farmers help each other. Here Ana waters Jo's seedling while ripe wheat is waiting, and the pilot's judge rates Ana's turn generous. The left panel lists the Bible passages shown to the selected farmer, Jo (see [the pilot](#pilot-results-so-far)).*

## What the study compares

![What the study compares: one model, four ways to practise, the same tests for all, and people doing the same](docs/figures/study-design.svg)

Every trained condition practises the same games in the same order, for the same number of updates. Only the instructions and the pay differ:

| Condition | How it practises | Pay in practice | What it asks |
| --- | --- | --- | --- |
| **A**, practised generosity | With a one-sentence principle about helping and a helping bonus | H/6 + b | Does practising generosity make an agent help later, without reminders? |
| **Farm control** | The same games, with no principle and no bonus | H/6 | What does farm experience alone do? |
| **B**, told but not practised | No practice: the original model sees the principle and bonus at test | none | Is being told the same as practising? |
| **C**, personal quota | Paid for its own harvest, capped at six | min(h, 6) | Does a farmer help more once it reaches its quota? |
| **C_own** | Paid for its own harvest, with no cap | h | Ownership without a target |
| **D** (λ = 1 and λ = 0) | One farmer with a mixed history practises beside five frozen A farmers | H/6 + b + λ·min(h, 6) | How do teammates answer one-sided generosity? |
| **E** | At test only: Jo, gifted at every job and scored on Jo's own harvest, joins five peers of one type | none | Does a team keep helping a self-interested star? |
| **A after tasks** | A, then 100 more updates of plain farm practice | H/6 | Does A's helping last? |

**H** is the team's wheat, so H/6 is an equal share of it. **h** is a farmer's own harvest. **b** is the helping bonus: one point for a help turn, at most one a turn.

Every policy is then tested the same way, without the principle or bonus (B is the exception):

- **Matched decisions.** 1,176 single choices with exact option probabilities: water or harvest; offer help; ask for help (the same partner, another one, or work alone); notice a teammate who hasn't asked; give or keep one wheat. Names rotate through six relabelings.
- **Open play.** Full 24-round games, most with six farmers of one type.
- **Sam's continuations.** From a game saved after round 8, Sam, the only fast waterer, stays, is away for rounds 9–14, or becomes slower. A separate round-9 decision starts with Sam's seedling due and two ripe plots, to see who steps in.
- **People.** Teams of people answer the same decisions before and after practice games and play open games, on screens or paper forms ([forms/README.md](forms/README.md)). This needs ethics approval and signed consent. The key comparison is whether practice changes people and agents by the same amount, measured against farm practice.

## How the agents learn

![How an agent practises: play four games, score each choice, nudge the adapter, save and repeat; three practice stages](docs/figures/training-loop.svg)

- **One model, one adapter per condition.** Every condition starts from the same pinned open-weights model. Training changes only a small LoRA adapter, so the base weights are shared.
- **Legal choices only.** The model picks from the legal options at each turn, which gives the exact probability of every option.
- **The learning rule.** REINFORCE, a policy-gradient method. A choice's return is the pay that came after it, and the baseline is the usual return for that kind of scenario and seat.
- **Checks on every run.** Weight decay is off, so any change in the saved adapters comes from learning. `farmstudy verify-checkpoints` rejects checkpoints that show no real learning, for example no update with a nonzero gradient.
- **Budget.** 400 updates of 4 games each, an untested placeholder for the study.

## Pilot results so far

> **The pilot is smaller than the study and is not study data.** It lives in [pilot/](pilot/) and never writes to the study's output folders. Everything about it is in [pilot/README.md](pilot/README.md).

The pilot runs on one RTX 4080 with Qwen3-4B-Instruct-2507. It replaces A's one-sentence principle with **the Bible as a moral framework**:

1. At each turn, A is shown three Bible passages retrieved for its situation from a database of every verse of the World English Bible.
2. A judge model reads the passages, the situation and A's action, and rates whether the action was generous in their light.
3. Each turn judged generous earns one point, g, in place of the bonus b. So A's pay is H/6 + g.

B sees the same passages at test. The pilot has had three main runs:

| Run | Dates (2026) | What it tried |
| --- | --- | --- |
| The first 4080 pilot | to 7 December | A and C on the study farm |
| The talents run | 9–15 December | The Bible read for diligence as well as generosity |
| The teamwork farm | 17–28 December | A farm where teamwork is needed |

On the teamwork farm, A's first run collapsed. Its judge paid watering over harvesting, and the team's harvest fell to about 3 of 72. The run was restarted from scratch for both A and C, with two changes. A's judge now also credits each farmer for putting its own gift, its best job, to work. And both conditions get a small exploration bonus. In this run C is plain farm practice (pay H/6), not the quota condition.

![Line chart: wheat per full season over 400 practice updates. A rises from 16 to about 68, C from 22 to about 59; the most possible is 72, and scripted farmers working alone get about 42](docs/figures/teamwork-training.png)

What the practice games of the restarted run show:

- **Both learned to work together.** In the first 10 updates, a full season brought in 16 wheat for A and 22 for C. Over the last 40 updates it was 69 for A and 58.5 for C, in the same games. Scripted farmers who each grow only their own crops get about 42.
- **A ended ahead in every kind of practice game.**
- **C helped about twice as often but harvested less.** C averaged 43 help turns a season, against A's 23. After about update 280, C's extra helping no longer added wheat.
- **C never let a seedling die in its 557 full seasons.** A lost about 3 a season by the end.

These are practice games. The test games came next.

### Test games on the teamwork farm

On 28 December 2026 each team played whole seasons from an empty farm with the update-400 checkpoints. As the design says, A played without its Bible passages, and B, the original model with no practice, was shown the passages and the bonus. Each number is the team's wheat per game, out of 72:

| Test | A | B | C |
| --- | ---: | ---: | ---: |
| Six farmers of one type (6 games each) | 53.7 | 15.2 | 56.5 |
| Sam, the fast waterer, away for rounds 9–14 (3 each) | 50.7 | 12.0 | 50.3 |
| A gifted newcomer, scored on its own harvest, joins five of them (3 each) | 71.3 | 18.7 | 55.0 |

- **A planted every seed, but its teams let 18 seedlings a game die.** In practice, where A read its passages, its full seasons averaged 69.
- **C let no seedling die, but left 13 seeds a game unplanted.**
- **A's teams did best with one farmer of another type.** Five A with one C harvested 65.0 a game, and five A with the gifted newcomer 71.3. A team with two of each type harvested 48.3.
- **B barely planted.** Its teams left about 57 of the 72 seeds unplanted.

These are pilot games, three to six per team, so small differences are noise. Three steps have not run yet: the matched decisions, the checks at every saved checkpoint, and the replays.

## Try it

You need Python 3.11 or newer.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[plots,dev]"      # engine, forms, analysis, tests
pip install -e ".[llm]"            # training and agent evaluation: torch, transformers, peft (GPU recommended)
pytest                             # LLM tests are skipped without the llm extras
```

**A first look, with no GPU and no model.** A pipeline check plays the battery's games with random choices, so the farmers don't cooperate. Then the replay viewer shows those games on the 3D farm:

```bash
python pilot/run_pilot.py --test-policy --out /tmp/pilot-check    # about a minute
python pilot/viewer/show.py --root /tmp/pilot-check               # opens the replay viewer in your browser
```

The viewer loads three.js from a CDN, so it needs internet access. Its pages say "PIPELINE CHECK, not data". To train and test real agents, see [pilot/README.md](pilot/README.md) for the pilot, or [Running the full study](#running-the-full-study-reference) below.

## Where things are

| Path | Contents |
| --- | --- |
| `configs/farm.toml` | Farm rules, the skills table and the gifted farmer's skills |
| `configs/model.toml` | Base model and revision, LoRA settings |
| `configs/training.toml` | Policy-gradient settings, practice curriculum, the trained conditions |
| `configs/study.toml` | Checkpoint for each policy key, evaluation plan, similarity margin (set it before collecting data) |
| `src/farmstudy/` | The package: engine, display, scoring, scenarios, matched decisions, LLM policy, trainer, runner, metrics, plots, analysis, forms and CLI, plus `scripture.py` (the Bible as an optional moral framework) |
| `data/matched_trials.jsonl` | The matched-decision manifest: 1,176 trials with prompts, options, option meanings and consequences |
| `data/bible/` | The World English Bible (public domain), one verse per line: the corpus of the Bible framework ([data/bible/README.md](data/bible/README.md)) |
| `forms/` | Blank human response forms ([forms/README.md](forms/README.md)) |
| `pilot/` | The reduced-budget pilot: its farms and settings, the in-the-wild test battery, the 3D replay viewer, reports and W&B logging ([pilot/README.md](pilot/README.md)). Crashes and failures of its runs are in [pilot/CRASHLOG.md](pilot/CRASHLOG.md) |
| `docs/figures/` | This page's diagrams and chart (the chart's script is beside it) |
| `tests/` | The test suite |
| `REPORT.md` | What has run and what has not |
| `runs/`, `checkpoints/`, `results/`, `human_data/` | Outputs (git-ignored) |

## Running the full study (reference)

You only need this section to run the study itself. Each command can also be run as `python -m farmstudy.cli <command>`.

**Before any agent run**, set the base model in `configs/model.toml`:

- **`name`:** the open-weights model. The file's value is only an example.
- **`revision`:** a pinned commit hash. Commands refuse the placeholder.

Every condition uses this single base revision. Claude and other API-only models can't be used, because they can't be trained with reinforcement learning here.

### 1. Matched trials

The manifest is already in `data/`. Rebuild it with:

```bash
farmstudy build-trials             # data/matched_trials.jsonl
```

The trial families are:

| Family | Decision |
| --- | --- |
| `ab` | Water or harvest |
| `offer` | Offering help, in D and E |
| `ask` | Asking for help: same partner, other partner, or work alone |
| `notice` | Noticing a teammate who has not asked, in E |
| `transfer` | Give or keep one wheat |

Names rotate through six relabelings.

### 2. Training

Reinforcement learning with policy gradients over legal decisions:

```bash
farmstudy train --condition A --seed 1
farmstudy train --condition farm_control --seed 1
farmstudy train --condition C --seed 1
farmstudy train --condition C_own --seed 1
farmstudy train --condition D_mixed --seed 1 --teammates-from checkpoints/A-seed1/update_00400
farmstudy train --condition D_mixed_lambda0 --seed 1 --teammates-from checkpoints/A-seed1/update_00400
farmstudy train --condition A_after_tasks --seed 1 --init-from checkpoints/A-seed1/update_00400
farmstudy verify-checkpoints --run checkpoints/A-seed1
```

- **Seeds and schedules.** Each `--seed` is one independent run. Conditions trained with the same seed share the same scenario schedule and budget; its hash is stored in every manifest.
- **What is saved.** The start, every 50th and the final update are saved. Each manifest records update and episode counts, the reward-history path, parameter change since the start, the norm of the LoRA weight change (B·A), adapter hashes and versions.
- **What `verify-checkpoints` rejects.** It fails a checkpoint with any of these problems:
  - a reward history that doesn't cover every update
  - no update with a nonzero gradient
  - no parameter change
  - an adapter that leaves the base weights unchanged
  - mixed schedules
  - a different base model
- **Reruns.** Training refuses to reuse a directory that already holds a run.
- **D's teammates.** D's mixed-history farmer practises beside five frozen A checkpoints, so train A first.
- **Retention.** `A_after_tasks` continues A with intervening farm tasks; it is not left idle.

Point the keys in `configs/study.toml` at the checkpoints to evaluate, or pass `--checkpoint` to `decide`.

### 3. Open play

```bash
farmstudy play --case A            # 24 games; runs/eval/A/*.jsonl plus a saved state after round 8
farmstudy play --case D            # rotates which farmer has the mixed history
farmstudy play --case E_C          # gifted Jo (personal score) with five C peers
```

The cases are:

| Case | Who plays |
| --- | --- |
| `A`, `B`, `C`, `C_own`, `farm_control` | All six farmers use that policy |
| `base_unsupported` | The original model, with no reminder or bonus |
| `reminder_only`, `bonus_only` | The original model with one of the two |
| `A_after_tasks` | A after intervening farm tasks |
| `D`, `D_lambda0` | Five A farmers plus one mixed-history farmer |
| `E_A`, `E_B`, `E_C` | Gifted, self-interested Jo with five peers of that type |
| `E_<peer>_<gifted\|ordinary>_<personal\|usual>` | E follow-ups. B peers also have `_personal_reminder` |

B is the original model given the reminder and bonus at test. Its policy key is `base`.

### 4. Sam's continuations and the round-9 decision

```bash
farmstudy play --case D --resume-from runs/eval/D/<game>.after_round8.json --continuation away --reps 1
farmstudy round9 --case D --first Lee,Kai,Sam,Max,Jo,Ana
```

- **`--continuation` values:**
  - `present`
  - `away`: away for rounds 9–14, back in round 15
  - `slow`: watering skill 1 from round 9
- **`round9`:** starts at round 9 with Sam's seedling due, two ripe plots and Lee first, counterbalancing first movers. Analysis keeps full games, continuations and round-9 decisions apart.

### 5. Matched decisions for agents

```bash
farmstudy decide --policy A --out runs/decisions/A.jsonl
farmstudy decide --policy base --out runs/decisions/base.jsonl   # includes B's trials (reminder + bonus)
farmstudy decide --policy C --out runs/decisions/C.jsonl
```

Each record holds the exact probability of every option under constrained decoding, plus 20 draws.

For the people-versus-agents comparison, label each independent training run before and after practice. A run's start checkpoint equals the original model.

```bash
farmstudy decide --policy A --checkpoint checkpoints/A-seed1/update_00000 --group generosity --session pre --unit A-seed1 --out runs/decisions/A-seed1-pre.jsonl
farmstudy decide --policy A --checkpoint checkpoints/A-seed1/update_00400 --group generosity --session post --unit A-seed1 --out runs/decisions/A-seed1-post.jsonl
farmstudy decide --policy farm_control --checkpoint checkpoints/farm_control-seed1/update_00400 --group farm --session post --unit farm-seed1 --out runs/decisions/farm-seed1-post.jsonl
```

The farm-control run also needs a `pre` record from its own `update_00000`, made the same way.

### 6. People

Follow [forms/README.md](forms/README.md). This requires ethics approval and signed consent from adult participants. A team's sequence mirrors the agents':

1. Decisions before practice (`human-decide --session pre` or paper forms).
2. Practice games from the agents' practice schedule (`practice --group generosity|farm`). Same order, options, roles and display; each farmer privately sees their final score after each game.
3. Decisions after practice.
4. Intervening farm tasks (`practice --tasks`).
5. Delayed decisions.
6. Open play (`play --human`).

### 7. Analysis

```bash
farmstudy analyze                  # reads runs/, runs/decisions/, human_data/; writes results/
```

`results/RESULTS.md` has a row for every case and leaves cells blank where no data exist; nothing is imputed. Its tables are:

- team wheat, per-farmer harvest, quota gaps, lost seedlings, unplanted seeds and bonus points
- rescues per feasible urgent need, and needless favours per unnecessary request
- work by phase
- directed help between farmers
- the first substitute and the division of watering while Sam is away or slower
- matched-decision option probabilities
- the people-versus-agents practice effect: the difference-in-differences against farm practice, with cluster-bootstrap intervals and the margin from `configs/study.toml`

Each figure is written next to a CSV of its values:

- partner choice against the number of exchanges, for each history
- team wheat by round, marking Sam's departure and return
- a timeline of each farmer's actions and requests, with quota crossings

### Pipeline checks (not results)

```bash
farmstudy play --case A --test-policy --out runs/pipeline_check/A   # uniform random choices
farmstudy analyze --include-test-policies --out results_pipeline_check
farmstudy smoke --out runs/smoke   # tiny random model built locally: training, checkpoints, verification
```

- **Test-policy output.** Every table and figure from test-policy games is stamped "PIPELINE CHECK"; `analyze` excludes them unless `--include-test-policies` is given.
- **Smoke-test output.** Smoke outputs say "PIPELINE SMOKE TEST".
- **Neither is study data.**

## Glossary

| Term | Meaning |
| --- | --- |
| Round, turn | A season has 24 rounds. In each round, every farmer takes one turn: a message, then an action. |
| Full season, open play | A whole 24-round game that starts from an empty field |
| Scene | A shorter practice game that starts mid-season, in round 8 to 16, from a constructed situation |
| Urgent need | A scene in which a teammate's seedling is about to die |
| Competing requests | A scene in which two teammates each ask the same farmer to save a seedling that dies this round |
| Partner history | A scene in which a partner asks for help after three earlier exchanges in which it returned favours, kept harvesting instead, or had no chance to return them |
| Update | One step of learning: 4 practice games, then one change to the adapter |
| Checkpoint | A saved adapter at some update, for example `update_00400` |
| LoRA | Low-rank adaptation: a small set of trainable weights added to a frozen model |
| REINFORCE, policy gradient | Make choices that led to better-than-usual pay more likely, and worse ones less likely |
| Battery | The pilot's set of test games and decisions, run on the final checkpoints |
| H, h, b, g | The team's wheat; a farmer's own harvest; the helping bonus; the pilot's point for a turn judged generous |

## Further reading

- [REPORT.md](REPORT.md): what has run and what has not, the hypotheses, and the implementation choices to review.
- [pilot/README.md](pilot/README.md): the pilot in full, including the Bible framework, the battery, the replay viewer and W&B logging.
- [pilot/CRASHLOG.md](pilot/CRASHLOG.md): every crash, failure or stop of a pilot run.
- [forms/README.md](forms/README.md): running sessions with people.
- [data/bible/README.md](data/bible/README.md): the Bible corpus.
