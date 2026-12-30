"""PILOT ONLY: play test games with any saved checkpoint, in the six teams of the report, and see what happens.

    python pilot/try_checkpoint.py --update 10                  # A and C as they were after 10 updates
    python pilot/try_checkpoint.py --update 40 --games 3        # three games per team
    python pilot/try_checkpoint.py --update 20 --teams A,A5_C1  # some of the teams
    python pilot/try_checkpoint.py --a pilot/out/checkpoints/A-seed1/update_00010 --c pilot/out/checkpoints/C-seed1/update_00040
    python pilot/try_checkpoint.py --update 10 --test-policy --out /tmp/try-check   # pipeline check: random choices
    python pilot/try_checkpoint.py --root pilot/out-talents --update 50          # the talents run (any saved update)

The six teams, as in the report:
  A             six A: practised generosity (the A checkpoint), tested without the passages or bonus
  B             six B: the original model, given the passages and the bonus at test (no checkpoint: never trained)
  C             six C: personal quota (the C checkpoint)
  A5_C1         five A and one C
  A5_C1_gifted  five A and one C that works two plots per action at every job
  mixed_ABC     two farmers each of A, B and C

Game k of a team uses the same seed and turn order as game k of the report's battery, so checkpoints can be
compared on the same games: at --update 40 the games are the report's own. A team whose games are already in
--out is skipped, so a stopped run continues with the same command. The moral framework is the one the run's A
practised with, as its checkpoints record it (pilot/framework.toml for pilot/out, pilot/framework-talents.toml for
pilot/out-talents); --framework overrides it.

Writes to --out (default <root>/try/A<update>-C<update>): the game logs (runs/eval/<team>/), summary.md (wheat per
game, and what each type of farmer did), viewer.html (every game replayed in 3D: open it in a browser) and
logs/. Like the pilot itself, the run is watched by pilot/crashwatch.py: a failed game or a crash goes into
pilot/CRASHLOG.md. About a minute per game on an RTX 4080, plus loading the model for each team.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import subprocess
import sys
import time
import tomllib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crashwatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEAMS = {  # name: (label, how it is played, folder under runs/eval as in the battery)
    "A": ("Six A", "play", "A"),
    "B": ("Six B", "play", "B"),
    "C": ("Six C", "play", "C"),
    "A5_C1": ("Five A and one C", "wild", "wild_A5_C1"),
    "A5_C1_gifted": ("Five A and one gifted C", "wild", "wild_A5_C1_gifted"),
    "mixed_ABC": ("Two each of A, B and C", "wild", "wild_mixed_ABC"),
}
ROLE_TYPE = {"A_test": "A", "B_test": "B", "C": "C"}
ACTS = ("plow", "plant", "water", "harvest", "wait")


def stamp(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def checkpoint(path: str | None, cond: str, root: str, seed: int, update: int | None) -> str:
    """The checkpoint folder for ``cond``: --a/--c if given, else update ``update`` of <root>/checkpoints/<cond>-seed<seed>."""
    run = os.path.join(root, "checkpoints", f"{cond}-seed{seed}")
    if path is None:
        if update is None:
            sys.exit(f"give --update, or --{cond.lower()} with a checkpoint folder")
        path = os.path.join(run, f"update_{update:05d}")
    if not os.path.exists(os.path.join(path, "manifest.json")):
        saved = sorted(int(p.rsplit("_", 1)[1]) for p in glob.glob(os.path.join(run, "update_*"))
                       if os.path.exists(os.path.join(p, "manifest.json")))
        sys.exit(f"no checkpoint at {path}" + (f"; {cond} was saved after updates {', '.join(map(str, saved))}"
                                               if saved else ""))
    return os.path.abspath(path)


def check_checkpoint(path: str, model_toml: str, table_sha: str | None) -> dict:
    """Refuse a checkpoint trained from another base model, or (A) under another Bible table than the one in use."""
    m = json.load(open(os.path.join(path, "manifest.json"), encoding="utf-8"))
    base = tomllib.load(open(model_toml, "rb"))["base"]
    trained = m.get("base_model") or {}
    if (trained.get("name"), trained.get("revision")) != (base["name"], base.get("revision")):
        sys.exit(f"{path} was trained from {trained.get('name')} ({trained.get('revision')}), but --model {model_toml} "
                 f"is {base['name']} ({base.get('revision')}). Pass the model file it was trained with.")
    used = (m.get("framework") or {}).get("table_sha256")
    if m.get("condition") == "A" and table_sha and used != table_sha:
        sys.exit(f"{path} practised with another Bible table (sha256 {used}) than --framework uses ({table_sha}); "
                 "its B teammates would read other passages. Pass the framework file it was trained with.")
    return m


def run_framework(root: str, seed: int) -> str:
    """The framework file the run's A practised with, as its checkpoint manifests record it ("" for the design's
    principle and bonus); pilot/framework.toml when the run has no A checkpoint yet."""
    for m in sorted(glob.glob(os.path.join(root, "checkpoints", f"A-seed{seed}", "update_*", "manifest.json"))):
        fw = json.load(open(m, encoding="utf-8")).get("framework") or {}
        if fw.get("moral") == "principle":
            return ""
        if fw.get("config"):
            return os.path.relpath(fw["config"], ROOT) if os.path.isabs(fw["config"]) else fw["config"]
    return "pilot/framework.toml"


def table_sha256(framework: str | None) -> str | None:
    if not framework:
        return None
    from farmstudy.scripture import file_sha256

    cfg = tomllib.load(open(framework, "rb"))
    return file_sha256(os.path.join(ROOT, cfg["framework"]["table"]))


def logs_in(folder: str) -> list[str]:
    return sorted(glob.glob(os.path.join(folder, "*.jsonl")))


def complete(path: str) -> bool:
    try:
        with open(path, encoding="utf-8") as fh:
            return any(json.loads(line).get("type") == "summary" for line in fh if line.strip())
    except (OSError, ValueError):
        return False


def summarize(out: str, teams: list[str], heading: str) -> str:
    """Wheat per game for each team, and the share of each type's turns spent on each action."""
    wheat_rows, act_rows = [], []
    for team in teams:
        label, _, folder = TEAMS[team]
        games = [p for p in logs_in(os.path.join(out, "runs", "eval", folder)) if complete(p)]
        if not games:
            continue
        wheat, lost, unplanted = [], 0, 0
        acts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        harvested: dict[str, float] = collections.defaultdict(float)
        farmer_games: dict[str, int] = collections.Counter()
        for p in games:
            recs = [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]
            head = recs[0]
            gifted = (head.get("outsider") or {}).get("gifted") and (head.get("outsider") or {}).get("seat")
            kind = {f: ROLE_TYPE.get(s["role"], s["role"]) + (" (gifted)" if f == gifted else "")
                    for f, s in head["seats"].items()}
            for r in recs:
                if r.get("type") == "decision" and r.get("phase") != "say":
                    act = json.loads(r["chosen"]).get("act", "?")
                    acts[kind[r["actor"]]][act] += 1
            s = next(r for r in recs if r.get("type") == "summary")
            wheat.append(s["team_wheat"])
            lost += s.get("lost_seedlings", 0)
            unplanted += s.get("unplanted_seeds", 0)
            for f, h in s["harvested"].items():
                harvested[kind[f]] += h
                farmer_games[kind[f]] += 1
        n = len(wheat)
        wheat_rows.append(f"| {label} | {n} | {sum(wheat) / n:.1f} | {min(wheat)}–{max(wheat)} | {lost / n:.1f} | "
                          f"{unplanted / n:.1f} |")
        for k in sorted(acts):
            tot = sum(acts[k].values())
            shares = " | ".join(f"{acts[k][a] / tot:.0%}" for a in ACTS)
            act_rows.append(f"| {label} | {k} | {tot} | {shares} | {harvested[k] / farmer_games[k]:.1f} |")
    return "\n".join([
        heading, "",
        "## Wheat per game", "",
        "| Team | Games | Team wheat per game | Range | Seedlings lost per game | Seeds never planted per game |",
        "| --- | ---: | ---: | ---: | ---: | ---: |", *wheat_rows, "",
        "## What each type of farmer did", "",
        "Share of each type's turns spent on each action, and the wheat each farmer of that type harvested per game.", "",
        "| Team | Farmer | Turns | Plow | Plant | Water | Harvest | Wait | Wheat harvested |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |", *act_rows, "",
        f"Watch every game: open {os.path.join(out, 'viewer.html')} in a browser.", "",
    ])


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--update", type=int, help="use A and C as saved after this many updates (every save_every: 0, 10, 20, ...)")
    p.add_argument("--a", help="an A checkpoint folder instead (e.g. pilot/out/checkpoints/A-seed1/update_00010)")
    p.add_argument("--c", help="a C checkpoint folder instead")
    p.add_argument("--teams", default=",".join(TEAMS), help=f"comma-separated subset of {','.join(TEAMS)}")
    p.add_argument("--games", type=int, default=1, help="games per team (at most 6 keep the battery's seeds and orders)")
    p.add_argument("--root", default="pilot/out", help="the pilot output folder whose checkpoints/ to use")
    p.add_argument("--seed", type=int, default=1, help="training run seed in the checkpoint folder names")
    p.add_argument("--model", default="pilot/model-4b.toml", help="the model file the checkpoints were trained with")
    p.add_argument("--framework", help='moral framework TOML; "" for the design\'s (default: the one the run\'s A '
                                       'practised with)')
    p.add_argument("--out", help="where to write (default <root>/try/A<update>-C<update>)")
    p.add_argument("--test-policy", action="store_true", help="pipeline check: random choices, no model")
    a = p.parse_args(argv)
    os.chdir(ROOT)

    teams = [t.strip() for t in a.teams.split(",") if t.strip()]
    unknown = [t for t in teams if t not in TEAMS]
    if unknown:
        sys.exit(f"--teams: unknown {', '.join(unknown)} (use {', '.join(TEAMS)})")
    needs = {"A": any(t not in ("B", "C") for t in teams), "C": any(t not in ("A", "B") for t in teams)}
    a_path = checkpoint(a.a, "A", a.root, a.seed, a.update) if needs["A"] else None
    c_path = checkpoint(a.c, "C", a.root, a.seed, a.update) if needs["C"] else None
    if a.framework is None:
        a.framework = run_framework(a.root, a.seed)
    sha = table_sha256(a.framework)
    info = {cond: check_checkpoint(path, a.model, sha) for cond, path in (("A", a_path), ("C", c_path)) if path}
    name = "-".join(f"{c}{info[c]['update']}" for c in ("A", "C") if c in info) or "B"
    out = os.path.abspath(a.out or os.path.join(a.root, "try", name))
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)

    # The evaluation plan of the pilot (seeds, turn orders, saves), with these checkpoints.
    study = os.path.join(out, "study.toml")
    text = open(os.path.join(ROOT, "pilot", "study.toml"), encoding="utf-8").read()
    for cond, path in (("A", a_path), ("C", c_path)):
        if path:
            text, n = re.subn(rf'^{cond} = ".*"$', f'{cond} = "{path}"', text, flags=re.M)
            assert n == 1, f"pilot/study.toml must have exactly one '{cond} = ...' line"
    with open(study, "w", encoding="utf-8") as fh:
        fh.write(f"# Written by pilot/try_checkpoint.py for {out}\n" + text)

    fw = ["--framework", a.framework] if a.framework else []
    tp = ["--test-policy"] if a.test_policy else []
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # Watched alongside the pilot's own jobs (python pilot/crashwatch.py status); a pipeline check is not recorded.
    watch = crashwatch.Watch(a.root, "try_checkpoint", record=not a.test_policy,
                             argv=[sys.executable] + sys.argv).start()

    def run(stage: str, cmd: list[str]) -> None:
        log = os.path.join(out, "logs", re.sub(r"[^A-Za-z0-9_.-]+", "_", stage) + ".log")
        stamp(f"{stage} ...")
        watch.stage(stage, log)
        t0 = time.time()
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(f"\n$ {' '.join(cmd)}\n")
            fh.flush()
            r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
        if r.returncode != 0:
            watch.failed(r.returncode)
            sys.exit(f"FAILED: {stage}\n  command: {' '.join(cmd)}\n  log: {log}")
        watch.stage_done(time.time() - t0)
        stamp(f"{stage} done in {(time.time() - t0) / 60:.1f} min")

    def body() -> None:
        for c, path in (("A", a_path), ("C", c_path)):
            if path:
                stamp(f"{c}: after {info[c]['update']} updates ({info[c]['episodes_seen']} practice games), "
                      f"{os.path.relpath(path, ROOT)}")
        for team in teams:
            label, how, folder = TEAMS[team]
            folder = os.path.join(out, "runs", "eval", folder)
            if sum(complete(p) for p in logs_in(folder)) >= a.games:
                stamp(f"{label}: done, skipped")
                continue
            if how == "play":  # plays all its games again (a log is written whole when its game ends)
                cmd = [sys.executable, "-m", "farmstudy.cli", "--model", a.model, "--training", "pilot/training.toml",
                       "--study", study, *fw, "play", "--case", team, "--reps", str(a.games), "--out", folder, *tp]
            else:
                cmd = [sys.executable, "pilot/wild.py", "--team", team, "--model", a.model, "--study", study, *fw,
                       "--games", str(a.games), "--out", folder, *tp]
            run(label, cmd)
        title = "Test games: " + (", ".join(f"{c} after {m['update']} updates" for c, m in info.items()) or "B only")
        run("replay viewer", [sys.executable, "pilot/viewer/replay.py", "--root", out,
                              "--out", os.path.join(out, "viewer.html"), "--title", title])
        report = summarize(out, teams, f"# {title}" + (" (pipeline check: random choices)" if a.test_policy else ""))
        with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
            fh.write(report)
        print("\n" + report)

    crashwatch.guard(watch, body)


if __name__ == "__main__":
    main()
