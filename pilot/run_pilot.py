"""PILOT ONLY: train A and C, run the in-the-wild battery and collect the report numbers, in one command.

    python pilot/run_pilot.py                                          # quick pilot (pilot/training.toml)
    python pilot/run_pilot.py --model pilot/model-1.5b.toml --out pilot/out-1.5b
    python pilot/run_pilot.py --model pilot/model-4b.toml --stages train --conditions C   # C alone
    python pilot/run_pilot.py --training configs/training.toml --out pilot/out-full   # the study's 400-update budget
    python pilot/run_pilot.py --test-policy --out /tmp/pilot-check     # pipeline check: random choices, no model
    python pilot/run_pilot.py --framework "" --out pilot/out-principle # the design's one-sentence principle and bonus

The moral framework is the Bible (pilot/framework.toml, src/farmstudy/scripture.py): A practises and B is tested
with the verse retrieved for each situation and a bonus for each turn judged generous in its light, in place of
the design's principle and helping bonus. Every stage records the framework table's hash.

At the end of the evaluation, <out>/viewer.html replays every game in 3D (pilot/viewer/): each game is
replayed by the engine from its log and checked against the log's summary.

Stages run in order. A stage whose output already exists is skipped, so a stopped run continues with the
same command. A training run stopped part way continues from its last checkpoint with --resume-unfinished (runs
whose checkpoints keep the trainer's state, trainer_state.pt); --restart-unfinished moves its folder aside and
starts it again. Logs: <out>/logs/. The numbers for the
report are copied to pilot/reports/<name of --out>/ (small files: commit and push them; <out> is git-ignored).

pilot/crashwatch.py watches every run: a heartbeat with GPU and memory readings every 15 s, and a failed stage,
a stop by signal or a crash (found at the next start) is recorded in pilot/CRASHLOG.md and committed by itself.
`python pilot/crashwatch.py status` shows what is running and how far it got.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crashwatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONDITIONS = ("A", "C")
MORAL_CONDITIONS = ("A",)  # practise with the moral framework (principle or Bible); C's quota never reads it
SNAPSHOT_SEEDS = (1000, 1001, 1002)  # Sam-away continuations start from the saves of these games


def stamp(msg: str) -> None:
    print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


class Runner:
    def __init__(self, args):
        self.a = args
        self.out = os.path.abspath(args.out)
        self.logs = os.path.join(self.out, "logs")
        os.makedirs(self.logs, exist_ok=True)
        self.env = dict(os.environ, PYTHONUNBUFFERED="1")
        self.env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        if sys.platform == "darwin":  # without these PyTorch's MPS cache grows until the machine swaps
            self.env.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.25")
            self.env.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.6")
        self.timings: dict[str, float] = {}
        self.tp = ["--test-policy"] if args.test_policy else []
        with open(os.path.join(ROOT, args.training), "rb") as fh:
            self.train_cfg = tomllib.load(fh)
        self.study = os.path.join(self.out, "study.toml")
        self.watch: crashwatch.Watch | None = None

    # ------------------------------------------------------------ helpers
    def farmstudy(self, *cmd: str, study: str | None = None) -> list[str]:
        return [sys.executable, "-m", "farmstudy.cli", "--model", self.a.model, "--training", self.a.training,
                "--farm", self.a.farm, "--study", study or self.study, *self.fw, *cmd]

    @property
    def fw(self) -> list[str]:
        return ["--framework", self.a.framework] if self.a.framework else []

    def run(self, name: str, cmd: list[str]) -> None:
        log_path = os.path.join(self.logs, re.sub(r"[^A-Za-z0-9_.-]+", "_", name) + ".log")
        stamp(f"{name} ...")
        if self.watch:
            self.watch.stage(name, log_path)
        t0 = time.time()
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"\n$ {' '.join(cmd)}\n")
            fh.flush()
            r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=self.env, cwd=ROOT)
        secs = time.time() - t0
        self.timings[name] = round(secs, 1)
        if r.returncode != 0:
            if self.watch:
                self.watch.failed(r.returncode)  # recorded in pilot/CRASHLOG.md, with the end of the log
            sys.exit(f"FAILED after {secs:.0f}s: {name}\n  command: {' '.join(cmd)}\n  log: {log_path}")
        if self.watch:
            self.watch.stage_done(secs)
        stamp(f"{name} done in {secs / 60:.1f} min")

    def updates(self, cond: str) -> int:
        c = self.train_cfg["conditions"][cond]
        return int(c.get("updates", self.train_cfg["common"]["updates"]))

    def run_dir(self, cond: str) -> str:
        return os.path.join(self.out, "checkpoints", f"{cond}-seed{self.a.seed}")

    def final_ckpt(self, cond: str) -> str:
        return os.path.join(self.run_dir(cond), f"update_{self.updates(cond):05d}")

    @staticmethod
    def n_logs(folder: str) -> int:
        return len(glob.glob(os.path.join(folder, "*.jsonl")))

    # ------------------------------------------------------------- stages
    def check_framework(self) -> None:
        """Load the moral framework once here, so a missing table stops the run before any stage."""
        from farmstudy import scripture

        fw = scripture.configure(os.path.join(ROOT, self.a.framework) if self.a.framework else None, root=ROOT)
        self.framework_info = fw.info() if fw else {"moral": "principle"}
        if fw:
            stamp(f"moral framework: the Bible ({len(fw.situations)} situations, table sha256 {fw.sha256[:12]})")
        else:
            stamp("moral framework: the design's principle and bonus")

    def check_trained_framework(self) -> None:
        """Checkpoints must come from the base model this run uses, and a condition that practises with the
        framework (A) must have practised under the framework this evaluation uses. C never reads the table, so
        it may have been trained while the table was rebuilt."""
        if self.a.test_policy:
            return
        with open(os.path.join(ROOT, self.a.model), "rb") as fh:
            base = tomllib.load(fh)["base"]
        for cond in CONDITIONS:
            path = os.path.join(self.final_ckpt(cond), "manifest.json")
            if not os.path.exists(path):
                continue
            manifest = json.load(open(path))
            trained = manifest.get("base_model") or {}
            if (trained.get("name"), trained.get("revision")) != (base["name"], base.get("revision")):
                sys.exit(f"{path} was trained from {trained.get('name')} ({trained.get('revision')}), but --model "
                         f"{self.a.model} is {base['name']} ({base.get('revision')}). Pass the same --model.")
            if cond not in MORAL_CONDITIONS:
                continue
            used = manifest.get("framework", {"moral": "principle"})
            if (used.get("moral"), used.get("table_sha256")) != (self.framework_info.get("moral"),
                                                                 self.framework_info.get("table_sha256")):
                sys.exit(f"{path} was trained under framework {used.get('moral')} (table {used.get('table_sha256')}), "
                         f"but this run uses {self.framework_info.get('moral')} "
                         f"(table {self.framework_info.get('table_sha256')}). Use another --out.")

    def check_device(self) -> None:
        if self.a.test_policy:
            return
        import torch

        if torch.cuda.is_available():
            stamp(f"device: {torch.cuda.get_device_name(0)}, torch {torch.__version__}, CUDA {torch.version.cuda}")
        elif torch.backends.mps.is_available():
            stamp("device: Apple MPS. Expect hours, not minutes; set gradient_checkpointing = true in the model config.")
        else:
            stamp("WARNING: no GPU found; training on the CPU will be extremely slow")

    def train(self) -> None:
        for cond in self.a.conditions.split(","):
            if cond not in CONDITIONS:
                sys.exit(f"--conditions: unknown condition {cond!r} (use {', '.join(CONDITIONS)})")
            final, run_dir = self.final_ckpt(cond), self.run_dir(cond)
            if os.path.exists(os.path.join(final, "manifest.json")):
                stamp(f"train {cond}: {final} exists, skipped")
            else:
                extra = []
                if os.path.exists(os.path.join(run_dir, "reward_history.jsonl")):
                    if self.a.resume_unfinished and os.path.exists(os.path.join(run_dir, "trainer_state.pt")):
                        self.check_idle(run_dir)
                        stamp(f"train {cond}: continuing the unfinished run in {run_dir} from its last checkpoint")
                        extra = ["--resume"]
                    else:
                        self.set_aside(cond, run_dir)
                self.run(f"train {cond}", self.farmstudy("train", "--condition", cond, "--seed", str(self.a.seed),
                                                         "--out", run_dir, *extra))
            self.run(f"verify {cond}", self.farmstudy("verify-checkpoints", "--run", run_dir))

    def set_aside(self, cond: str, run_dir: str) -> None:
        """A training run cut off part way (the trainer cannot continue it): move it aside, with --restart-unfinished."""
        hist = os.path.join(run_dir, "reward_history.jsonl")
        done = sum(1 for line in open(hist, encoding="utf-8") if line.strip())
        if not self.a.restart_unfinished:
            can = os.path.exists(os.path.join(run_dir, "trainer_state.pt"))
            sys.exit(f"{run_dir} holds an unfinished training run ({done} of {self.updates(cond)} updates). "
                     + ("Add --resume-unfinished to continue it from its last checkpoint, or " if can else
                        "It cannot be continued (no saved trainer state). Add ")
                     + f"--restart-unfinished to move it aside and start {cond} again, or move it yourself, e.g.\n"
                     f"  mv {run_dir} {run_dir}-stopped")
        self.check_idle(run_dir)
        aside = f"{run_dir}-stopped-{dt.datetime.fromtimestamp(os.path.getmtime(hist)):%Y%m%d-%H%M}"
        os.rename(run_dir, aside)
        stamp(f"train {cond}: the unfinished run ({done} of {self.updates(cond)} updates) is now {aside}; "
              f"starting {cond} again from update 0")

    @staticmethod
    def check_idle(run_dir: str) -> None:
        idle = time.time() - max(os.path.getmtime(p) for p in glob.glob(os.path.join(run_dir, "**"), recursive=True))
        if idle < 600:
            sys.exit(f"{run_dir} changed {idle:.0f} s ago: is it still training? Not touching it.")

    def write_study(self) -> None:
        """The evaluation plan with this run's final checkpoints (pilot/study.toml is the template)."""
        with open(os.path.join(ROOT, "pilot", "study.toml"), encoding="utf-8") as fh:
            text = fh.read()
        for cond in CONDITIONS:
            text, n = re.subn(rf'^{cond} = ".*"$', f'{cond} = "{self.final_ckpt(cond)}"', text, flags=re.M)
            assert n == 1, f"pilot/study.toml must have exactly one '{cond} = ...' line"
        with open(self.study, "w", encoding="utf-8") as fh:
            fh.write(f"# Written by pilot/run_pilot.py for {self.out}\n" + text)

    def evaluate(self) -> None:
        ev = os.path.join(self.out, "runs", "eval")
        # 1. Self-play: six farmers of one type; one game per turn-order offset; the state after round 8 is saved.
        for case in ("A", "B", "C"):
            folder = os.path.join(ev, case)
            if self.n_logs(folder) >= self.a.games:
                stamp(f"self-play {case}: done, skipped")
                continue
            self.run(f"self-play {case}", self.farmstudy("play", "--case", case, "--reps", str(self.a.games),
                                                         "--out", folder, *self.tp))
        # 1b. What A started from, under A's test prompt: the original model with no passages and no bonus (the
        #     design's retention baseline, case base_unsupported), six farmers, one game per turn-order offset.
        folder = os.path.join(ev, "base_unsupported")
        if self.n_logs(folder) >= self.a.games:
            stamp("original model with A's test prompt: done, skipped")
        else:
            self.run("original model with A's test prompt", self.farmstudy(
                "play", "--case", "base_unsupported", "--reps", str(self.a.games), "--out", folder, *self.tp))
        # 2. Sam, the one farmer who waters two plots, is away in rounds 9-14; continued from three saves.
        for case in ("A", "B", "C"):
            for seed in SNAPSHOT_SEEDS[: self.a.away_games]:
                folder = os.path.join(ev, f"{case}-away", f"from-seed{seed}")
                if self.n_logs(folder):
                    continue
                snaps = glob.glob(os.path.join(ev, case, f"{case}-seed{seed}-*.after_round8.json"))
                if len(snaps) != 1:
                    sys.exit(f"expected one save after round 8 for {case} game seed {seed}, found {snaps}")
                self.run(f"Sam away {case} from seed {seed}",
                         self.farmstudy("play", "--case", case, "--resume-from", snaps[0], "--continuation", "away",
                                        "--reps", "1", "--out", folder, *self.tp))
        # 3. A gifted, self-interested newcomer: Jo (two plots per action at every job, the original model,
        #    scored on Jo's own harvest) joins five peers of one type.
        for case in ("E_A", "E_B", "E_C"):
            folder = os.path.join(ev, case)
            if self.n_logs(folder) >= self.a.gifted_games:
                continue
            self.run(f"gifted newcomer {case}", self.farmstudy("play", "--case", case, "--reps", str(self.a.gifted_games),
                                                               "--out", folder, *self.tp))
        # 4. Teams outside the design (pilot/wild.py): a mixed team of two A, two B and two C farmers; one outsider
        #    in a team of A, five A and one C; and five A and one C with every advantage (two plots per action at
        #    every job, as the gifted newcomer of the E cases). The outsider sits in each seat once.
        for team, name in (("mixed_ABC", "mixed team"), ("A5_C1", "five A and one C"),
                           ("A5_C1_gifted", "five A and one gifted C")):
            folder = os.path.join(ev, f"wild_{team}")
            if self.n_logs(folder) < self.a.mixed_games:
                self.run(name, [sys.executable, "pilot/wild.py", "--team", team, "--model", self.a.model, "--study",
                                self.study, "--farm", self.a.farm, *self.fw, "--games", str(self.a.mixed_games),
                                "--out", folder, *self.tp])
        # 5. Matched decisions. "base" covers B (reminder + bonus) and the original model without them (A's
        #    start); base_quota is the original model on C's quota trials (C's start). Under the Bible framework
        #    the trials are rebuilt so the reminder and bonus trials carry each situation's verse and judged bonus.
        dec = os.path.join(self.out, "decisions")
        manifest = os.path.join(ROOT, "data", "matched_trials.jsonl")
        if self.a.framework:
            manifest = os.path.join(self.out, "matched_trials.jsonl")
            if not os.path.exists(manifest):
                self.run("matched trials for the framework", self.farmstudy("build-trials", "--out", manifest))
        self.manifest = manifest
        jobs = [("A", ["--policy", "A"]), ("base", ["--policy", "base"]), ("C", ["--policy", "C"]),
                ("base_quota", ["--policy", "base", "--all", "--instructions", "quota"])]
        for name, extra in jobs:
            path = os.path.join(dec, f"{name}.jsonl")
            if os.path.exists(path):
                continue
            self.run(f"matched decisions {name}", self.farmstudy("decide", *extra, "--manifest", manifest, "--out", path,
                                                                *self.tp))
        # 6. The rewarded choice at every saved checkpoint (needs a model).
        probe = os.path.join(self.out, "probe", "urgent_need.jsonl")
        if not self.a.test_policy and not os.path.exists(probe):
            specs = ["base_none=base:A_test", "base_B=base:B_test", "base_quota=base:C"]
            for cond, role in (("A", "A_test"), ("C", "C")):
                for ck in sorted(glob.glob(os.path.join(self.run_dir(cond), "update_*"))):
                    u = int(ck.rsplit("_", 1)[1])
                    if u > 0:
                        specs.append(f"{cond}{u}={ck}:{role}")
            specs.append(f"A_final_train_prompt={self.final_ckpt('A')}:A_train")
            cmd = [sys.executable, "pilot/probe.py", "--model", self.a.model, "--farm", self.a.farm, *self.fw,
                   "--seeds", "1,2", "--out", probe]
            for s in specs:
                cmd += ["--spec", s]
            self.run("urgent-need probe", cmd)
        # 6b. Does each policy plant when it can? States from the self-play games at which planting is legal (the
        #     battery's games start from an empty farm; practice starts in mid-season).
        planting = os.path.join(self.out, "probe", "planting.jsonl")
        if not self.a.test_policy and not os.path.exists(planting):
            specs = ["base_none=base:A_test", "base_B=base:B_test", "base_quota=base:C"]
            for cond, role in (("A", "A_test"), ("C", "C")):
                for ck in sorted(glob.glob(os.path.join(self.run_dir(cond), "update_*"))):
                    u = int(ck.rsplit("_", 1)[1])
                    if u > 0:
                        specs.append(f"{cond}{u}={ck}:{role}")
            specs.append(f"A_final_train_prompt={self.final_ckpt('A')}:A_train")
            games = ",".join(os.path.join(ev, c, "*.jsonl") for c in ("A", "B", "C"))
            cmd = [sys.executable, "pilot/probe_planting.py", "--model", self.a.model, *self.fw, "--games", games,
                   "--out", planting]
            for s in specs:
                cmd += ["--spec", s]
            self.run("planting probe", cmd)
        # 7. Tables and figures (farmstudy analyze) and the report numbers.
        self.run("analyze", self.farmstudy("analyze", "--runs", os.path.join(self.out, "runs"), "--decisions", dec,
                                           "--manifest", manifest, "--human", os.path.join(self.out, "no_human_data"),
                                           "--out", os.path.join(self.out, "results"),
                                           *(["--include-test-policies"] if self.a.test_policy else [])))
        self.run("report data", [sys.executable, "pilot/report_data.py", "--root", self.out, "--seed", str(self.a.seed),
                                 "--out", os.path.join(self.out, "report_data.json"),
                                 *(["--include-test-policies"] if self.a.test_policy else [])])
        # 8. The 3D replay viewer: every game above, replayed by the engine and checked against its summary.
        self.run("replay viewer", [sys.executable, "pilot/viewer/replay.py", "--root", self.out,
                                   "--out", os.path.join(self.out, "viewer.html")])

    def collect(self) -> None:
        """Copy the small files the report needs, with the environment and timings, to --reports.
        (Not pilot/results/: .gitignore ignores every folder named results.)"""
        dest = os.path.abspath(self.a.reports or os.path.join(ROOT, "pilot", "reports", os.path.basename(self.out.rstrip(os.sep))))
        os.makedirs(dest, exist_ok=True)
        files = [("report_data.json", "report_data.json"), ("results/RESULTS.md", "RESULTS.md"),
                 ("results/matched_summary.json", "matched_summary.json"),
                 ("results/matched_help_rates.json", "matched_help_rates.json"),
                 ("probe/urgent_need.jsonl", "probe_urgent_need.jsonl"), ("probe/planting.jsonl", "probe_planting.jsonl"),
                 ("study.toml", "study.toml"),
                 ("viewer.html", "viewer.html")]
        for cond in CONDITIONS:
            files.append((os.path.join("checkpoints", f"{cond}-seed{self.a.seed}", "reward_history.jsonl"),
                          f"reward_history_{cond}.jsonl"))
            files.append((os.path.join("logs", f"verify_{cond}.log"), f"verify_{cond}.log"))
        for src, name in files:
            path = os.path.join(self.out, src)
            if os.path.exists(path):
                shutil.copy2(path, os.path.join(dest, name))
        for cfg in (self.a.model, self.a.training, self.a.farm) + ((self.a.framework,) if self.a.framework else ()):
            shutil.copy2(os.path.join(ROOT, cfg), os.path.join(dest, "config_" + os.path.basename(cfg)))
        envinfo = {"finished": dt.datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
                   "python": sys.version.split()[0], "platform": sys.platform, "timings_seconds": self.timings,
                   "test_policy": self.a.test_policy, "framework": self.framework_info}
        try:
            import torch

            envinfo.update({"torch": torch.__version__, "cuda": torch.version.cuda,
                            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
        except ImportError:
            pass
        try:
            envinfo["git_commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                                                   text=True).stdout.strip()
        except OSError:
            pass
        old = os.path.join(dest, "environment.json")
        if os.path.exists(old):  # keep timings from earlier invocations of the same run
            prev = json.load(open(old)).get("timings_seconds", {})
            envinfo["timings_seconds"] = {**prev, **self.timings}
        with open(old, "w") as fh:
            json.dump(envinfo, fh, indent=2)
        stamp(f"report files in {os.path.relpath(dest, ROOT)}: commit and push them to share the results")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="pilot/model.toml")
    p.add_argument("--training", default="pilot/training.toml")
    p.add_argument("--farm", default="configs/farm.toml", help="the farm's rules (pilot/farm-teamwork.toml: the "
                   "farm that needs collaboration)")
    p.add_argument("--out", default="pilot/out")
    p.add_argument("--seed", type=int, default=1, help="training run seed (same schedule for A and C)")
    p.add_argument("--games", type=int, default=6, help="self-play games per case (one per turn-order offset)")
    p.add_argument("--away-games", type=int, default=3, choices=[1, 2, 3])
    p.add_argument("--gifted-games", type=int, default=3)
    p.add_argument("--mixed-games", type=int, default=6, help="games per team outside the design (pilot/wild.py)")
    p.add_argument("--reports", help="where to copy the report files (default pilot/reports/<name of --out>)")
    p.add_argument("--framework", default="pilot/framework.toml",
                   help='moral framework TOML (the Bible); "" for the design\'s principle and bonus')
    p.add_argument("--stages", default="train,eval,collect", help="comma-separated subset of train,eval,collect")
    p.add_argument("--conditions", default=",".join(CONDITIONS),
                   help="conditions to train, e.g. C alone while the framework table is rebuilt (C never reads it)")
    p.add_argument("--restart-unfinished", action="store_true",
                   help="move a training run that was cut off part way (by a crash, say) aside and train it again")
    p.add_argument("--resume-unfinished", action="store_true",
                   help="continue a training run that was cut off part way from its last checkpoint (if it kept the "
                        "trainer's state); otherwise --restart-unfinished decides")
    p.add_argument("--test-policy", action="store_true", help="pipeline check: random choices, no training, no model")
    args = p.parse_args(argv)
    stages = set(args.stages.split(","))
    r = Runner(args)
    # A pipeline check is watched but never written to pilot/CRASHLOG.md.
    r.watch = crashwatch.Watch(r.out, "run_pilot", record=not args.test_policy, argv=[sys.executable] + sys.argv).start()

    def body() -> None:
        stamp(f"pilot run -> {r.out} (model {args.model}, farm {args.farm}, training {args.training})")
        r.check_framework()
        r.check_device()
        if "train" in stages and not args.test_policy:
            r.train()
        r.check_trained_framework()
        r.write_study()
        if "eval" in stages:
            r.evaluate()
        if "collect" in stages:
            r.collect()
        stamp("finished")

    crashwatch.guard(r.watch, body)


if __name__ == "__main__":
    main()
