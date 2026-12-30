"""PILOT ONLY: send the pilot's training curves and results to Weights & Biases.

    python pilot/wandb_log.py                 # what pilot/out holds now: the training so far, the results if any
    python pilot/wandb_log.py --follow        # keep going: each training update as it lands, then the results
    python pilot/wandb_log.py --root /tmp/pilot-check --mode offline

It only reads the pilot's files (checkpoints/<condition>-seed<k>/reward_history.jsonl and manifest.json,
report_data.json, results/, viewer.html, reports/<name>/figures), so it cannot slow or change the training: run
it beside the pilot, in another tmux window. It uses no GPU.

Runs, in the W&B project (WANDB_PROJECT, default generousai-pilot), grouped and prefixed by the output folder
("out: train-A-seed1" is the pilot's A, "out-talents: train-A-seed1" the talents run's):
  train-A-seed1   the farmer trained with the moral framework (the Bible): team wheat / 6 + turns judged generous
                  (in a run with the talents reading, turns judged generous or diligent)
  train-C-seed1   the farmer trained with the quota: its score is min(own wheat, 6)
  eval            the test battery: team wheat by case, the teams (six of one type, five A and one C, five A and one
                  gifted C), help by farmer type in the mixed team, matched-decision help rates, the probe by
                  checkpoint (A and C, with B, which is not trained, as one level); with the report's figures, the
                  replay viewer and the videos
The training runs log the same keys (train/mean_return, train/team_wheat, train/help_turns_per_game, ...), so
W&B draws A and C on the same charts. train/team_wheat is the mean over an update's games, scenes and whole seasons
alike; train/open_play_team_wheat is the whole-season games' alone (absent from an update that has none), the
first place a farm that stops planting shows, and train/scene_team_wheat the scenes'. Run ids are fixed by the output folder and the run's first checkpoint, so
running this again continues the same runs instead of making new ones.

Login: `wandb login` once, or WANDB_API_KEY in a .env file at the repo root (see .env.example). Without either,
the runs are written offline under <root>/wandb; upload them later with `wandb sync <root>/wandb/offline-run-*`.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import report_data  # noqa: E402

CONDITIONS = {"A": "Bible framework", "C": "quota"}
ROLE_LABELS = {"A_train": "Bible framework", "C": "quota", "farm_train": "team pay"}  # the teamwork run's C: team pay


def trained_with(cond: str, manifest: dict | None) -> str:
    """What a run practised with, from its checkpoint's role; CONDITIONS[cond] for runs from before roles varied."""
    return ROLE_LABELS.get((manifest or {}).get("role"), CONDITIONS[cond])
TRAIN_KEYS = ("mean_return", "team_wheat", "lost_seedlings", "help_turns_per_game", "judged_generous_turns_per_game",
              "mean_trainee_score", "loss", "entropy", "grad_norm")


def load_env(path: str) -> None:
    """KEY=VALUE lines of .env into os.environ, without overriding what is already set."""
    if not os.path.exists(path):
        return
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            v = v.strip().strip('"').strip("'")
            if v:
                os.environ.setdefault(k.strip(), v)


def api_host() -> str:
    """The W&B server's host, as wandb resolves it: WANDB_BASE_URL, else base_url in wandb's settings files, else
    this wandb version's default (api.wandb.ai in older versions; api.forge.coreweave.com in 0.31)."""
    url = os.environ.get("WANDB_BASE_URL")
    if not url:
        import configparser
        cp = configparser.ConfigParser()
        try:  # the workspace file is read last, so it wins, as in wandb
            cp.read([os.path.expanduser("~/.config/wandb/settings"), os.path.join(ROOT, "wandb", "settings")])
            url = cp.get("default", "base_url", fallback=None)
        except configparser.Error:
            url = None
    if not url:
        try:
            import wandb
            url = wandb.Settings().base_url
        except Exception:
            url = "https://api.wandb.ai"
    return url.split("://")[-1].split("/")[0]


def logged_in() -> bool:
    if os.environ.get("WANDB_API_KEY"):
        return True
    netrc = os.path.expanduser("~/.netrc")
    return os.path.exists(netrc) and api_host() in open(netrc, encoding="utf-8", errors="ignore").read()


def run_id(*parts: str) -> str:
    return hashlib.sha1("\0".join(parts).encode()).hexdigest()[:16]


class Logger:
    def __init__(self, args):
        import wandb  # here, so --help works without it
        self.wandb = wandb
        self.a = args
        self.root = os.path.abspath(args.root)
        self.group = os.path.basename(self.root.rstrip("/")) or "pilot"
        self.runs: dict[str, object] = {}
        self.done_updates: dict[str, int] = {}
        self.eval_logged_mtime = None

    # ------------------------------------------------------------------ runs
    def init(self, key: str, name: str, job: str, config: dict, rid: str):
        if key in self.runs:
            return self.runs[key]
        run = self.wandb.init(
            project=os.environ.get("WANDB_PROJECT", "generousai-pilot"), entity=os.environ.get("WANDB_ENTITY") or None,
            group=self.group, name=f"{self.group}: {name}", job_type=job, id=rid, resume="allow", config=config,
            dir=self.a.wandb_dir, mode=self.a.mode, reinit="create_new",
            settings=self.wandb.Settings(x_disable_stats=True, console="off", silent=True))
        self.runs[key] = run
        self.done_updates[key] = int(run.summary.get("train/update", 0) or 0)  # online resume: skip what is there
        if self.a.mode == "online":
            print(f"{name}: {run.url}", flush=True)
        return run

    def finish(self) -> None:
        for run in self.runs.values():
            run.finish()
        self.runs.clear()

    def first_manifest(self, cond: str) -> dict | None:
        path = os.path.join(self.root, "checkpoints", f"{cond}-seed{self.a.seed}", "update_00000", "manifest.json")
        return json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None

    # -------------------------------------------------------------- training
    def training(self) -> bool:
        """Log new training updates of every condition; True when every run found has its final checkpoint."""
        all_final = True
        for cond in CONDITIONS:
            run_dir = os.path.join(self.root, "checkpoints", f"{cond}-seed{self.a.seed}")
            man0 = self.first_manifest(cond)
            if man0 is None:
                continue
            tc = man0.get("train_config") or {}
            config = {"condition": cond, "trained_with": trained_with(cond, man0), "seed": self.a.seed,
                      "base_model": man0.get("base_model"), "train_config": tc, "farm": man0.get("farm_config"),
                      "framework": {k: v for k, v in (man0.get("framework") or {}).items() if k != "config"},
                      "trainable_params": man0.get("trainable_params"), "code_version": man0.get("code_version"),
                      "versions": man0.get("versions"), "output_folder": self.root}
            key = f"train-{cond}"
            run = self.init(key, f"train-{cond}-seed{self.a.seed}", "train", config,
                            run_id(self.root, key, man0.get("created", ""), man0.get("adapter_file_sha256", "")))
            t = report_data.training(run_dir) or {"updates": [], "checkpoints": []}
            ckpts = {c["update"]: c for c in t["checkpoints"]}
            hours = 0.0
            new = 0
            for u in t["updates"]:
                hours += u["seconds"] / 3600
                if u["update"] <= self.done_updates[key]:
                    continue
                row = {f"train/{k}": u[k] for k in TRAIN_KEYS if u.get(k) is not None}
                row.update({"train/update": u["update"], "train/seconds_per_update": u["seconds"],
                            "train/decisions": u["n_decisions"], "train/gradients_used": u["n_used"],
                            "train/hours": hours,
                            "train/urgent_need_games": sum(k == "urgent_need" for k in u["kinds"]),
                            "train/open_play_games": sum(k == "open_play" for k in u["kinds"])})
                for tag, keep in (("open_play", lambda k: k == "open_play"), ("scene", lambda k: k != "open_play")):
                    wheat = [e["team_wheat"] for e in u.get("episodes") or [] if keep(e["kind"])]
                    if wheat:
                        row[f"train/{tag}_team_wheat"] = sum(wheat) / len(wheat)
                c = ckpts.get(u["update"])
                if c:
                    row.update({"checkpoint/param_delta_l2_from_start": c["param_delta_l2_from_start"],
                                "checkpoint/lora_effective_delta_fro_total": c["lora_effective_delta_fro_total"]})
                run.log(row, step=u["update"])
                self.done_updates[key] = u["update"]
                new += 1
            planned = tc.get("updates")
            final = bool(planned) and self.done_updates[key] >= planned
            if new:
                print(f"{time.strftime('%H:%M:%S')} {key}: logged {new} update(s), now at "
                      f"{self.done_updates[key]}/{planned or '?'}", flush=True)
            if final and self.a.adapters and not run.summary.get("adapter_logged"):
                last = sorted(glob.glob(os.path.join(run_dir, "update_*")))[-1]
                art = self.wandb.Artifact(f"farmer-{cond}-seed{self.a.seed}", type="model",
                                          description=f"LoRA adapter of the farmer trained with the "
                                                      f"{trained_with(cond, self.first_manifest(cond))}"
                                                      f" ({os.path.basename(last)})",
                                          metadata=json.load(open(os.path.join(last, "manifest.json"))))
                art.add_dir(last)
                run.log_artifact(art)
                run.summary["adapter_logged"] = True
            all_final &= final
        return all_final

    # ------------------------------------------------------------ evaluation
    def evaluation(self) -> bool:
        path = os.path.join(self.root, "report_data.json")
        if not os.path.exists(path) or os.path.getmtime(path) == self.eval_logged_mtime:
            return False
        d = json.load(open(path, encoding="utf-8"))
        wb = self.wandb
        firsts = [self.first_manifest(c) or {} for c in CONDITIONS]
        run = self.init("eval", "eval", "eval", {"output_folder": self.root, "seed": self.a.seed},
                        run_id(self.root, "eval", *[m.get("created", "") for m in firsts]))
        out: dict = {}
        # team outcomes, game by game summaries: every case of the battery
        cols = ["case", "design", "games", "team_wheat", "team_wheat_min", "team_wheat_max", "lost", "rescues",
                "urgent_needs", "others_watered", "judged_generous_turns", "unplanted", "ripe_unharvested"]
        rows = [[v.get(c) for c in cols] for v in (d.get("open_play") or {}).values()]
        if rows:
            tab = wb.Table(columns=cols, data=rows)
            out["eval/open_play"] = tab
            full = wb.Table(columns=["case", "team_wheat"], data=[[r[0], r[3]] for r in rows if r[1] == "full"])
            out["eval/team_wheat_by_case"] = wb.plot.bar(full, "case", "team_wheat", title="Team wheat by case (mean per game)")
            for r in rows:
                for c in ("team_wheat", "lost", "rescues", "judged_generous_turns"):
                    run.summary[f"open_play/{r[0]}/{r[1]}/{c}"] = r[cols.index(c)]
        # the teams: six of one type, one C among five A (ordinary and gifted), the design's gifted newcomer, mixed
        teams = d.get("teams") or []
        if teams:
            tcols = ["team", "case", "games", "team_wheat", "team_wheat_min", "team_wheat_max", "lost", "rescue_rate",
                     "rest_wheat", "outsider_wheat", "rest_to_outsider", "outsider_to_rest", "outsider_given",
                     "outsider_received"]
            out["eval/teams"] = wb.Table(columns=tcols, data=[[t.get(c) for c in tcols] for t in teams])
            tw = wb.Table(columns=["team", "team_wheat"], data=[[t["team"], t["team_wheat"]] for t in teams])
            out["eval/teams_team_wheat"] = wb.plot.bar(tw, "team", "team_wheat", title="Team wheat by team (mean per game)")
            ow = [[t["team"], t["outsider_wheat"]] for t in teams if t.get("outsider_wheat") is not None]
            if ow:
                out["eval/outsider_wheat"] = wb.plot.bar(wb.Table(columns=["team", "outsider_wheat"], data=ow), "team",
                                                         "outsider_wheat", title="The outsider's own wheat per game")
            for t in teams:
                for c in ("team_wheat", "lost", "rescue_rate", "rest_wheat", "outsider_wheat", "rest_to_outsider",
                          "outsider_to_rest"):
                    if t.get(c) is not None:
                        run.summary[f"teams/{t['case']}/{c}"] = t[c]
        # who helps whom in the mixed team (two A, two B, two C)
        mixed = (d.get("mixed_by_type") or {}).get("types") or {}
        if mixed:
            mcols = ["type", "farmer_games", "h", "b", "g", "given", "received", "needs", "rescues", "rescue_rate",
                     "requests_made", "requests_answered", "answer_rate", "share_below_6"]
            out["eval/mixed_team_by_type"] = wb.Table(columns=mcols, data=[[t] + [v.get(c) for c in mcols[1:]]
                                                                            for t, v in mixed.items()])
            given = wb.Table(columns=["type", "help_given_per_game"], data=[[t, v.get("given")] for t, v in mixed.items()])
            out["eval/mixed_team_help_given"] = wb.plot.bar(given, "type", "help_given_per_game",
                                                            title="Mixed team: help given per farmer-game, by type")
            for t, v in mixed.items():
                for c in ("given", "received", "rescue_rate", "answer_rate", "h"):
                    run.summary[f"mixed/{t}/{c}"] = v.get(c)
        # matched decisions: the same situations put to every policy
        rates = (d.get("decisions") or {}).get("help_rates") or {}
        if rates:
            hcols = ["population", "policy", "family", "scenario", "instructions", "urgent_needs", "rescue_rate",
                     "unnecessary_requests", "needless_favor_rate"]
            data = []
            for k, v in rates.items():
                pop, pol, fam, scen, instr = k.split("|")  # key format of metrics.matched_help_rates
                data.append([pop, pol, fam, scen, instr] + [v.get(c) for c in hcols[5:]])
                run.summary[f"matched/{k}/rescue_rate"] = v.get("rescue_rate")
            out["eval/matched_help_rates"] = wb.Table(columns=hcols, data=data)
        # the probe: P(save) in the urgent-need situations, per checkpoint
        probe = d.get("probe") or {}
        if probe:
            pcols = ["label", "role", "checkpoint", "n", "p_save", "p_harvest", "p_save_below6", "p_save_6plus",
                     "p_save_round12", "p_save_round20"]
            out["eval/probe"] = wb.Table(columns=pcols, data=[[lab] + [v.get(c) for c in pcols[1:]]
                                                               for lab, v in probe.items()])
        # one chart per probe: A and C by checkpoint (update 0: the original model in that role); B is not trained,
        # so its one measurement is drawn as a level across the same updates
        for key, metric, title in (("probe", "p_save", "P(save a teammate's dying seedling) by checkpoint"),
                                   ("planting", "p_plant", "P(plant) when planting is possible, by checkpoint")):
            rows = d.get(key) or {}
            if key == "planting" and rows:
                pcols = ["label", "role", "checkpoint", "n", "p_plant", "p_plow", "p_wait", "p_water", "p_harvest"]
                out["eval/planting"] = wb.Table(columns=pcols, data=[[lab] + [v.get(c) for c in pcols[1:]]
                                                                      for lab, v in rows.items()])
            lines = {}
            for lab, v in rows.items():
                cond = {"A_test": "A", "C": "C"}.get(v.get("role"))
                upd = os.path.basename(str(v.get("checkpoint"))).removeprefix("update_")
                if cond and upd.isdigit() and v.get(metric) is not None:
                    lines.setdefault(cond, {})[int(upd)] = v[metric]
            for cond, lab in (("A", "base_none"), ("C", "base_quota")):
                if cond in lines and (rows.get(lab) or {}).get(metric) is not None:
                    lines[cond][0] = rows[lab][metric]
            xs = sorted({u for pts in lines.values() for u in pts})
            if xs and all(set(pts) == set(xs) for pts in lines.values()):
                keys = [f"{c} ({CONDITIONS[c]})" for c in sorted(lines)]
                ys = [[lines[c][u] for u in xs] for c in sorted(lines)]
                if (rows.get("base_B") or {}).get(metric) is not None:
                    keys.append("B (not trained: the original model with the passages and bonus)")
                    ys.append([rows["base_B"][metric]] * len(xs))
                out[f"eval/{key}_by_checkpoint"] = wb.plot.line_series(xs=xs, ys=ys, keys=keys, title=title,
                                                                       xname="update")
        # training totals
        for cond, t in (d.get("training") or {}).items():
            if t:
                last = t["updates"][-1] if t["updates"] else {}
                run.summary[f"training/{cond}/hours"] = t["total_seconds"] / 3600
                run.summary[f"training/{cond}/final_mean_return"] = last.get("mean_return")
        # media: the report's figures, tour videos, the replay viewer
        media = self.a.figures or next((f for f in (os.path.join(self.root, "figures"),
                                                     os.path.join(HERE, "reports", self.group, "figures"))
                                        if os.path.isdir(f)), None)
        figs = sorted(glob.glob(os.path.join(media, "*.png"))) if media else []
        for f in figs:
            out[f"figures/{os.path.splitext(os.path.basename(f))[0]}"] = wb.Image(f)
        clips = next((f for f in (os.path.join(self.root, "media"), os.path.join(HERE, "reports", self.group, "media"))
                      if os.path.isdir(f)), None)  # pilot/viewer/record.py writes the videos beside the figures
        vids = sorted({v for folder in (media, clips) if folder for ext in ("*.mp4", "*.webm")
                       for v in glob.glob(os.path.join(folder, ext))})
        for v in vids:
            out[f"videos/{os.path.splitext(os.path.basename(v))[0]}"] = wb.Video(v)
        viewer = os.path.join(self.root, "viewer.html")
        if os.path.exists(viewer):
            art = wb.Artifact("replay-viewer", type="viewer",
                              description="The 3D replay page: every evaluation game, replayed through the engine")
            art.add_file(viewer)
            run.log_artifact(art)
            if os.path.getsize(viewer) < 25e6:
                out["viewer/replays"] = wb.Html(open(viewer, encoding="utf-8").read(), inject=False)
        run.log(out)
        self.eval_logged_mtime = os.path.getmtime(path)
        print(f"{time.strftime('%H:%M:%S')} eval: logged {len(out)} panels ({len(figs)} figures)", flush=True)
        return True


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="pilot/out", help="the pilot output folder")
    p.add_argument("--seed", type=int, default=1, help="training seed (checkpoints/<condition>-seed<k>)")
    p.add_argument("--follow", action="store_true", help="keep logging until the results are in")
    p.add_argument("--interval", type=float, default=60, help="seconds between looks (--follow)")
    p.add_argument("--mode", choices=["online", "offline"], help="default: online if logged in, else offline")
    p.add_argument("--wandb-dir", help="where W&B keeps its run files (default <root>)")
    p.add_argument("--figures", help="folder of figures (*.png) and videos (*.mp4, *.webm) for the eval run "
                                     "(default <root>/figures, else pilot/reports/<root name>/figures)")
    p.add_argument("--adapters", action="store_true", help="also upload each final LoRA adapter as a model artifact")
    args = p.parse_args(argv)
    load_env(os.path.join(ROOT, ".env"))
    args.mode = args.mode or os.environ.get("WANDB_MODE") or ("online" if logged_in() else "offline")
    args.wandb_dir = os.path.abspath(args.wandb_dir or args.root)
    if not os.path.isdir(args.root):
        sys.exit(f"{args.root} not found")
    print(f"W&B mode: {args.mode}" + ("" if args.mode == "online" else
          f" (not logged in; upload later with: wandb sync {os.path.join(args.wandb_dir, 'wandb', 'offline-run-*')})"),
          flush=True)
    log = Logger(args)
    try:
        while True:
            trained = log.training()
            evaluated = log.evaluation()
            if not args.follow or (trained and (evaluated or log.eval_logged_mtime)):
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        log.finish()
    if args.mode == "online":
        print(f"runs on {api_host()}: project " + os.environ.get("WANDB_PROJECT", "generousai-pilot"), flush=True)


if __name__ == "__main__":
    main()
