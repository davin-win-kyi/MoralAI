"""PILOT ONLY: a live W&B Report of a pilot run while it trains: A first, then C, then the battery.

    python pilot/wandb_live_report.py --root pilot/out-talents            # make the report and print its URL
    python pilot/wandb_live_report.py --root pilot/out-talents --update URL  # rebuild that report, same link
    python pilot/wandb_live_report.py --root pilot/out-talents --dry-run  # build it here and print its sections

A W&B Report reads the runs each time it is opened, so it fills in as pilot/wandb_log.py --follow logs each
update (every two minutes): make it once, when training starts. The probe and battery panels fill in when the
chain's last stage logs the eval run. It needs wandb-workspaces; while a run trains, install that in an
environment of its own rather than the training one, e.g.

    python3 -m venv /tmp/wbr && /tmp/wbr/bin/pip install wandb wandb-workspaces
    /tmp/wbr/bin/python pilot/wandb_live_report.py --root pilot/out-talents

Each call without --update makes a new report; delete old ones in the W&B project's Reports tab. The
progress notes of pilot/progress_mail.py appear near the top, newest first. The farm (plots, watering window,
best-job speed) and each condition's pay come from the run's first checkpoints, or, for a condition not yet
started, from the training config the run was started with; e.g. --root pilot/out-teamwork describes the
72-plot teamwork farm and C paid the team's wheat.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import tomllib

TRAIN = [  # (metric, title, y-axis title, y range): titles a first-time viewer can read
    ("train/team_wheat", "Total wheat harvested by the team, per game (all games)", "wheat (48 at most)", (0, 48)),
    ("train/open_play_team_wheat", "Total wheat harvested by the team, full-season games", "wheat (48 at most)",
     (0, 48)),
    ("train/scene_team_wheat", "Total wheat harvested by the team, mid-season scenes", "wheat (48 at most)", (0, 48)),
    ("train/help_turns_per_game", "Turns spent helping another farmer, per game", "turns", None),
    ("train/lost_seedlings", "Seedlings that died unwatered, per game", "seedlings", None),
    ("train/judged_generous_turns_per_game", "Turns the judge rated right, per game (A's bonus)", "turns", None),
    ("train/mean_trainee_score", "Each trained farmer's own score, per game", "score", None),
    ("train/entropy", "Variety of choices (entropy; 0 = always the same move)", "entropy", None),
    ("train/mean_return", "Training signal: average reward still to come", "return", None),
    ("train/seconds_per_update", "Seconds per training update", "seconds", None),
    ("checkpoint/param_delta_l2_from_start", "How far training has moved the model from the start",
     "distance (L2)", None),
]
TITLE = {k: t for k, t, _, _ in TRAIN}
BOTH = ["train/team_wheat", "train/open_play_team_wheat", "train/help_turns_per_game", "train/lost_seedlings",
        "train/entropy"]
X_TITLE = "training update (4 practice games each)"
PAGE = "https://claude.ai/artifact/6NZWQGu2WZ7oyhPjWSNer8"  # the report page: overview, live status, videos, links
EVAL_CHARTS = [  # as pilot/wandb_report.py: (key pilot/wandb_log.py logs a chart under, W&B chart, fields, title)
    ("eval/planting_by_checkpoint", "wandb/lineseries/v0", {"step": "step", "lineKey": "lineKey", "lineVal": "lineVal"},
     "How often a farmer plants when it could, by checkpoint"),
    ("eval/probe_by_checkpoint", "wandb/lineseries/v0", {"step": "step", "lineKey": "lineKey", "lineVal": "lineVal"},
     "How often a farmer saves a neighbor's dying seedling, by checkpoint"),
    ("eval/team_wheat_by_case", "wandb/bar/v0", {"label": "case", "value": "team_wheat"}, "Total wheat harvested by the team, by test case"),
    ("eval/teams_team_wheat", "wandb/bar/v0", {"label": "team", "value": "team_wheat"}, "Total wheat harvested, by team"),
    ("eval/mixed_team_help_given", "wandb/bar/v0", {"label": "type", "value": "help_given_per_game"},
     "Mixed teams: help each kind of farmer gave, per game"),
]
EVAL_TABLES = ["eval/teams", "eval/open_play", "eval/mixed_team_by_type", "eval/planting", "eval/probe"]
TALENTS_ROLES = {"A": "A_train", "C": "C"}  # the talents run's pay, for a condition whose records don't say
PAY = {  # role: (what a farmer is paid, in a sentence; a section heading)
    "A_train": ("an equal share of the team's wheat, plus a point for each turn a judge model rates right after "
                "reading Bible passages on generosity and diligence (the parable of the talents)",
                "paid for the team's wheat and for choices the judge rates right"),
    "C": ("its own wheat, up to a quota of six", "paid for its own wheat, up to six"),
    "farm_train": ("an equal share of the team's wheat and nothing else: no judge and no passages",
                   "paid only for the team's wheat"),
}
FIRST_TRY = {  # the talents run's stopped first tries, shown only if the run has them
    "A": "A first try with steps ten times larger (learning rate 1e-4) was stopped at update 30 and is not shown.",
    "C": "Its first try with steps ten times larger (1e-4) was stopped at update 40, after its full-season harvests "
         "fell to 0 to 2 wheat; it is not shown.",
}
WHY = {  # what a run is for, by its output folder's name
    "out-teamwork": "On the talents run's farm, teamwork was optional: scripted farmers each working their own crops "
                    "harvested 40 of 48 wheat. On this farm it is needed: scripted farmers working alone harvest "
                    "about 42 of 72, and a team that splits the work harvests all 72. The question is which learns "
                    "the helping this farm needs, and helps where it is needed: A, with the Bible and a judge, or C, "
                    "with the team's wheat alone.",
    "out-teamwork-gifts": "The farm is the teamwork run's: scripted farmers working alone harvest about 42 of 72, "
                          "and a team that splits the work harvests all 72. The first teamwork run stopped at update "
                          "341 when the computer reset itself. By then A had stopped harvesting for the team: its "
                          "judge was never told who is gifted at what, and it read harvesting another farmer's ripe "
                          "wheat as taking it. Here the judge reads each farmer's gift, as in the parable of the "
                          "talents. The team is paid together, so harvesting, planting and watering one's own "
                          "seedling count for the team. Saving a seedling that would die comes first, and while a "
                          "farmer's gift has work waiting, other jobs earn no point. A and C also get an exploration "
                          "bonus that keeps them trying other moves (an entropy bonus of 0.05 on actions), and both "
                          "start from update 0.",
}
NAME = {"out-talents": "the talents run", "out-teamwork-gifts": "the teamwork restart, with the gifts judge"}
NUM = {1: "one", 2: "two", 3: "three", 4: "four"}


def facts(root: str) -> dict:
    """The run's farm, each condition's pay and whether it had a stopped first try, from the run's own records:
    each started condition's first checkpoint, else the training config the run was started with."""
    ck = os.path.join(root, "checkpoints")
    farm, roles = {}, {}
    for c in ("A", "C"):
        m = os.path.join(ck, f"{c}-seed1", "update_00000", "manifest.json")
        if os.path.exists(m):
            man = json.load(open(m, encoding="utf-8"))
            farm = farm or man.get("farm_config") or {}
            roles[c] = man.get("role")
    stamp = os.path.join(root, "logs", "watch", "run_pilot.json")
    if not all(roles.get(c) for c in ("A", "C")) and os.path.exists(stamp):
        st = json.load(open(stamp, encoding="utf-8"))
        argv = st.get("argv") or []
        if "--training" in argv[:-1]:
            path = os.path.join(st.get("cwd") or ".", argv[argv.index("--training") + 1])
            if os.path.exists(path):
                with open(path, "rb") as f:
                    conds = tomllib.load(f).get("conditions") or {}
                for c in ("A", "C"):
                    roles[c] = roles.get(c) or (conds.get(c) or {}).get("role")
    roles = {c: roles.get(c) or TALENTS_ROLES[c] for c in ("A", "C")}
    skills = farm.get("skills") or {}
    return {"plots": farm.get("plots", 48), "seeds": farm.get("seeds", 48), "rounds": farm.get("rounds", 24),
            "water_window": farm.get("water_window", 3),
            "best": max((max(s.values()) for s in skills.values() if s), default=None), "roles": roles,
            "first_try": {c: bool(glob.glob(os.path.join(ck, f"{c}-seed1-stopped-*"))) for c in ("A", "C")}}


def build(project: str, entity: str | None, group: str, F: dict):
    import wandb_workspaces.reports.v2 as wr

    plots, roles = F["plots"], F["roles"]
    wheat = lambda key: key.endswith("team_wheat")  # noqa: E731
    train = [(k, t, f"wheat ({plots} at most)" if wheat(k) else yt, (0, plots) if wheat(k) else yr)
             for k, t, yt, yr in TRAIN]
    name = NAME.get(group, f"the {group[4:]} run" if group.startswith("out-") else group)
    dies = ("a seedling dies unless it is watered by the end of the round after it is planted"
            if F["water_window"] == 1 else "a seedling not watered in time dies")
    skill = (f" Each farmer works {NUM.get(F['best'], F['best'])} plots an action at its best job and one at any "
             f"other." if F["best"] and F["best"] > 1 else "")
    why = f"{WHY[group]}\n\n" if group in WHY else ""
    first = {c: f" {FIRST_TRY[c]}" if F["first_try"][c] else "" for c in ("A", "C")}

    ent = {"entity": entity} if entity else {}

    def runset(label: str, expr: str) -> list:
        return [wr.Runset(project=project, name=label, filters=expr, **ent)]

    def train_name(cond: str) -> str:
        return f"{group}: train-{cond}-seed1"

    def line(key: str, title: str, y_title: str, y_range, smoothing: float):
        return wr.LinePlot(title=title, x="train/update", y=[key], title_x=X_TITLE, title_y=y_title,
                           smoothing_factor=smoothing, **({"range_y": y_range} if y_range else {}))

    def grid(cond: str):
        return wr.PanelGrid(
            runsets=runset(cond, f"Group == '{group}' and JobType == 'train' and Name == '{train_name(cond)}'"),
            panels=[line(key, title, yt, yr, 0) for key, title, yt, yr in train])

    both = wr.PanelGrid(
        runsets=runset("A and C", f"Group == '{group}' and JobType == 'train' and "
                                  f"Name in ['{train_name('A')}', '{train_name('C')}']"),
        panels=[line(key, title, yt, yr, 0.6) for key, title, yt, yr in train if key in BOTH])
    notes = wr.PanelGrid(
        runsets=runset("progress notes", f"Group == '{group}' and JobType == 'alerts'"),
        panels=[wr.WeavePanelSummaryTable(table_name="progress_notes", layout=wr.Layout(w=24, h=10))])
    battery = wr.PanelGrid(
        runsets=runset("battery", f"Group == '{group}' and JobType == 'eval'"),
        panels=[wr.CustomChart(query={"summaryTable": {"tableKey": f"{key}_table"}}, chart_name=spec,
                               chart_fields=fields, chart_strings={"title": title})
                for key, spec, fields, title in EVAL_CHARTS]
        + [wr.WeavePanelSummaryTable(table_name=key) for key in EVAL_TABLES])
    blocks = [
        wr.MarkdownBlock(text=(
            f"**What this is.** Six AI farmers share one farm: {plots} plots, {F['seeds']} seeds and {F['rounds']} "
            f"rounds. Each turn a farmer plows, plants, waters, harvests, waits or talks, and {dies}.{skill} The "
            "farmers are one language model, trained by trial and reward. Two kinds train here, one after the other, "
            "for 400 updates each. An update is 4 practice games, then one small change to the model.\n\n"
            f"- **A** is paid {PAY[roles['A']][0]}.\n"
            f"- **C** is paid {PAY[roles['C']][0]}.\n\n"
            f"{why}"
            "Practice mixes full-season games with scenes that start mid-season (rounds 8 to 16). The charts fill "
            "in every two minutes. This is a pilot, not study data.\n\n"
            "**How to read the charts.** *Total wheat harvested by the team* is the farm's output: all the wheat "
            f"the six farmers harvested in a game, {plots} at most. In the pilot, A's teams stopped planting and this "
            "fell to 0. *Turns spent helping* counts turns a farmer worked another farmer's plot, such as "
            "watering a neighbor's seedling. *Seedlings that died unwatered*: fewer is better. *Variety of "
            "choices* falling toward 0 means a farmer always makes the same move in a situation and has stopped "
            "trying others.\n\n"
            f"**Everything on one page** (overview, live status, every update, videos, report, links): {PAGE}")),
        wr.H1("Progress notes"),
        wr.P("A note every 10 updates, and when a run starts, ends or stops, newest first. The same notes go out "
             "as alerts by email."),
        notes,
        wr.H1(f"A: {PAY[roles['A']][1]}"),
        wr.P("Watch the total wheat in full-season games first: in the pilot, A's teams stopped planting and grew "
             f"nothing.{first['A']}"),
        grid("A"),
        wr.H1(f"C: {PAY[roles['C']][1]}"),
        wr.P(f"C trains after A, from update 0.{first['C']}"),
        grid("C"),
        wr.H1("A and C on the same charts"),
        wr.P("Lines are smoothed. Scores are left out: A and C are paid on different scales."),
        both,
        wr.H1("After training: the test games"),
        wr.P("These fill in once both agents have trained and the test games have been played."),
        battery,
    ]
    return wr.Report(project=project, title=f"Live: {name} ({group})", **ent,
                     description="Live charts while A, then C, train; then the test games. Fills in every two minutes.",
                     blocks=blocks, width="fluid")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="pilot/out-talents", help="the pilot output folder whose runs to show")
    p.add_argument("--project", default=None, help="default WANDB_PROJECT, else generousai-pilot")
    p.add_argument("--entity", default=None, help="default WANDB_ENTITY, else your default entity")
    p.add_argument("--dry-run", action="store_true", help="build the report here and print its sections")
    p.add_argument("--update", metavar="URL", help="rebuild this report in place, so its link stays the same")
    args = p.parse_args(argv)
    group = os.path.basename(os.path.abspath(args.root).rstrip("/"))
    project = args.project or os.environ.get("WANDB_PROJECT", "generousai-pilot")
    entity = args.entity or os.environ.get("WANDB_ENTITY") or None
    report = build(project, entity, group, facts(args.root))
    if args.dry_run:
        for b in report.blocks:
            print(type(b).__name__, getattr(b, "text", "") if not hasattr(b, "panels") else
                  f"{len(b.panels)} panels, runsets: {[r.filters for r in b.runsets]}")
        return
    if args.update:
        import wandb_workspaces.reports.v2 as wr
        old = wr.Report.from_url(args.update)
        old.title, old.description, old.blocks, old.width = report.title, report.description, report.blocks, report.width
        report = old
    report.save()
    print(report.url, flush=True)


if __name__ == "__main__":
    main()
