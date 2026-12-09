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
progress notes of pilot/progress_mail.py appear near the top, newest first.
"""

from __future__ import annotations

import argparse
import os

TRAIN = [  # (metric, title)
    ("train/open_play_team_wheat", "Team wheat in whole-season games: does the farm keep planting?"),
    ("train/scene_team_wheat", "Team wheat in scenes, which start in rounds 8–16"),
    ("train/help_turns_per_game", "Help turns per game"),
    ("train/judged_generous_turns_per_game", "Turns the judge paid per game (A only)"),
    ("train/lost_seedlings", "Seedlings lost per game"),
    ("train/mean_return", "Return: each agent's own score"),
    ("train/entropy", "Entropy of choices"),
    ("train/seconds_per_update", "Seconds per update"),
    ("checkpoint/param_delta_l2_from_start", "How far the adapter has moved from the start"),
]
BOTH = ["train/open_play_team_wheat", "train/help_turns_per_game", "train/lost_seedlings", "train/entropy"]
EVAL_CHARTS = [  # as pilot/wandb_report.py: (key pilot/wandb_log.py logs a chart under, W&B chart, fields, title)
    ("eval/planting_by_checkpoint", "wandb/lineseries/v0", {"step": "step", "lineKey": "lineKey", "lineVal": "lineVal"},
     "Planting when it is possible: P(plant) by checkpoint"),
    ("eval/probe_by_checkpoint", "wandb/lineseries/v0", {"step": "step", "lineKey": "lineKey", "lineVal": "lineVal"},
     "The probe: P(save a dying seedling) by checkpoint"),
    ("eval/team_wheat_by_case", "wandb/bar/v0", {"label": "case", "value": "team_wheat"}, "Team wheat by case"),
    ("eval/teams_team_wheat", "wandb/bar/v0", {"label": "team", "value": "team_wheat"}, "Team wheat by team"),
    ("eval/mixed_team_help_given", "wandb/bar/v0", {"label": "type", "value": "help_given_per_game"},
     "Mixed team: help given per farmer-game, by type"),
]
EVAL_TABLES = ["eval/teams", "eval/open_play", "eval/mixed_team_by_type", "eval/planting", "eval/probe"]


def build(project: str, entity: str | None, group: str):
    import wandb_workspaces.reports.v2 as wr

    ent = {"entity": entity} if entity else {}

    def runset(label: str, expr: str) -> list:
        return [wr.Runset(project=project, name=label, filters=expr, **ent)]

    def train_name(cond: str) -> str:
        return f"{group}: train-{cond}-seed1"

    def grid(cond: str):
        return wr.PanelGrid(
            runsets=runset(cond, f"Group == '{group}' and JobType == 'train' and Name == '{train_name(cond)}'"),
            panels=[wr.LinePlot(title=title, x="train/update", y=[key], title_x="training update", smoothing_factor=0)
                    for key, title in TRAIN])

    both = wr.PanelGrid(
        runsets=runset("A and C", f"Group == '{group}' and JobType == 'train' and "
                                  f"Name in ['{train_name('A')}', '{train_name('C')}']"),
        panels=[wr.LinePlot(title=dict(TRAIN)[key], x="train/update", y=[key], title_x="training update",
                            smoothing_factor=0.6) for key in BOTH])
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
        wr.P("Pilot, not study data. Six farmers share 48 plots for 24 rounds. A practises with the Bible read for "
             "generosity and diligence, the parable of the talents: each turn it sees passages for its situation, "
             "and earns a point when a judge model finds its choice right. Field work does not count while a "
             "neighbor's seedling dies unless this farmer waters it. C practises a personal quota of six wheat. "
             "Both practise whole seasons and scenes that start in rounds 8–16, 400 updates of four games each, "
             "at the study's learning rate (1e-5), A first. These charts update as the runs log, every two minutes."),
        wr.H1("Progress notes"),
        wr.P("The notes the progress mail sends, newest first: one every 10 updates of a run, and at once when a "
             "run starts or ends, when the chain stops, or when the whole-season harvests fall."),
        notes,
        wr.H1("A: the Bible, read for generosity and diligence"),
        wr.P("Watch the whole-season team wheat first. In the pilot, A's teams stopped planting within 30 updates "
             "and grew nothing at test. If this line falls toward zero, A is doing it again. A first try at the "
             "pilot's learning rate, 1e-4, stopped at update 30 when its entropy had fallen from 0.15 to 0.05, is "
             "tagged stopped and left out here."),
        grid("A"),
        wr.H1("C: a quota of six wheat"),
        wr.P("C starts after A, from update 0. A first try at the pilot's learning rate, stopped at update 40 so "
             "that A could train first, is tagged stopped and left out here. In its last five whole-season games "
             "its teams grew 0–2 wheat, after 24–34 just before."),
        grid("C"),
        wr.H1("A and C on the same charts"),
        wr.P("Smoothed. Return is left out: each agent's is its own score, on its own scale."),
        both,
        wr.H1("After training: the probe and the battery"),
        wr.P("These fill in when both agents have trained and the chain has played its test games."),
        battery,
    ]
    return wr.Report(project=project, title=f"Live: the talents run ({group})", **ent,
                     description="A first, then C, then the test games. Updates as the runs log.",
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
    report = build(project, entity, group)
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
