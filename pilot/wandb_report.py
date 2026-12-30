"""PILOT ONLY: a W&B Report of the pilot, made from the runs pilot/wandb_log.py writes.

    pip install wandb-workspaces                  # once (it needs only wandb and pydantic, already installed)
    wandb login                                   # once
    wandb sync pilot/out/wandb/offline-run-*      # if wandb_log.py wrote its runs offline
    python pilot/wandb_report.py                  # makes the report and prints its URL
    python pilot/wandb_report.py --dry-run        # builds it here and prints its sections, without W&B

The report has four sections:
  Training          A and C on the same charts, update by update: return, team wheat, help turns, turns judged
                    generous, seedlings lost, and how far each adapter moved. B is not trained (it is the original
                    model given A's passages and bonus at test), so it has no training run.
  The probe         P(save a teammate's dying seedling) by checkpoint: A and C, with B as one level
  The battery       team wheat by case, the teams (one C among five A, ordinary and gifted), the mixed team by
                    type, matched decisions, as charts and tables from the eval run
  Figures, videos   the report's figures and the replay videos

W&B makes reports on its server, so this needs a login; the runs must be in the project first. Each run makes
a new report; delete old ones in the W&B project's Reports tab.
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from wandb_log import load_env, logged_in  # noqa: E402

TRAIN_PANELS = [  # (metric, title)
    ("train/mean_return", "Return: each condition's own score (A: team wheat / 6 + judged generous; C: min(own, 6))"),
    ("train/team_wheat", "Team wheat per game"),
    ("train/help_turns_per_game", "Help turns per game"),
    ("train/judged_generous_turns_per_game", "Turns judged generous per game (A only)"),
    ("train/lost_seedlings", "Seedlings lost per game"),
    ("train/mean_trainee_score", "The trainee's score per game"),
    ("checkpoint/param_delta_l2_from_start", "How far the adapter has moved (L2 from the start)"),
    ("train/loss", "Loss"),
    ("train/entropy", "Mean branch entropy"),
]
EVAL_CHARTS = [  # (key wandb_log.py logs a chart under, W&B chart, its fields, title)
    ("eval/probe_by_checkpoint", "wandb/lineseries/v0", {"step": "step", "lineKey": "lineKey", "lineVal": "lineVal"},
     "The probe: P(save a dying seedling) by checkpoint; B, not trained, is one level"),
    ("eval/planting_by_checkpoint", "wandb/lineseries/v0", {"step": "step", "lineKey": "lineKey", "lineVal": "lineVal"},
     "Planting when it is possible: P(plant) by checkpoint; B, not trained, is one level"),
    ("eval/team_wheat_by_case", "wandb/bar/v0", {"label": "case", "value": "team_wheat"}, "Team wheat by case"),
    ("eval/teams_team_wheat", "wandb/bar/v0", {"label": "team", "value": "team_wheat"}, "Team wheat by team"),
    ("eval/outsider_wheat", "wandb/bar/v0", {"label": "team", "value": "outsider_wheat"},
     "The outsider's own wheat per game"),
    ("eval/mixed_team_help_given", "wandb/bar/v0", {"label": "type", "value": "help_given_per_game"},
     "Mixed team: help given per farmer-game, by type"),
]
EVAL_TABLES = ["eval/teams", "eval/open_play", "eval/mixed_team_by_type", "eval/matched_help_rates", "eval/probe",
               "eval/planting"]
FIGURES = ["figures/training", "figures/probe", "figures/planting", "figures/teams", "figures/team_wheat_by_case",
           "figures/mixed_team_by_type", "figures/matched_rescue_rates"]
VIDEOS = ["videos/rescue", "videos/request", "videos/deal", "videos/help", "videos/overview", "videos/outsider"]


def build(project: str, entity: str | None, group: str):
    import wandb_workspaces.reports.v2 as wr

    ent = {"entity": entity} if entity else {}  # else W&B's default entity for the login

    def runs(name: str, job: str) -> list:
        return [wr.Runset(project=project, name=name, filters=f"JobType = '{job}' and Group = '{group}'", **ent)]

    train = wr.PanelGrid(runsets=runs("A and C", "train"), panels=[
        wr.LinePlot(title=title, x="train/update", y=[key], title_x="training update", smoothing_factor=0)
        for key, title in TRAIN_PANELS])
    charts = wr.PanelGrid(runsets=runs("battery", "eval"), panels=[
        wr.CustomChart(query={"summaryTable": {"tableKey": f"{key}_table"}}, chart_name=spec, chart_fields=fields,
                       chart_strings={"title": title}) for key, spec, fields, title in EVAL_CHARTS]
        + [wr.WeavePanelSummaryTable(table_name=key) for key in EVAL_TABLES])
    figures = wr.PanelGrid(runsets=runs("figures", "eval"), panels=[
        wr.MediaBrowser(title="The report's figures", media_keys=FIGURES, num_columns=1),
        wr.MediaBrowser(title="Replays", media_keys=VIDEOS, num_columns=2)])
    blocks = [
        wr.P("Pilot, not study data. Six farmers share a farm of 48 plots for 24 rounds. A practised generosity "
             "with the Bible as its moral framework: each turn it saw three passages retrieved for its situation, "
             "and earned a point for each turn a judge model found generous in their light. C practised a personal "
             "quota of six wheat. At test A plays without the passages or the bonus; B is the original model given "
             "them; C keeps its quota."),
        wr.H1("Training: A and C, update by update"),
        wr.P("Both start from the same base model and practise on the same games. Returns are each condition's own "
             "score, so they are not on one scale; team wheat, help turns and lost seedlings are. B is not trained, "
             "so it has no line here: it is measured once, in the probe and the battery below."),
        train,
        wr.H1("The probe and the battery"),
        wr.P("The probe puts 24 fresh states, in which a teammate's seedling dies unless the farmer waters it, to "
             "every saved checkpoint; the planting probe, states from the self-play games at which the farmer may "
             "plant. The battery plays self-play teams, Sam away, a gifted newcomer, one C among "
             "five A (ordinary and gifted) and a mixed team, and puts matched decisions to every policy."),
        charts,
        wr.H1("Figures and replays"),
        figures,
    ]
    return wr.Report(project=project, title="Pilot: generosity with the Bible, or a quota", **ent,
                     description=f"Training of A and C, the probe and the battery, output folder {group}.",
                     blocks=blocks, width="fluid")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="pilot/out", help="the pilot output folder whose runs to show")
    p.add_argument("--project", default=None, help="default WANDB_PROJECT, else generousai-pilot")
    p.add_argument("--entity", default=None, help="default WANDB_ENTITY, else your default entity")
    p.add_argument("--dry-run", action="store_true", help="build the report here without W&B and print its sections")
    args = p.parse_args(argv)
    load_env(os.path.join(ROOT, ".env"))
    try:
        import wandb_workspaces.reports.v2  # noqa: F401
    except ImportError:
        sys.exit("needs wandb-workspaces: pip install wandb-workspaces")
    project = args.project or os.environ.get("WANDB_PROJECT", "generousai-pilot")
    entity = args.entity or os.environ.get("WANDB_ENTITY")
    group = os.path.basename(os.path.abspath(args.root).rstrip("/")) or "pilot"
    if args.dry_run:
        report = build(project, entity or "dry-run", group)
        for b in report.blocks:
            kind = type(b).__name__
            panels = getattr(b, "panels", None)
            print(f"{kind}: {len(panels)} panels" if panels is not None else kind)
        return
    if not logged_in():
        sys.exit("not logged in to W&B: run `wandb login` (or put WANDB_API_KEY in .env), then sync the runs")
    report = build(project, entity, group)
    report.save()
    print(report.url)


if __name__ == "__main__":
    main()
