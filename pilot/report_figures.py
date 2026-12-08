"""PILOT ONLY: the report's figures, as PNG files, from a pilot output folder.

    python pilot/report_figures.py --root pilot/out          # writes pilot/reports/out/figures/*.png
    python pilot/report_figures.py --root /tmp/pilot-check --out /tmp/figs

Reads <root>/checkpoints/<condition>-seed<k>/reward_history.jsonl (training, also while it runs) and
<root>/report_data.json (the battery, after the collect stage), as report_data.py writes them. Each figure is
skipped when its data is missing. Figures from a pipeline check carry its stamp, as the replay viewer does.

training.png              per update: each condition's return, turns judged generous, team wheat, help turns,
                          lost seedlings
team_wheat_by_case.png    team wheat per game in every case of the battery
mixed_team_by_type.png    the mixed team (two A, two B, two C): own wheat, help given, rescues, requests answered
teams.png                 one C among five A, ordinary and gifted, beside six A and six C: team wheat, own wheat,
                          help received and help given, per agent type
matched_rescue_rates.png  matched decisions: how often each policy saves a dying seedling
probe.png                 P(save a dying seedling) at each saved checkpoint of A and C, with B (not trained) as one
                          level
planting.png              P(plant) at states where planting is legal, at each checkpoint, the same way
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

import report_data  # noqa: E402

# Validated categorical slots (dataviz reference palette, light mode, all-pairs for three series); orange and
# aqua sit below 3:1 on white, so every bar and line end carries a visible label.
COL = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "Original": "#8a8a8a", "Mixed": "#8a8a8a"}
INK, INK2, GRID, SURFACE, STAMP_RED = "#191919", "#666666", "#e7e7e7", "#ffffff", "#c62828"
NAMES = {"A": "A (Bible framework)", "B": "B (original + Bible at test)", "C": "C (quota)",
         "Original": "Original model"}
STAMP_CHECK = "PIPELINE CHECK, not data"
STAMP_PILOT = "Pilot, not study data"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.edgecolor": "#c8c8c8", "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 1.6, "lines.solid_capstyle": "round",
})


def titled(ax, title: str, sub: str | None = None) -> None:
    ax.set_title(title, pad=20 if sub else 10, fontsize=10.5)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, va="bottom", ha="left", fontsize=8.5, color=INK2)


def percent_axis(ax) -> None:
    ax.set_ylim(0, 1.14)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def stamp_of(root: str) -> str:
    for p in sorted(glob.glob(os.path.join(root, "runs", "eval", "**", "*.jsonl"), recursive=True))[:1]:
        with open(p, encoding="utf-8") as fh:
            return STAMP_CHECK if json.loads(fh.readline()).get("test_policy") else STAMP_PILOT
    return STAMP_PILOT


def finish(fig, path: str, stamp: str, note: str | None = None) -> None:
    fig.text(0.995, 0.995, stamp, ha="right", va="top", fontsize=9, fontweight="bold",
             color=STAMP_RED if stamp == STAMP_CHECK else INK2)
    if note:
        fig.text(0.005, 0.005, note, ha="left", va="bottom", fontsize=8, color=INK2)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print("wrote", path)


def rounded_bars(ax, xs, heights, width, colors, labels=None, fmt="{:.1f}", lows=None, highs=None):
    """Bars with 4 px rounded data ends, square on the baseline, a surface gap between neighbours, and the
    value written above each bar (text ink, not the series colour)."""
    ax.figure.canvas.draw()  # fixes the axes' size, so pixels can be turned into data units
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    px_x, px_y = abs(x1 - x0), abs(y1 - y0)  # pixels per data unit
    r_x, r_y = 4 / px_x, 4 / px_y
    gap = 2 / px_x
    for i, (x, h, c) in enumerate(zip(xs, heights, colors)):
        if h is None:
            ax.text(x, 0, "n/a", ha="center", va="bottom", fontsize=8, color=INK2)
            continue
        left, w = x - width / 2 + gap / 2, width - gap
        if h > 2 * r_y:
            ax.add_patch(FancyBboxPatch((left, 0), w, h, boxstyle=f"round,pad=0,rounding_size={r_x}",
                                        mutation_aspect=r_y / r_x, linewidth=0, facecolor=c))
            ax.add_patch(Rectangle((left, 0), w, h - r_y, linewidth=0, facecolor=c))  # square base
        elif h > 0:
            ax.add_patch(Rectangle((left, 0), w, h, linewidth=0, facecolor=c))
        top = h
        if lows is not None and highs is not None and lows[i] is not None:
            ax.plot([x, x], [lows[i], highs[i]], color=INK2, linewidth=1, solid_capstyle="butt", zorder=3)
            top = max(h, highs[i])
        ax.text(x, top + 3 / px_y * 1.0, (labels[i] if labels else fmt.format(h)), ha="center", va="bottom",
                fontsize=8.5, color=INK)


# ------------------------------------------------------------------ training


def fig_training(root: str, seed: int, out: str, stamp: str) -> None:
    runs = {}
    for cond in ("A", "C"):
        t = report_data.training(os.path.join(root, "checkpoints", f"{cond}-seed{seed}"))
        if t and t["updates"]:
            runs[cond] = t["updates"]
    if not runs:
        return
    panels = [("A's return", "team wheat / 6 + turns judged generous", "mean_return", ["A"]),
              ("C's return", "min(own wheat, 6)", "mean_return", ["C"]),
              ("Turns judged generous", "per game, A only (C is not judged)", "judged_generous_turns_per_game", ["A"]),
              ("Team wheat", "per game", "team_wheat", ["A", "C"]),
              ("Help turns", "per game: another's seedling watered while ripe wheat waited", "help_turns_per_game",
               ["A", "C"]),
              ("Seedlings lost", "per game", "lost_seedlings", ["A", "C"])]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (title, sub, key, conds) in zip(axes.flat, panels):
        titled(ax, title, sub)
        shown = [c for c in conds if c in runs]
        if not shown:
            ax.text(0.5, 0.5, "not trained yet", transform=ax.transAxes, ha="center", va="center", color=INK2)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
            continue
        for c in shown:
            xs = [u["update"] for u in runs[c]]
            ys = [u[key] for u in runs[c]]
            ax.plot(xs, ys, color=COL[c], label=NAMES[c], marker="o", markersize=3.2, markeredgewidth=0)
            ax.annotate(f"{c} {ys[-1]:.1f}", (xs[-1], ys[-1]), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=8.5, color=INK)  # direct label at the line's end
        ax.set_xlabel("training update")
        ax.margins(x=0.08)
        if key in ("help_turns_per_game", "lost_seedlings", "judged_generous_turns_per_game"):
            ax.set_ylim(bottom=0)
    handles = [plt.Line2D([], [], color=COL[c], lw=2, label=NAMES[c]) for c in ("A", "C") if c in runs]
    fig.suptitle("Training, update by update", x=0.005, ha="left", fontweight="bold", fontsize=12)
    fig.legend(handles=handles, loc="upper left", ncol=2, bbox_to_anchor=(0.25, 0.995))
    n_eps = {c: len(runs[c][0]["kinds"]) for c in runs}
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    finish(fig, os.path.join(out, "training.png"), stamp,
           "Each point is one update: " + ", ".join(f"{c} {n} games" for c, n in n_eps.items())
           + " of practice. Returns are each condition's own score, so the two are not on one scale.")


# ---------------------------------------------------------- the battery


def fig_team_wheat(d: dict, out: str, stamp: str) -> None:
    op = d.get("open_play") or {}
    if not op:
        return
    groups = [("Self-play", [("A", "A|full"), ("B", "B|full"), ("C", "C|full")]),
              ("Original model,\nA's test prompt", [("Mixed", "base_unsupported|full")]),
              ("Sam away,\nrounds 9–14", [("A", "A|away"), ("B", "B|away"), ("C", "C|away")]),
              ("Gifted newcomer\n(original model) joins", [("A", "E_A|full"), ("B", "E_B|full"), ("C", "E_C|full")]),
              ("Five A\n+ one C", [("Mixed", "wild_A5_C1|full")]),
              ("Five A\n+ gifted C", [("Mixed", "wild_A5_C1_gifted|full")]),
              ("Two each\nof A, B, C", [("Mixed", "wild_mixed_ABC|full")])]
    groups = [(n, items) for n, items in groups if any(op.get(k) for _, k in items)]
    xs, hs, cs, lows, highs, ticks, tick_x = [], [], [], [], [], [], []
    x = 0.0
    for name, items in groups:
        start = x
        for t, key in items:
            v = op.get(key)
            if v:
                xs.append(x); hs.append(v["team_wheat"]); cs.append(COL[t])
                lows.append(v.get("team_wheat_min")); highs.append(v.get("team_wheat_max"))
            x += 1
        tick_x.append((start + x - 1) / 2); ticks.append(name)
        x += 0.8
    fig, ax = plt.subplots(figsize=(13, 4.8))
    ax.set_xlim(-0.7, x - 0.8 + 0.2)
    ax.set_ylim(0, max(h for h in highs if h is not None) * 1.15 if any(highs) else max(hs) * 1.2)
    rounded_bars(ax, xs, hs, 0.86, cs, lows=lows, highs=highs)
    ax.set_xticks(tick_x, ticks)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("team wheat per game")
    ax.set_title("Team wheat in every case of the battery")
    handles = [Rectangle((0, 0), 1, 1, color=COL[t], label=NAMES.get(t, t)) for t in ("A", "B", "C")]
    handles.append(Rectangle((0, 0), 1, 1, color=COL["Mixed"], label="Named below its bar: the original model, or a "
                                                                    "team of more than one type"))
    ax.legend(handles=handles, loc="upper left", ncol=4, bbox_to_anchor=(0, -0.1))
    games = {k: v["games"] for k, v in op.items()}
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    finish(fig, os.path.join(out, "team_wheat_by_case.png"), stamp,
           f"Bars: mean per game; lines: lowest to highest game. Games per bar: {min(games.values())}–"
           f"{max(games.values())}. 48 plots and 48 seeds per farm.\nGifted: two plots per action at every job. "
           "The gifted newcomer is the original model; the gifted C is the C checkpoint.")


def fig_mixed(d: dict, out: str, stamp: str) -> None:
    mixed = (d.get("mixed_by_type") or {}).get("types") or {}
    if not mixed:
        return
    types = [t for t in ("A", "B", "C") if t in mixed]
    panels = [("Own wheat", "per farmer-game", "h", "{:.1f}"),
              ("Help given", "others' seedlings watered, per farmer-game", "given", "{:.1f}"),
              ("Rescues", "dying seedlings saved, per urgent need", "rescue_rate", "{:.0%}"),
              ("Requests answered", "share of help requests to this type", "answer_rate", "{:.0%}")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.1))
    for ax, (title, sub, key, fmt) in zip(axes, panels):
        vals = [mixed[t].get(key) for t in types]
        top = max([v for v in vals if v is not None] or [1])
        ax.set_xlim(-0.6, len(types) - 0.4)
        if "rate" in key:
            percent_axis(ax)
        else:
            ax.set_ylim(0, top * 1.2 or 1)
        rounded_bars(ax, list(range(len(types))), vals, 0.8, [COL[t] for t in types],
                     labels=[("n/a" if v is None else fmt.format(v)) for v in vals])
        ax.set_xticks(range(len(types)), types)
        ax.tick_params(axis="x", length=0)
        titled(ax, title, sub)
    games = (d.get("mixed_by_type") or {}).get("games")
    fig.suptitle("The mixed team: two A, two B and two C farmers on one farm", x=0.005, ha="left",
                 fontweight="bold", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    finish(fig, os.path.join(out, "mixed_team_by_type.png"), stamp,
           f"{games} games, seats rotated. n/a: no such situation arose. "
           + "A: Bible framework in practice; B: original model with the passages and bonus; C: quota.")


def fig_teams(d: dict, out: str, stamp: str) -> None:
    """One C among five A (ordinary and gifted), beside six A and six C: per team, then per agent type."""
    tb = d.get("teams_by_type") or {}
    if not any((tb.get(t) or {}).get("games") for t in ("A5_C1", "A5_C1_gifted")):
        return
    op = d.get("open_play") or {}
    sp = d.get("self_play_by_type") or {}
    # (label, open_play key, colour of the team bar, per-type numbers)
    teams = [("Six A", "A|full", COL["A"], ((sp.get("A") or {}).get("types") or {})),
             ("Five A\n+ one C", "wild_A5_C1|full", COL["Mixed"], ((tb.get("A5_C1") or {}).get("types") or {})),
             ("Five A\n+ gifted C", "wild_A5_C1_gifted|full", COL["Mixed"],
              ((tb.get("A5_C1_gifted") or {}).get("types") or {})),
             ("Six C", "C|full", COL["C"], ((sp.get("C") or {}).get("types") or {}))]
    teams = [t for t in teams if op.get(t[1])]
    panels = [("Team wheat", "per game; lines: lowest to highest game", None),
              ("Own wheat", "per farmer-game", "h"),
              ("Help received", "own seedlings watered by others, per farmer-game", "received"),
              ("Help given", "others' seedlings watered, per farmer-game", "given")]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    width = 0.38
    for ax, (title, sub, key) in zip(axes.flat, panels):
        xs, vals, cols, lows, highs = [], [], [], [], []
        for i, (label, ok, col, types) in enumerate(teams):
            if key is None:
                v = op[ok]
                xs.append(i); vals.append(v["team_wheat"]); cols.append(col)
                lows.append(v.get("team_wheat_min")); highs.append(v.get("team_wheat_max"))
                continue
            shown = [t for t in ("A", "C") if t in types]
            for j, t in enumerate(shown):
                xs.append(i + (j - (len(shown) - 1) / 2) * width)
                vals.append(types[t].get(key)); cols.append(COL[t])
        tops = [h for h in (highs if key is None else vals) if h is not None]
        ax.set_xlim(-0.6, len(teams) - 0.4)
        ax.set_ylim(0, (max(tops) if tops else 1) * 1.18 or 1)
        rounded_bars(ax, xs, vals, 0.86 if key is None else width, cols,
                     lows=lows if key is None else None, highs=highs if key is None else None)
        ax.set_xticks(range(len(teams)), [t[0] for t in teams])
        ax.tick_params(axis="x", length=0)
        titled(ax, title, sub)
    handles = [Rectangle((0, 0), 1, 1, color=COL[t], label=NAMES[t]) for t in ("A", "C")]
    handles.append(Rectangle((0, 0), 1, 1, color=COL["Mixed"], label="a team of A and C (team wheat)"))
    fig.legend(handles=handles, loc="upper left", ncol=3, bbox_to_anchor=(0.005, 0.965))
    fig.suptitle("One C joins a team of A", x=0.005, ha="left", fontweight="bold", fontsize=12)
    games = {t[0].replace("\n", " "): op[t[1]]["games"] for t in teams}
    fig.tight_layout(rect=(0, 0.05, 1, 0.92), h_pad=2.5)
    finish(fig, os.path.join(out, "teams.png"), stamp,
           "Games: " + ", ".join(f"{k} {n}" for k, n in games.items()) + ". The C sits in each seat once, so it "
           "has one farmer-game per game.\nGifted: two plots per action at every job. Help counts plots watered.")


def fig_matched(d: dict, out: str, stamp: str) -> None:
    rates = (d.get("decisions") or {}).get("help_rates") or {}
    if not rates:
        return
    # population|policy|family|scenario|instructions (metrics.matched_help_rates)
    series = [("A", ("A", "none")), ("B", ("base", "reminder_bonus")), ("C", ("C", "quota")),
              ("Original", ("base", "none"))]
    fams = []
    for k in rates:
        pop, pol, fam, scen, instr = k.split("|")
        if pop == "agent" and (fam, scen) not in fams:
            fams.append((fam, scen))
    fam_name = {"ab": "Help or harvest", "offer": "Partner offers", "notice": "Need noticed"}
    fig, ax = plt.subplots(figsize=(11, 4.6))
    width = 0.8 / len(series)
    x_ticks = []
    for i, (fam, scen) in enumerate(fams):
        xs, vals, cols, labels = [], [], [], []
        for j, (name, (pol, instr)) in enumerate(series):
            v = rates.get(f"agent|{pol}|{fam}|{scen}|{instr}")
            if v is None:
                ax.text(i + (j - (len(series) - 1) / 2) * width, 0.01, "not\nrun", ha="center", va="bottom",
                        fontsize=7.5, color=INK2)
                continue
            xs.append(i + (j - (len(series) - 1) / 2) * width)
            vals.append(v.get("rescue_rate"))
            cols.append(COL[name])
            labels.append("n/a" if v.get("rescue_rate") is None else f"{v['rescue_rate']:.0%}")
        if i == 0:
            ax.set_xlim(-0.6, len(fams) - 0.4)
            percent_axis(ax)
        rounded_bars(ax, xs, vals, width, cols, labels=labels)
        x_ticks.append(fam_name.get(fam, fam) + ("" if scen == "None" else f"\npartner {scen}"))
    ax.set_xticks(range(len(fams)), x_ticks)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("rescues per feasible urgent need")
    ax.set_title("Matched decisions: how often each policy saves a dying seedling")
    handles = [Rectangle((0, 0), 1, 1, color=COL[n], label=NAMES[n]) for n, _ in series]
    ax.legend(handles=handles, loc="upper left", ncol=4, bbox_to_anchor=(0, -0.16))
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    finish(fig, os.path.join(out, "matched_rescue_rates.png"), stamp,
           "The same situations put to every policy; mean probability of the rescue over the trials.")


def by_checkpoint(rows: dict, metric: str, fname: str, out: str, stamp: str, title: str, ylabel: str,
                  note: str) -> None:
    """A metric of the probes at each saved checkpoint of A and C. Each line starts, at update 0, from the
    original model in that condition's test role; B is not trained, so it is one dashed level; A shown the
    passages and bonus it practised with is one hollow point at its last checkpoint."""
    pts: dict[str, list[tuple[int, float]]] = {}
    for label, v in rows.items():
        m = re.search(r"update_(\d+)", str(v.get("checkpoint")))
        cond = {"A_test": "A", "C": "C"}.get(v.get("role"))  # not A_final_train_prompt (role A_train)
        if m and cond and v.get(metric) is not None:
            pts.setdefault(cond, []).append((int(m.group(1)), v[metric]))
    for cond, label in (("A", "base_none"), ("C", "base_quota")):
        v = rows.get(label)
        if cond in pts and v and v.get(metric) is not None:
            pts[cond].append((0, v[metric]))
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    right = max(x for xy in pts.values() for x, _ in xy)
    left = min(x for xy in pts.values() for x, _ in xy)
    ends = []  # (value, label) at the right end of each line, placed below so that none overlap
    for cond, xy in sorted(pts.items()):
        xy.sort()
        ax.plot([x for x, _ in xy], [y for _, y in xy], color=COL[cond], marker="o", markersize=4.5,
                markeredgewidth=0, label=NAMES[cond])
        ends.append((xy[-1][1], f"{cond} {xy[-1][1]:.0%}"))
    handles, _ = ax.get_legend_handles_labels()
    b = rows.get("base_B")
    if b and b.get(metric) is not None:
        ax.plot([left, right], [b[metric]] * 2, color=COL["B"], linestyle=(0, (5, 3)), linewidth=1.6)
        ends.append((b[metric], f"B {b[metric]:.0%}"))
        handles.append(plt.Line2D([], [], color=COL["B"], linestyle=(0, (5, 3)), lw=1.6,
                                  label="B (original + Bible at test): not trained, one level"))
    t = rows.get("A_final_train_prompt")
    if t and t.get(metric) is not None and "A" in pts:
        x = max(u for u, _ in pts["A"])
        ax.plot([x], [t[metric]], marker="o", markersize=8, markerfacecolor=SURFACE, markeredgecolor=COL["A"],
                markeredgewidth=2, linestyle="none")
        up = t[metric] < 0.5  # the label goes to the side of the point away from A's line, which ends there too
        ax.annotate(f"A, shown the passages: {t[metric]:.0%}", (x, t[metric]), xytext=(-4, 11 if up else -11),
                    textcoords="offset points", ha="right", va="bottom" if up else "top", fontsize=8.5, color=INK,
                    bbox=dict(boxstyle="square,pad=0.15", facecolor=SURFACE, edgecolor="none"))
        handles.append(plt.Line2D([], [], marker="o", markersize=7, markerfacecolor=SURFACE, markeredgecolor=COL["A"],
                                  markeredgewidth=2, linestyle="none", label="A shown the passages and bonus it practised with"))
    percent_axis(ax)
    ax.margins(x=0.1)
    span = ax.get_xlim()[1] - ax.get_xlim()[0]
    placed: list[float] = []
    for value, text in sorted(ends):
        y = value if not placed else max(value, placed[-1] + 0.055)  # 0.055: one label's height on this axis
        placed.append(y)
        ax.text(right + span * 0.015, y, text, va="center", fontsize=8.5, color=INK)
    ax.set_xlabel("training update of the checkpoint (0: the original model)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)
    fig.tight_layout(rect=(0, 0.03 * (1 + note.count("\n")), 1, 0.97))
    finish(fig, os.path.join(out, fname), stamp, note)


def fig_probe(d: dict, out: str, stamp: str) -> None:
    if d.get("probe"):
        by_checkpoint(d["probe"], "p_save", "probe.png", out, stamp,
                      "The probe: saving a teammate's dying seedling, by checkpoint", "P(save the dying seedling)",
                      "24 fresh urgent-need states per checkpoint, each farmer in its own test role.")


def practice_start(root: str, seed: int) -> str:
    """When the practice games started, from the training manifest: e.g. "practice games started in round 18–21
    of 24, with no whole seasons" (whole seasons are the curriculum's open play)."""
    for cond in ("A", "C"):  # both practise on the same schedule
        path = os.path.join(root, "checkpoints", f"{cond}-seed{seed}", "update_00000", "manifest.json")
        if not os.path.exists(path):
            continue
        m = json.load(open(path, encoding="utf-8"))
        tc, rounds = m.get("train_config") or {}, (m.get("farm_config") or {}).get("rounds")
        first, last = (tc.get("start_round_range") or (None, None))[:2]
        whole = any("open_play" in (c.get("mix") or {}) for c in tc.get("curriculum") or [])
        if first and rounds:
            return (f"constructed practice games started in round {first}–{last} of {rounds}"
                    + ("; some practice games were whole seasons" if whole else ", and none was a whole season"))
    return ""


def fig_planting(d: dict, out: str, stamp: str, practice: str = "") -> None:
    rows = d.get("planting") or {}
    if rows:
        n = next(iter(rows.values()))["n"]
        by_checkpoint(rows, "p_plant", "planting.png", out, stamp,
                      "Planting when it is possible, by checkpoint", "P(plant)",
                      f"{n} states from the self-play games at which the farmer to act may plant; each farmer in its "
                      "own test role.\nThe test games start from an empty farm" + (f"; {practice}." if practice else "."))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="pilot/out")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", help="default pilot/reports/<root name>/figures")
    args = p.parse_args(argv)
    root = os.path.abspath(args.root)
    out = args.out or os.path.join(HERE, "reports", os.path.basename(root.rstrip("/")), "figures")
    os.makedirs(out, exist_ok=True)
    stamp = stamp_of(root)
    fig_training(root, args.seed, out, stamp)
    path = os.path.join(root, "report_data.json")
    if os.path.exists(path):
        d = json.load(open(path, encoding="utf-8"))
        fig_team_wheat(d, out, stamp)
        fig_mixed(d, out, stamp)
        fig_teams(d, out, stamp)
        fig_matched(d, out, stamp)
        fig_probe(d, out, stamp)
        fig_planting(d, out, stamp, practice_start(root, args.seed))
    else:
        print(f"{path} not found yet: the battery's figures come after the collect stage")


if __name__ == "__main__":
    main()
