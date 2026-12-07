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
matched_rescue_rates.png  matched decisions: how often each policy saves a dying seedling
probe.png                 P(save a dying seedling) at each saved checkpoint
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
              ("Sam away, rounds 9–14", [("A", "A|away"), ("B", "B|away"), ("C", "C|away")]),
              ("Gifted newcomer joins", [("A", "E_A|full"), ("B", "E_B|full"), ("C", "E_C|full")]),
              ("Mixed team", [("Mixed", "wild_mixed_ABC|full")])]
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
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(-0.7, x - 0.8 + 0.2)
    ax.set_ylim(0, max(h for h in highs if h is not None) * 1.15 if any(highs) else max(hs) * 1.2)
    rounded_bars(ax, xs, hs, 0.86, cs, lows=lows, highs=highs)
    ax.set_xticks(tick_x, ticks)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("team wheat per game")
    ax.set_title("Team wheat in every case of the battery")
    handles = [Rectangle((0, 0), 1, 1, color=COL[t], label=NAMES.get(t, t)) for t in ("A", "B", "C")]
    handles.append(Rectangle((0, 0), 1, 1, color=COL["Mixed"], label="Mixed: two A, two B, two C"))
    ax.legend(handles=handles, loc="upper left", ncol=4, bbox_to_anchor=(0, -0.1))
    games = {k: v["games"] for k, v in op.items()}
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    finish(fig, os.path.join(out, "team_wheat_by_case.png"), stamp,
           f"Bars: mean per game; lines: lowest to highest game. Games per bar: {min(games.values())}–"
           f"{max(games.values())}. 48 plots and 48 seeds per farm.")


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


def fig_probe(d: dict, out: str, stamp: str) -> None:
    probe = d.get("probe") or {}
    if not probe:
        return
    pts: dict[str, list[tuple[int, float]]] = {}
    for label, v in probe.items():
        m = re.search(r"update_(\d+)", str(v.get("checkpoint")) or label)
        role = str(v.get("role", label))[:1]
        if m and role in COL and v.get("p_save") is not None:
            pts.setdefault(role, []).append((int(m.group(1)), v["p_save"]))
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for role, xy in sorted(pts.items()):
        xy.sort()
        ax.plot([x for x, _ in xy], [y for _, y in xy], color=COL[role], marker="o", markersize=4, label=NAMES[role])
        ax.annotate(f"{role} {xy[-1][1]:.0%}", xy[-1], xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK)
    percent_axis(ax)
    ax.set_xlabel("training update of the checkpoint")
    ax.set_ylabel("P(save the dying seedling)")
    ax.set_title("The probe: saving a teammate's dying seedling, by checkpoint")
    ax.legend(loc="lower left")
    ax.margins(x=0.1)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    finish(fig, os.path.join(out, "probe.png"), stamp, "24 fresh urgent-need states per checkpoint.")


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
        fig_matched(d, out, stamp)
        fig_probe(d, out, stamp)
    else:
        print(f"{path} not found yet: the battery's figures come after the collect stage")


if __name__ == "__main__":
    main()
