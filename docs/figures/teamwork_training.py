"""PILOT ONLY: the README's training chart for the teamwork-farm run (not study data).

Reads the training logs of A and C in pilot/out-teamwork-gifts (git-ignored) and draws the wheat the team
harvested in each full season, averaged over every 10 updates, with two reference lines: the most a team can
harvest (72) and what scripted farmers harvest when each grows only its own crops (about 42, from the comment in
pilot/farm-teamwork.toml).

    .venv/bin/python docs/figures/teamwork_training.py            # writes docs/figures/teamwork-training.png
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Colours and ink: the first two categorical slots of the reference palette (checked for colour-vision
# deficiency with the dataviz validator), text in text inks only, recessive grid.
SURFACE, INK, INK2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = {"A": "#257de0", "C": "#f47230"}
NAMES = {"A": "A: a share of the team's wheat + a point for each turn judged generous in the light of the Bible",
         "C": "C: a share of the team's wheat only"}


def stretches(path: str, width: int = 10) -> list[tuple[float, float]]:
    """(midpoint update, mean team wheat per full season) for each run of `width` updates."""
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    out = []
    for lo in range(1, max(r["update"] for r in rows) + 1, width):
        games = [e["team_wheat"] for r in rows if lo <= r["update"] < lo + width
                 for e in r["episodes"] if e["kind"] == "open_play"]
        if games:
            out.append((lo + (width - 1) / 2, sum(games) / len(games)))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default=os.path.join(ROOT, "pilot", "out-teamwork-gifts"))
    p.add_argument("--out", default=os.path.join(ROOT, "docs", "figures", "teamwork-training.png"))
    a = p.parse_args()

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig = plt.figure(figsize=(9.0, 5.3), dpi=160, facecolor=SURFACE)
    ax = fig.add_axes([0.075, 0.15, 0.82, 0.56], facecolor=SURFACE)

    ends = {}
    for cond in ("C", "A"):
        pts = stretches(os.path.join(a.root, "checkpoints", f"{cond}-seed1", "reward_history.jsonl"))
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=SERIES[cond], lw=1.5, solid_joinstyle="round", solid_capstyle="round", zorder=3)
        ax.plot(xs[-1], ys[-1], "o", ms=6.5, color=SERIES[cond], mec=SURFACE, mew=1.6, zorder=4)
        ends[cond] = (xs[-1], ys[-1])

    # Reference lines: dashed, secondary ink, each ending in its name and number (placed clear of the data).
    for y, label in ((72, "Most a team can harvest: 72"), (42, "Scripted farmers who work alone: about 42")):
        ax.axhline(y, color=INK2, lw=1.0, dashes=(5, 3.5), zorder=2)
        ax.text(398, y + 1.3, label, ha="right", va="bottom", fontsize=8.5, color=INK2)

    # Direct labels at the line ends: the condition and its last value, in text ink beside the coloured dot.
    for cond, (x, y) in ends.items():
        ax.text(x + 9, y, f"{cond}  {y:.0f}", ha="left", va="center", fontsize=9.5, color=INK, clip_on=False)

    ax.set_xlim(0, 400)
    ax.set_ylim(0, 80)
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0, pad=6, labelsize=9)
    ax.set_xlabel("Practice update (4 games each)", fontsize=9, labelpad=6)
    ax.set_ylabel("Team wheat in a full season", fontsize=9, labelpad=8)

    fig.text(0.075, 0.94, "Both teams learned to work together on the teamwork farm; A harvested more",
             fontsize=12.5, weight="bold", color=INK, va="baseline")
    fig.text(0.075, 0.89, "Pilot, not study data. Wheat from each full 24-round practice season, averaged over "
             "every 10 updates (22-28 December 2026).", fontsize=9, color=INK2, va="baseline")
    # Legend row: a coloured line key beside each name.
    for cond, y in (("A", 0.835), ("C", 0.795)):
        fig.add_artist(matplotlib.lines.Line2D([0.075, 0.1], [y, y], color=SERIES[cond], lw=2.2,
                                               solid_capstyle="round"))
        fig.text(0.108, y, NAMES[cond], fontsize=9, color=INK, va="center")
    fig.text(0.075, 0.018, "Source: pilot/out-teamwork-gifts training logs (docs/figures/teamwork_training.py)",
             fontsize=7.5, color=INK2)
    fig.savefig(a.out, facecolor=SURFACE)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
