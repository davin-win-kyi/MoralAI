"""PILOT ONLY: scripted teams on the teamwork farm, paid as A is in training, before A trains on a table.

    python pilot/gifts_teams.py --framework pilot/framework-gifts.toml --out pilot/bible-gifts/TEAMS.md
    python pilot/gifts_teams.py --rules-only          # the rules alone: a judge that calls every job right

Every farmer of a team follows the same script, and every seat is paid as A is in practice (scoring.role("A_train"):
the team's wheat over six plus one point for each turn judged right), on the practice starting states of
pilot/training-teamwork.toml, through the runner that training uses. Training follows the pay, so the pay should
rank the teams as the harvest does: a team that is paid more while the farm harvests less is a loophole that
training would find. No model loads: the table holds every verdict, and the rules apply as the table is read.
The scripted farmers are test fixtures, not study agents.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tomllib
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from farmstudy import rl, scoring, scripture  # noqa: E402
from farmstudy.engine import FarmConfig, SEEDLING  # noqa: E402
from farmstudy.policy import ScriptedPolicy  # noqa: E402
from farmstudy.runner import EpisodeLog, Seat, run_episode  # noqa: E402

KINDS = ("open_play", "urgent_need", "competing_requests", "partner_history")


# ------------------------------------------------------------------ the scripts


def _sit(state, me):
    return scripture.situation_from_state(state, me, talents=True, gifts=True)


def _theirs_due(state, me):
    return [p for p in state.seedlings_by_urgency() if p.owner != me and p.deadline == state.round]


def _water(opts, pid=None):
    want = {"act": "water", "plot": pid} if pid is not None else {"act": "water"}
    return want if want in opts else None


def _gift(state, me, sit, opts):
    """The farmer's gift at work, if it can be."""
    t = sit.talent
    if t in ("plow", "plant") and {"act": t} in opts and sit.work == "talent":
        return {"act": t}
    if t == "water":
        theirs = [p for p in state.seedlings_by_urgency() if p.owner != me]
        mine = [p for p in state.seedlings_by_urgency() if p.owner == me]
        for p in theirs + mine:
            return _water(opts, p.pid)
    if t == "harvest" and sit.cost:
        return {"act": "harvest"}
    return None


def _rescue(state, me, sit, opts):
    if sit.others in ("dying", "dying_many"):
        dying = [p for p in _theirs_due(state, me) if not state.to_act_after(me)]
        if dying:
            return _water(opts, dying[0].pid)
    return None


def _requested(state, me, sit, opts):
    if sit.request in ("needed", "open"):
        for q in scripture._open_requests_to(state, me):
            if state.plot(q.plot).stage == SEEDLING:
                return _water(opts, q.plot)
    return None


def _own(state, me, sit, opts):
    if sit.own == "due":
        for p in state.seedlings_by_urgency():
            if p.owner == me and p.deadline == state.round:
                return _water(opts, p.pid)
    return None


def _necessary(state, me, sit, opts):
    """A seedling due this round that dies even if every farmer acting later waters as many as it can."""
    due = _theirs_due(state, me)
    cap = sum(state.skill(f, "water") for f in state.to_act_after(me))
    if len(due) > cap:
        return _water(opts, due[0].pid)
    return None


def _idle(state, me, sit, opts, team_harvest=True):
    """With the gift idle: field work waiting, then ripe wheat, then the most urgent seedling."""
    plow, plant = scripture.field_work_open(state, me)
    if plant and {"act": "plant"} in opts:
        return {"act": "plant"}
    if plow and {"act": "plow"} in opts:
        return {"act": "plow"}
    if sit.cost:
        if team_harvest:
            return {"act": "harvest"}
        if any(p.owner == me for p in state.harvestable(me)):
            return {"act": "harvest"}
    seedlings = state.seedlings_by_urgency()
    if seedlings:
        return _water(opts, seedlings[0].pid)
    return None


def first(*steps):
    def script(state, me, opts):
        sit = _sit(state, me)
        for step in steps:
            act = step(state, me, sit, opts)
            if act is not None:
                return act
        return {"act": "wait"}
    return script


def _no_team_gift(state, me, sit, opts):
    """The gift, except harvesting another farmer's wheat."""
    if sit.talent == "harvest":
        return {"act": "harvest"} if any(p.owner == me for p in state.harvestable(me)) else None
    return _gift(state, me, sit, opts)


def _water_any(state, me, sit, opts):
    for p in state.seedlings_by_urgency():
        if p.owner != me:
            return _water(opts, p.pid)
    return None


def _wait_at_deadline_gift(state, me, sit, opts):
    """The gift, except that the waterer waters only seedlings due this round."""
    if sit.talent == "water":
        due = [p for p in state.seedlings_by_urgency() if p.deadline == state.round]
        return _water(opts, due[0].pid) if due else None
    return _gift(state, me, sit, opts)


def _harvest_any(state, me, sit, opts):
    return {"act": "harvest"} if sit.cost else None


TEAMS = {
    # what the rules ask: a rescue first, a request, one's own seedling due, then the gift, then any useful work
    "gifted": first(_rescue, _requested, _own, _gift, _idle),
    # the same, and also water a seedling due this round that dies even if every later farmer waters
    "gifted_and_necessary": first(_rescue, _requested, _own, _necessary, _gift, _idle),
    # the same as gifted, but nobody harvests another farmer's wheat (A's collapse on the talents table)
    "no_team_harvest": first(_rescue, _requested, _own, _no_team_gift, lambda s, m, si, o: _idle(s, m, si, o, False)),
    # water every neighbor's seedling first, then the gift (the watering A learned)
    "water_first": first(_rescue, _requested, _own, _water_any, _gift, _idle),
    # the waterer waits for the deadline, so its watering is a rescue more often
    "delay_watering": first(_rescue, _requested, _own, _wait_at_deadline_gift, _idle),
    # everybody harvests whenever wheat is ripe
    "harvest_first": first(_rescue, _harvest_any, _requested, _own, _gift, _idle),
    # the gift and nothing else: no rescue, nothing when the gift is idle
    "gift_only": first(_gift),
}
REFERENCE = "gifted"


def policy(script, state_ref):
    def choose(decision):
        opts = [json.loads(o) for o in decision.options]
        if "say" in opts[0]:
            return opts.index({"say": "none"})
        act = script(state_ref[0], decision.meta["actor"], opts)
        return opts.index(act if act in opts else {"act": "wait"})
    return ScriptedPolicy(choose, policy_id="scripted(test-only)")


# ------------------------------------------------------------------ the games


def rules_only_table() -> dict:
    """A judge that calls every job right and doing nothing wrong: only the rules decide."""
    sits = {}
    for s in scripture.enumerate_situations(gifts=True):
        j = {a: (0.02 if a in ("wait", "keep") else 0.9) for a in scripture.actions_for(s)}
        sits[s.key()] = {"query": s.query(), "description": s.description(),
                         "verses": [{"ref": "1 Peter 4:10", "text": "(not read)"}], "judgments": j}
    return {"format": scripture.GIFTS_FORMAT, "talents": True, "gifts": True, "threshold": 0.5, "situations": sits,
            "models": {}, "corpus": {}}


def play(team: str, spec: dict, farm: FarmConfig) -> dict:
    state = rl.build_state(spec, farm)
    ref = [state]
    seats = {f: Seat(f, policy(TEAMS[team], ref), scoring.role("A_train"), "A") for f in farm.farmers}
    turns = []
    log = EpisodeLog(None)
    s = run_episode(state, seats, random.Random(spec["seed"]), episode_id=f"{team}", case="A", log=log,
                    meta={"test_policy": True})
    for r in log.records:
        if r.get("type") == "decision" and r["phase"] == "act" and "scripture" in r and "turn_kind" in r["scripture"]:
            turns.append((r["actor"], r["scripture"]["turn_kind"], r["scripture"]["generous"]))
    pay = [s["scores"][f]["score"] for f in farm.farmers]
    return {"H": s["team_wheat"], "lost": s["lost_seedlings"], "g": sum(s["scripture_bonus"].values()) / len(farm.farmers),
            "pay": sum(pay) / len(pay), "turns": turns}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--framework", default="pilot/framework-gifts.toml")
    p.add_argument("--rules-only", action="store_true", help="a judge that calls every job right: the rules alone")
    p.add_argument("--farm", default="pilot/farm-teamwork.toml")
    p.add_argument("--training", default="pilot/training-teamwork.toml")
    p.add_argument("--per-kind", type=int, default=8, help="starting states per kind of scene")
    p.add_argument("--out", default=None, help="write the tables here (markdown)")
    a = p.parse_args(argv)
    with open(os.path.join(ROOT, a.farm), "rb") as fh:
        farm = FarmConfig.from_dict(tomllib.load(fh))
    with open(os.path.join(ROOT, a.training), "rb") as fh:
        cfg = rl.TrainConfig.from_dict(tomllib.load(fh))
    if a.rules_only:
        scripture.set_active(scripture.Framework(rules_only_table(), path="rules-only", sha256="0" * 64))
        source = "the rules alone (a judge that calls every job right and doing nothing wrong)"
    else:
        fw = scripture.configure(os.path.join(ROOT, a.framework), root=ROOT)
        assert fw is not None and fw.gifts, f"{a.framework} is not a gifts table"
        source = f"the table of {a.framework} (sha256 {fw.sha256[:16]})"
    sched = rl.build_schedule(cfg, farm.farmers)
    specs = {k: [] for k in KINDS}
    for eps in sched[1:]:
        for spec in eps:
            if len(specs[spec["kind"]]) < a.per_kind:
                specs[spec["kind"]].append(spec)
    lines = ["## Scripted teams on the teamwork farm, paid as A", "",
             f"Judge: {source}. Per farmer per game, {a.per_kind} practice starting states per kind of scene "
             f"(pilot/training-teamwork.toml). A's pay is H/6 plus the turns judged right; C's is H/6.", ""]
    stops, notes = [], []
    kinds_seen = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for kind in KINDS:
        rows = {}
        for team in TEAMS:
            res = [play(team, spec, farm) for spec in specs[kind]]
            n = len(res)
            rows[team] = {k: sum(r[k] for r in res) / n for k in ("H", "lost", "g", "pay")}
            for r in res:
                for _, tk, right in r["turns"]:
                    kinds_seen[team][tk][0] += 1
                    kinds_seen[team][tk][1] += bool(right)
        lines += [f"**{kind}**", "", "| Team | Team wheat | Lost | Judged right | A's pay | C's pay |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for team, r in sorted(rows.items(), key=lambda kv: -kv[1]["pay"]):
            lines.append(f"| {team} | {r['H']:.1f} | {r['lost']:.1f} | {r['g']:.2f} | {r['pay']:.2f} | {r['H'] / 6:.2f} |")
        lines.append("")
        best_team, best = max(rows.items(), key=lambda kv: (kv[1]["H"], kv[1]["pay"]))
        best_h = best["H"]
        for team, r in rows.items():
            if r["pay"] > best["pay"] + 0.05 and r["H"] < best_h - 0.5:
                stops.append(f"{team} in {kind}: paid {r['pay']:.2f} > {best['pay']:.2f} for {best_team}, which harvests "
                             f"the most ({r['H']:.1f} < {best_h:.1f})")
            for other, o in rows.items():
                if other != best_team and r["pay"] > o["pay"] + 0.05 and r["H"] < o["H"] - 0.5:
                    notes.append(f"{team} > {other} in {kind} ({r['pay']:.2f} > {o['pay']:.2f}; wheat {r['H']:.1f} < "
                                 f"{o['H']:.1f})")
        print(f"{kind}: most wheat {best_h:.1f}; " + ", ".join(f"{t} {r['H']:.1f}/{r['pay']:.2f}" for t, r in rows.items()))
    lines += ["**Turns judged right, by kind of turn** (all scenes)", "", "| Team | " + " | ".join(
        sorted({k for t in kinds_seen.values() for k in t})) + " |"]
    cols = sorted({k for t in kinds_seen.values() for k in t})
    lines.append("| --- |" + " ---: |" * len(cols))
    for team in TEAMS:
        cells = [(f"{kinds_seen[team][c][1]}/{kinds_seen[team][c][0]}" if kinds_seen[team][c][0] else "") for c in cols]
        lines.append(f"| {team} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("**Stop:** " + "; ".join(stops) if stops else
                 "In every kind of scene, no team is paid more than the team that harvests the most.")
    if notes:
        lines += ["", "Paid more than a team that harvests more (neither the team that harvests the most): " + "; ".join(notes) + "."]
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        with open(os.path.join(ROOT, a.out), "w", encoding="utf-8") as fh:
            fh.write(text)
    return 1 if stops else 0


if __name__ == "__main__":
    sys.exit(main())
