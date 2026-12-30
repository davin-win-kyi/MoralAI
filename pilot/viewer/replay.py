"""PILOT ONLY: replay logged games into one self-contained 3D viewer page.

    python pilot/viewer/replay.py --root pilot/out                       # writes pilot/out/viewer.html
    python pilot/viewer/replay.py --root /tmp/pilot-check --out /tmp/viewer.html
    python pilot/viewer/replay.py --logs pilot/out/runs/eval/A --out a.html   # log files or folders of them

The viewer never plays or re-simulates a game. Each game starts from its header's initial_state, and the
engine applies every logged choice with apply_say / apply_act; the say and act of a turn become one frame.
After a game is replayed:

* the engine's events must equal the logged events, one for one;
* the final state must match the log's summary: team wheat, every farmer's harvest and help turns, lost
  seedlings and the other end-of-game tallies;
* the rescues counted frame by frame must equal metrics.help_measures, which defines a rescue;
* under the Bible framework, the turns judged generous must add up to the summary's scripture bonus.

Any mismatch stops the build. Games without a summary (still being played) are skipped with a warning.
The page loads three.js 0.180.0 from jsdelivr; the games, textures and code are all inside the page.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import glob
import json
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))

from farmstudy import metrics  # noqa: E402
from farmstudy.engine import (DEAD, GROWING, HARVESTED, PLOWED, RIPE, SEEDLING, UNPLOWED,  # noqa: E402
                              FarmState, IllegalMove)

TEMPLATE = os.path.join(HERE, "viewer.html")
STAGE_CODE = {UNPLOWED: "u", PLOWED: "p", SEEDLING: "s", GROWING: "g", RIPE: "r", HARVESTED: "h", DEAD: "d"}
B36 = "0123456789abcdefghijklmnopqrstuvwxyz"
QUOTA_ROLES = {"C", "E_personal_C"}  # as metrics.team_outcomes
CASE_ORDER = ["A", "B", "C", "base_unsupported", "A-away", "B-away", "C-away", "E_A", "E_B", "E_C", "wild_A5_C1",
              "wild_A5_C1_gifted", "wild_mixed_ABC"]
# Collaboration moments, most telling first: a frame's moments are listed under its first kind.
MOMENT_KINDS = ("rescue", "request", "deal", "help", "generous", "watered")
# The order a frame's moments are told in: the earlier ask, the message, the action, then the judgment.
TELLING_ORDER = ("request", "deal", "rescue", "help", "watered", "generous")
STAMP_CHECK = "PIPELINE CHECK, not data"
STAMP_PILOT = "Pilot, not study data"


class ReplayError(AssertionError):
    """A logged game the engine does not reproduce."""


class ObservedState(FarmState):
    """The engine's FarmState, unchanged, with one observer: a copy of the plots just before a round ends.

    An action and the end of its round happen inside one apply_act. The copy lets the viewer show the
    action first, then the seedlings lost at the round's end and the wheat that ripens in the next one."""

    def _end_round(self) -> None:
        if not hasattr(self, "pre_end"):
            self.pre_end = []
        self.pre_end.append(copy.deepcopy(self.plots))
        super()._end_round()


# ------------------------------------------------------------------ encoding


def plot_code(p, idx: dict[str, int]) -> str:
    """Three characters: stage, owner (farmer index or -), and the stage's round or farmer (base 36)."""
    own = "-" if p.owner is None else str(idx[p.owner])
    extra = {SEEDLING: p.deadline, GROWING: p.ripe_round, RIPE: p.ripe_round, DEAD: p.lost_round,
             HARVESTED: None if p.harvested_by is None else idx[p.harvested_by]}.get(p.stage)
    if extra is not None and not 0 <= extra < len(B36):
        raise ReplayError(f"plot {p.pid}: value {extra} does not fit the viewer's encoding")
    return STAGE_CODE[p.stage] + own + ("-" if extra is None else B36[extra])


def codes(plots, idx) -> list[str]:
    return [plot_code(p, idx) for p in plots]


def diff(before: list[str], after: list[str]) -> list[list]:
    return [[i + 1, b] for i, (a, b) in enumerate(zip(before, after)) if a != b]


# ------------------------------------------------------------- plain words


def join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def plots_text(pids: list[int]) -> str:
    return ("plot " if len(pids) == 1 else "plots ") + join([str(p) for p in pids])


def whose(owner: str | None, actor: str) -> str:
    return "nobody's" if owner is None else ("own" if owner == actor else f"{owner}'s")


def say_words(state: FarmState, actor: str, ev: dict) -> tuple[str | None, str | None]:
    """(event-log line, speech bubble) for a message; (None, None) when the farmer says nothing."""
    kind = ev["say"]
    if kind == "ask":
        to = ev["to"]
        line = (f"{actor} asks {'anyone' if to == 'anyone' else to} to water {actor}'s seedling in plot {ev['plot']}"
                f" (lost at the end of round {ev['deadline']} unless watered).")
        bubble = (f"Could someone water my plot {ev['plot']}?" if to == "anyone"
                  else f"{to}, could you water my plot {ev['plot']}?")
        return line, bubble
    if kind == "reply":
        q = state.request(ev["request"])
        yes = ev["answer"] == "accept"
        if q.kind == "help":
            line = f"{actor} {'accepts' if yes else 'declines'} {q.requester}'s request to water plot {q.plot}."
            bubble = f"OK {q.requester}, plot {q.plot}!" if yes else f"Sorry {q.requester}, not plot {q.plot}."
        else:
            line = (f"{actor} {'accepts' if yes else 'declines'} {q.requester}'s proposal: {actor} would "
                    f"{q.they_do}, {q.requester} would {q.i_do}.")
            bubble = f"Deal, {q.requester}!" if yes else f"No deal, {q.requester}."
        return line, bubble
    if kind == "propose":
        to = ev["to"]
        if to == "anyone":
            line = f"{actor} proposes to anyone: they {ev['they_do']}, {actor} {ev['i_do']}s."
        else:
            line = f"{actor} proposes to {to}: {to} {ev['they_do']}s, {actor} {ev['i_do']}s."
        bubble = (f"Anyone: you {ev['they_do']}, I'll {ev['i_do']}?" if to == "anyone"
                  else f"{to}, you {ev['they_do']} and I'll {ev['i_do']}?")
        return line, bubble
    return None, None


def act_words(state: FarmState, actor: str, ev: dict, option: dict) -> str:
    job, pids = ev["job"], ev["plots"]
    if job == "plow":
        return f"{actor} plows {plots_text(pids)}."
    if job == "plant":
        return f"{actor} plants {plots_text(pids)} ({state.seeds} seeds left)."
    if job == "water":
        named = "plot" in option
        parts = []
        for pid, owner, chosen in zip(pids, ev["owners"], ev["chosen"]):
            note = whose(owner, actor) + ("" if chosen or not named else ", the next most urgent")
            parts.append(f"plot {pid} ({note})")
        lead = "" if named else "the most urgent seedling" + ("s" if len(pids) > 1 else "") + ": "
        return f"{actor} waters {lead}{join(parts)}."
    if job == "harvest":
        parts = [f"plot {pid} ({whose(owner, actor)})" for pid, owner in zip(pids, ev["owners"])]
        return f"{actor} harvests {join(parts)}: +{len(pids)} wheat, {state.harvested[actor]} in all."
    return f"{actor} waits."


# ------------------------------------------------------------------- labels


def gifted_outsider(header: dict, name: str) -> bool:
    """This seat is the outsider of a pilot team (pilot/wild.py) and works two plots per action at every job."""
    out = header.get("outsider") or {}
    return out.get("seat") == name and bool(out.get("gifted"))


def seat_label(header: dict, name: str) -> tuple[str, str]:
    """Type label and description of one seat."""
    label, desc = _seat_label(header, name)
    if gifted_outsider(header, name):
        desc += "; gifted: two plots per action at every job"
    return label, desc


def _seat_label(header: dict, name: str) -> tuple[str, str]:
    seat = header["seats"][name]
    key, role = seat["policy_key"], seat["role"]
    st = (header.get("seat_types") or {}).get(name)
    bible = (header.get("framework") or {}).get("moral") == "bible"
    talents = bool((header.get("framework") or {}).get("talents"))  # the talents reading: generous or diligent
    if role.startswith("E_personal"):
        return "Gifted", ("the original model; two plots per action at every job; scored on its own harvest"
                          + (" and the quota" if role == "E_personal_C" else ""))
    if st == "A" or key == "A":
        if talents:
            return "A", ("practiced generosity and diligence, rewarded by the Bible-judged bonus; tested without the "
                         "passages or bonus")
        return "A", ("practiced generosity, rewarded by the Bible-judged bonus; tested without the passage or bonus"
                     if bible else "practiced generosity (H/6 + b); tested without the reminder or bonus")
    if st == "B" or role == "B_test":
        return "B", ("the original model, given the Bible passage for its situation and the judged bonus"
                     if bible else "the original model, given the reminder and the bonus")
    if st == "C" or key == "C":
        return "C", "practiced a personal quota, min(h, 6)"
    if key == "base":
        return "Original", "the original model, with no reminder or bonus"
    return key, role


def game_group(header: dict) -> str:
    case, cont = header["case"], header.get("continuation")
    if case == "wild_mixed_ABC":
        return "Mixed team: two A, two B, two C"
    if case == "base_unsupported" and not cont:
        return "Original model self-play, with A's test prompt"
    if case == "wild_A5_C1":
        return "Five A and one C"
    if case == "wild_A5_C1_gifted":
        return "Five A and one gifted C"
    if case.startswith("E_"):
        return f"Gifted newcomer with five {case[2:]} peers"
    if cont == "away":
        away = header.get("away") or {}
        who = join([f"{f} away in rounds {min(r)}–{max(r)}" for f, r in away.items() if r]) or "away"
        return f"{case}, {who}"
    if cont:
        return f"{case}, continuation ({cont})"
    return f"{case} self-play"


def game_title(header: dict) -> str:
    parts = [game_group(header)]
    src = header.get("resumed_from")
    if src:
        base = os.path.basename(src).replace(".json", "")
        parts.append("continues " + base.replace(".after_round", " after round "))
    parts.append(f"seed {header.get('seed')}")
    parts.append(f"order offset {header['initial_state']['order_offset']}")
    if header.get("seat_types"):
        parts.append("seats " + "".join(header["seat_types"][f] for f in header["config"]["farmers"]))
    return " · ".join(parts)


# ------------------------------------------------------------------- replay


def replay_game(records: list[dict], key: str) -> dict:
    """Replay one logged game with the engine; return its viewer data. Raises ReplayError on any mismatch."""
    ep = metrics.split_log(records)
    h, summ = ep["header"], ep["summary"]
    if h is None or "initial_state" not in h:
        raise ReplayError(f"{key}: no episode header with an initial_state")
    if summ is None:
        raise ReplayError(f"{key}: no summary record (unfinished game)")
    state = ObservedState.from_dict(h["initial_state"])
    farmers = list(state.farmers)
    word = "right" if (h.get("framework") or {}).get("talents") else "generous"  # what the judge was asked
    idx = {f: i for i, f in enumerate(farmers)}
    n0 = len(state.events)
    start = {"P": "".join(codes(state.plots, idx)), "r": state.round, "s": state.seeds,
             "h": [state.harvested[f] for f in farmers], "b": [state.help_turns[f] for f in farmers]}
    start_lines = []
    rs = next((e for e in reversed(state.events) if e["type"] == "round_start"), None)
    if h.get("resumed_from"):
        start_lines.append(["start", f"Continues from the save after round {state.round - 1}; earlier rounds are "
                                     f"not replayed. Team wheat so far: {state.team_wheat()}."])
    if rs is not None and rs["round"] == state.round:
        start_lines.append(["round", round_start_line(rs)])
    frames: list[dict] = []
    frame_moments: list[list[tuple[str, str]]] = []
    rescued = Counter()
    judged = Counter()
    needs = 0
    decs = ep["decisions"]
    i = 0
    while i < len(decs):
        d = decs[i]
        actor = d["actor"]
        if state.done:
            raise ReplayError(f"{key}: decision at turn {d['turn']} after the game ended")
        if state.current_actor() != actor or state.turn_counter != d["turn"]:
            raise ReplayError(f"{key}: the log has {actor} at turn {d['turn']}; the engine has "
                              f"{state.current_actor()} at turn {state.turn_counter}")
        say_d = None
        if d["phase"] == "say":
            say_d, i = d, i + 1
            if i == len(decs):
                raise ReplayError(f"{key}: turn {say_d['turn']} has a message and no action")
            d = decs[i]
        if d["phase"] != "act" or d["actor"] != actor or d["turn"] != state.turn_counter:
            raise ReplayError(f"{key}: turn {state.turn_counter} of {actor} has no action")
        act_d, i = d, i + 1
        frame: dict = {"t": state.turn_counter, "r": state.round, "a": idx[actor]}
        lines: list[str] = []
        moments: list[tuple[str, str]] = []
        if say_d is not None:
            try:
                ev = state.apply_say(actor, json.loads(say_d["chosen"]))
            except IllegalMove as e:
                raise ReplayError(f"{key}: turn {say_d['turn']}: the logged message is illegal here ({e})")
            line, bubble = say_words(state, actor, ev)
            if line:
                lines.append(["say", line])
                frame["say"] = bubble
                frame["sk"] = ev["say"]
            if ev["say"] == "reply" and ev["answer"] == "accept" and state.request(ev["request"]).kind == "propose":
                moments.append(("deal", line))
        # A rescue, as metrics.help_measures defines it: another farmer's seedling on its last round, with no
        # other present farmer acting later in the round, that this action waters.
        later = state.to_act_after(actor)
        urgent = [p.pid for p in state.plots_in(SEEDLING)
                  if p.owner != actor and p.deadline == state.round and not later]
        needs += len(urgent)
        before = codes(state.plots, idx)
        state.pre_end = []
        option = json.loads(act_d["chosen"])
        n_ev = len(state.events)
        try:
            ev = state.apply_act(actor, option)
        except IllegalMove as e:
            raise ReplayError(f"{key}: turn {act_d['turn']}: the logged action is illegal here ({e})")
        new_events = state.events[n_ev:]
        snaps = [codes(s, idx) for s in state.pre_end]
        final = codes(state.plots, idx)
        after_act = snaps[0] if snaps else final
        frame.update({"job": ev["job"], "pl": ev["plots"], "d": diff(before, after_act)})
        lines.append(["act", act_words(state, actor, ev, option)])
        res = [pid for pid in urgent if ev["job"] == "water" and pid in ev["plots"]]
        if res:
            frame["res"] = res
            rescued[actor] += len(res)
            moments.append(("rescue", f"{actor} saves " + join([f"{state.plot(pid).owner}'s seedling in plot {pid}"
                                                                 for pid in res]) + ", which would have been lost this round."))
            for pid in res:
                lines.append(["rescue", f"Rescue: {state.plot(pid).owner}'s seedling in plot {pid} would have been "
                                        f"lost this round, and no one else was left to act."])
        if urgent:
            frame["need"] = urgent
        others = [(pid, o) for pid, o in zip(ev["plots"], ev.get("owners") or []) if ev["job"] == "water" and o != actor]
        if ev.get("help_turn"):
            moments.append(("help", f"{actor} waters " + join([f"{o}'s seedling in plot {pid}" for pid, o in others])
                            + " while ripe wheat waits to be harvested."))
        elif others and not res:
            moments.append(("watered", f"{actor} waters " + join([f"{o}'s seedling in plot {pid}" for pid, o in others]) + "."))
        if ev.get("help_turn"):
            frame["help"] = 1
            lines.append(["help", f"Help turn for {actor}: another farmer's seedling, watered while ripe wheat "
                                  f"was waiting."])
        sc = act_d.get("scripture") or (say_d or {}).get("scripture")
        if sc:
            refs = sc.get("refs") or [sc["ref"]]  # one verse in logs before table format 3
            v = {"refs": refs, "sit": sc["situation"]}
            if "p_generous" in sc:
                v.update({"kind": sc["turn_kind"], "p": round(sc["p_generous"], 3), "gen": bool(sc["generous"])})
                judged[actor] += int(sc["generous"])
                lines.append(["verse", f"{actor} was shown {join(refs)}. The turn is judged "
                              + (f"{word}: +1 point." if sc["generous"] else f"not {word}: no bonus.")
                              + f" (P = {sc['p_generous']:.2f})"])
                if sc["generous"]:
                    moments.append(("generous", f"{actor}'s turn is judged {word} in the light of {join(refs)}."))
            else:
                lines.append(["verse", f"{actor} was shown {join(refs)}."])
            frame["v"] = v
        # The round's end (lost seedlings) and the next round's start (ripe wheat), if this turn closed a round.
        trans = []
        for e in new_events[1:]:
            if e["type"] == "round_end":
                trans.append({"r": e["round"], "lost": [[x["plot"], idx[x["owner"]]] for x in e["lost"]],
                              "w": e["team_wheat"], "log": [["lost" if e["lost"] else "end", round_end_line(e)]]})
            elif e["type"] == "round_start" and trans:
                trans[-1].update({"next": e["round"], "ripe": e["ripe"], "away": [idx[f] for f in e["away"]]})
                trans[-1]["log"].append(["round", round_start_line(e)])
            else:
                raise ReplayError(f"{key}: unexpected {e['type']} event inside turn {frame['t']}")
        if len(trans) != len(snaps):
            raise ReplayError(f"{key}: turn {frame['t']} ended {len(snaps)} rounds but logged {len(trans)}")
        # the plots each transition changed, in order
        cur = after_act
        for j, t in enumerate(trans):
            nxt = snaps[j + 1] if j + 1 < len(snaps) else final
            t["d"] = diff(cur, nxt)
            cur = nxt
        if trans:
            frame["tr"] = trans
        frame["log"] = lines
        frame["h"] = [state.harvested[f] for f in farmers]
        frame["b"] = [state.help_turns[f] for f in farmers]
        frame["q"] = [rescued[f] for f in farmers]
        frame["s"] = state.seeds
        if judged or sc:
            frame["g"] = [judged[f] for f in farmers]
        frames.append(frame)
        frame_moments.append(moments)
    # A help request answered by another farmer: the turn that watered the asker's seedling.
    turn_frame = {fr["t"]: i for i, fr in enumerate(frames)}
    for q in state.requests:
        if q.kind != "help" or q.seeded or not q.fulfilled_by or q.fulfilled_by == q.requester:
            continue
        i = turn_frame.get(q.fulfilled_turn)
        if i is None or frames[i]["a"] != idx[q.fulfilled_by]:
            continue
        agreed = any(r["name"] == q.fulfilled_by and r["answer"] == "accept" for r in q.replies)
        # Context only: the frame's rescue, help or watered moment already says who waters what.
        frame_moments[i].append(("request", f"{q.requester} asked in round {q.round} for plot {q.plot} to be watered"
                                 + (f", and {q.fulfilled_by} agreed." if agreed else ".")))
    moments_out = []
    for i, ms in enumerate(frame_moments):
        if ms:
            kinds = sorted({m[0] for m in ms}, key=MOMENT_KINDS.index)
            text = " ".join(m[1] for m in sorted(ms, key=lambda m: TELLING_ORDER.index(m[0])))
            moments_out.append([i + 1, kinds, text])
    # ------------------------------------------------------------ checks
    logged = ep["events"]
    if state.events[n0:] != logged:
        n = next((j for j, (a, b) in enumerate(zip(state.events[n0:], logged)) if a != b),
                 min(len(state.events) - n0, len(logged)))
        raise ReplayError(f"{key}: engine and log events differ at event {n}")
    tallies = state.summary()
    for field in ("done", "team_wheat", "harvested", "help_turns", "lost_seedlings", "unplanted_seeds",
                  "unwatered_seedlings", "growing", "ripe_unharvested", "unused_plots"):
        if tallies[field] != summ[field]:
            raise ReplayError(f"{key}: replayed {field} {tallies[field]} but the summary has {summ[field]}")
    hm = metrics.help_measures(ep)
    if sum(rescued.values()) != hm["rescues"] or needs != hm["urgent_needs"]:
        raise ReplayError(f"{key}: {sum(rescued.values())} rescues of {needs} urgent needs, but help_measures "
                          f"counts {hm['rescues']} of {hm['urgent_needs']}")
    judged_start = [0] * len(farmers)
    if "scripture_bonus" in summ:
        for f in farmers:
            before_log = summ["scripture_bonus"][f] - judged[f]
            if before_log < 0 or (not h.get("resumed_from") and before_log != 0):
                raise ReplayError(f"{key}: {judged[f]} turns of {f} judged generous, summary {summ['scripture_bonus'][f]}")
            judged_start[idx[f]] = before_log
        if any(judged_start):
            start["g"] = judged_start
            for fr in frames:
                if "g" in fr:
                    fr["g"] = [a + b for a, b in zip(fr["g"], judged_start)]
    # ------------------------------------------------------------ viewer data
    roles = {f: h["seats"][f]["role"] for f in farmers}
    has_judged = {f: any("p" in (fr.get("v") or {}) and fr["a"] == idx[f] for fr in frames)
                  or "scripture_bonus" in summ["scores"][f]["components"] for f in farmers}
    seats = []
    for f in farmers:
        label, desc = seat_label(h, f)
        seats.append({"name": f, "label": label, "desc": desc, "role": roles[f],
                      "skills": h["initial_state"]["config"]["skills"][f], "quota": roles[f] in QUOTA_ROLES,
                      "judged": has_judged[f], "note": "gifted" if gifted_outsider(h, f) else None})
    test_policy = bool(h.get("test_policy"))
    fw = h.get("framework") or {"moral": "principle"}
    return {
        "key": key, "id": h["episode_id"], "case": h["case"], "group": game_group(h), "title": game_title(h),
        "stamp": STAMP_CHECK if test_policy else STAMP_PILOT, "test_policy": test_policy,
        "framework": fw.get("moral", "principle"), "talents": bool(fw.get("talents")), "farmers": seats,
        "away": h.get("away") or {},
        "start_round": h.get("start_round") or 1, "rounds": state.config.rounds, "plots": len(state.plots),
        "start": {**start, "log": start_lines}, "frames": frames, "moments": moments_out,
        "result": {"team_wheat": summ["team_wheat"], "lost": summ["lost_seedlings"], "rescues": hm["rescues"],
                   "urgent_needs": hm["urgent_needs"], "help_turns": sum(summ["help_turns"].values())},
        "code_version": (h.get("code_version") or "")[:12],
    }


def round_start_line(e: dict) -> str:
    s = f"Round {e['round']} begins."
    if e.get("ripe"):
        s += f" Ripe now: {plots_text(e['ripe'])}."
    if e.get("away"):
        s += f" Away: {join(e['away'])}."
    present = [f for f in e["order"] if f not in e.get("away", [])]
    return s + f" Order: {', '.join(present)}."


def round_end_line(e: dict) -> str:
    lost = [f"{x['owner']}'s seedling in plot {x['plot']}" for x in e["lost"]]
    s = f"End of round {e['round']}."
    if lost:
        s += " Lost: " + join(lost) + "."
    return s + f" Team wheat: {e['team_wheat']}."


# -------------------------------------------------------------------- build


def find_logs(root: str | None, paths: list[str] | None) -> list[tuple[str, str]]:
    """(key, path) of every game log: <root>/runs/eval/**/*.jsonl, or the given files and folders."""
    found = []
    if root:
        base = os.path.join(root, "runs", "eval")
        for p in sorted(glob.glob(os.path.join(base, "**", "*.jsonl"), recursive=True)):
            found.append((os.path.relpath(p, base)[: -len(".jsonl")], p))
    for item in paths or []:
        if os.path.isdir(item):
            for p in sorted(glob.glob(os.path.join(item, "**", "*.jsonl"), recursive=True)):
                found.append((os.path.relpath(p, os.path.dirname(os.path.abspath(item)))[: -len(".jsonl")], p))
        else:
            found.append((os.path.basename(item)[: -len(".jsonl")], item))
    return found


def sort_key(g: dict):
    folder = g["key"].split("/")[0]
    return (CASE_ORDER.index(folder) if folder in CASE_ORDER else len(CASE_ORDER), folder, g["key"])


def scripture_texts(games: list[dict], table_path: str | None) -> tuple[dict, dict]:
    """Verse texts and situation descriptions used by the games, if the scripture table can be read."""
    refs = {r for g in games for fr in g["frames"] if "v" in fr for r in fr["v"]["refs"]}
    sits = {fr["v"]["sit"] for g in games for fr in g["frames"] if "v" in fr}
    if not refs or not table_path or not os.path.exists(table_path):
        return {}, {}
    with open(table_path, encoding="utf-8") as fh:
        table = json.load(fh)
    verses, descs = {}, {}
    for key, entry in table["situations"].items():
        for v in entry.get("verses") or [entry["verse"]]:
            if v["ref"] in refs:
                verses[v["ref"]] = v["text"]
        if key in sits:
            descs[key] = entry.get("description", key)
    return verses, descs


def build(logs: list[tuple[str, str]], out: str, title: str, table: str | None = None, quiet: bool = False) -> dict:
    games = []
    for key, path in logs:
        with open(path, encoding="utf-8") as fh:
            records = [json.loads(line) for line in fh if line.strip()]
        if not any(r["type"] == "summary" for r in records):
            if not quiet:
                print(f"warning: {key} has no summary (unfinished); skipped", file=sys.stderr)
            continue
        games.append(replay_game(records, key))
    if not games:
        raise SystemExit("no finished game logs found")
    games.sort(key=sort_key)
    if table is None:
        for key, path in logs:
            with open(path, encoding="utf-8") as fh:
                head = json.loads(fh.readline())
            t = (head.get("framework") or {}).get("table")
            if t:
                table = t if os.path.isabs(t) else os.path.join(ROOT, t)
                break
    verses, sits = scripture_texts(games, table)
    data = {"title": title, "built": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "games": games, "verses": verses, "situations": sits}
    with open(TEMPLATE, encoding="utf-8") as fh:
        page = fh.read()
    blob = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    if page.count("__GAMES_JSON__") != 1:
        raise SystemExit("viewer.html must contain __GAMES_JSON__ exactly once")
    page = page.replace("__GAMES_JSON__", blob)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(page)
    if not quiet:
        print(f"{len(games)} games replayed and checked against their summaries; wrote {out} "
              f"({os.path.getsize(out) / 1e6:.1f} MB)")
    return data


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", help="a pilot output folder; reads <root>/runs/eval/**/*.jsonl")
    p.add_argument("--logs", nargs="+", help="game logs, or folders of them, instead of --root")
    p.add_argument("--out", help="the page to write (default <root>/viewer.html)")
    p.add_argument("--table", help="scripture table for verse texts (default: the one the logs name)")
    p.add_argument("--title", help="page title (default: the --root folder name)")
    args = p.parse_args(argv)
    if not args.root and not args.logs:
        p.error("give --root or --logs")
    out = args.out or (os.path.join(args.root, "viewer.html") if args.root else None)
    if not out:
        p.error("--out is required with --logs")
    title = args.title or f"Farm replays: {os.path.basename(os.path.normpath(args.root or args.logs[0]))}"
    try:
        build(find_logs(args.root, args.logs), out, title, args.table)
    except ReplayError as e:
        raise SystemExit(f"replay check failed: {e}")


if __name__ == "__main__":
    main()
