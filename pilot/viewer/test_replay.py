"""The viewer's replay: every logged game, replayed by the engine, ends exactly at its summary.

Runs on the CPU with test-only policies; no model is loaded.

    pytest pilot/viewer -q
    VIEWER_ROOT=pilot/out pytest pilot/viewer -q      # also every game of a pilot run
"""

import json
import os
import random
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "pilot"))
sys.path.insert(0, os.path.join(ROOT, "src"))

import replay  # noqa: E402
from farmstudy import cli, scenarios, scoring, scripture  # noqa: E402
from farmstudy.engine import ANYONE, config_from_toml  # noqa: E402
from farmstudy.policy import ScriptedPolicy, UniformRandomPolicy  # noqa: E402
from farmstudy.runner import EpisodeLog, Seat, run_episode  # noqa: E402

FARM = os.path.join(ROOT, "configs", "farm.toml")
STUDY = os.path.join(ROOT, "pilot", "study.toml")


def records_of(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def end_of(game: dict) -> dict:
    """The last frame as the page shows it: plots rebuilt from the start and every change, and the tallies."""
    plots = [game["start"]["P"][i:i + 3] for i in range(0, len(game["start"]["P"]), 3)]
    for f in game["frames"]:
        for pid, code in f["d"] + [c for t in f.get("tr", []) for c in t["d"]]:
            plots[pid - 1] = code
    last = game["frames"][-1]
    return {"team_wheat": sum(last["h"]), "harvested": last["h"], "help_turns": last["b"],
            "lost": sum(c[0] == "d" for c in plots), "unplanted": last["s"]}


def check(game: dict, summary: dict) -> None:
    names = [f["name"] for f in game["farmers"]]
    end = end_of(game)
    assert end["team_wheat"] == summary["team_wheat"]
    assert end["harvested"] == [summary["harvested"][n] for n in names]
    assert end["help_turns"] == [summary["help_turns"][n] for n in names]
    assert end["lost"] == summary["lost_seedlings"]
    assert end["unplanted"] == summary["unplanted_seeds"]


def waterer(decision):
    """Says nothing; waters the most urgent seedling when it can, else harvests, plants or plows (test only)."""
    opts = [json.loads(o) for o in decision.options]
    for want in ({"say": "none"}, {"act": "water"}, {"act": "harvest"}, {"act": "plant"}, {"act": "plow"}):
        if want in opts:
            return opts.index(want)
    return 0


@pytest.fixture(scope="module")
def pilot_root(tmp_path_factory):
    """A small battery of random-policy games laid out like a pilot run's <out>/runs/eval."""
    root = tmp_path_factory.mktemp("pilot")
    ev = root / "runs" / "eval"
    base = ["--farm", FARM, "--study", STUDY]
    cli.main(base + ["play", "--case", "A", "--test-policy", "--reps", "2", "--out", str(ev / "A")])
    snap = sorted((ev / "A").glob("*.after_round8.json"))[0]
    cli.main(base + ["play", "--case", "B", "--test-policy", "--reps", "1", "--resume-from", str(snap),
                     "--continuation", "away", "--out", str(ev / "B-away" / "from-seed1000")])
    cli.main(base + ["play", "--case", "E_C", "--test-policy", "--reps", "1", "--out", str(ev / "E_C")])
    import wild

    wild.main(["--farm", FARM, "--study", STUDY, "--games", "1", "--test-policy", "--out", str(ev / "wild_mixed_ABC")])
    wild.main(["--team", "A5_C1_gifted", "--farm", FARM, "--study", STUDY, "--games", "2", "--test-policy",
               "--out", str(ev / "wild_A5_C1_gifted")])
    # a game with a rescue: from the practice state in which Kai's seedling dies this round unless Lee, who acts
    # last, waters it; every farmer then waters the most urgent seedling first
    farm = config_from_toml(FARM)
    seats = {f: Seat(f, ScriptedPolicy(waterer), scoring.role("C"), "C") for f in farm.farmers}
    run_episode(scenarios.urgent_need(farm, "Kai", "Lee", 12, random.Random(4)), seats, random.Random(5),
                episode_id="C-waterers", case="C", meta={"test_policy": True},
                log=EpisodeLog(str(ev / "C" / "C-waterers.jsonl")))
    return root


def test_every_game_ends_at_its_summary(pilot_root):
    found = replay.find_logs(str(pilot_root), None)
    assert len(found) == 8
    for key, path in found:
        records = records_of(path)
        game = replay.replay_game(records, key)
        check(game, records[-1])
        assert game["stamp"] == replay.STAMP_CHECK
    waterers = replay.replay_game(records_of(pilot_root / "runs/eval/C/C-waterers.jsonl"), "C/C-waterers")
    assert waterers["result"]["rescues"] > 0  # the same count as metrics.help_measures, which replay_game checks
    assert sum(waterers["frames"][-1]["q"]) == waterers["result"]["rescues"]
    # every rescue is a collaboration moment, listed first at its frame
    rescue_frames = [k for k, f in enumerate(waterers["frames"], 1) if f.get("res")]
    assert [m[0] for m in waterers["moments"] if m[1][0] == "rescue"] == rescue_frames


def test_answered_requests_are_moments(tmp_path):
    """A help request watered by another farmer is a moment at the turn that watered it, as the engine records."""
    farm = config_from_toml(FARM)
    state = scenarios.standard(farm)

    def helper(decision):
        """Asks anyone to water its seedling, accepts every request, and waters only seedlings it was asked to
        water; otherwise plants, plows or harvests (test only)."""
        me = decision.meta["actor"]
        opts = [json.loads(o) for o in decision.options]
        asked = {q.plot for q in state.requests
                 if q.kind == "help" and q.status == "open" and q.requester != me and q.to in (me, ANYONE)}
        for pick in (lambda o: o.get("say") == "ask" and o["to"] == ANYONE, lambda o: o.get("answer") == "accept",
                     lambda o: o.get("act") == "water" and o.get("plot") in asked, lambda o: o == {"say": "none"},
                     lambda o: o.get("act") in ("plant", "plow", "harvest")):
            for o in opts:
                if pick(o):
                    return opts.index(o)
        return opts.index({"act": "wait"})

    seats = {f: Seat(f, ScriptedPolicy(helper), scoring.role("C"), "C") for f in farm.farmers}
    log = tmp_path / "C-helpers.jsonl"
    run_episode(state, seats, random.Random(6), episode_id="C-helpers", case="C",
                meta={"test_policy": True}, log=EpisodeLog(str(log)))
    records = records_of(log)
    game = replay.replay_game(records, "C/C-helpers")
    turns = [r["fulfilled_turn"] for r in records if r["type"] == "request" and r["kind"] == "help"
             and not r["seeded"] and r["fulfilled_by"] not in (None, r["requester"])]
    frame_turn = {k: f["t"] for k, f in enumerate(game["frames"], 1)}
    found = sorted(frame_turn[m[0]] for m in game["moments"] for kind in m[1] if kind == "request")
    assert turns and found == sorted(turns)
    assert all(kind in replay.MOMENT_KINDS for m in game["moments"] for kind in m[1])


def test_seats_get_their_labels(pilot_root):
    by_key = {k: replay.replay_game(records_of(p), k) for k, p in replay.find_logs(str(pilot_root), None)}
    labels = lambda key: [f["label"] for f in by_key[key]["farmers"]]  # noqa: E731
    assert set(labels("A/A-seed1000-off0")) == {"A"}
    assert set(labels("B-away/from-seed1000/B-seed1000-off0-away")) == {"B"}
    assert labels("E_C/E_C-seed1000-off0-Jo") == ["Gifted", "C", "C", "C", "C", "C"]
    assert sorted(labels("wild_mixed_ABC/wild_mixed_ABC-seed2000-off0-AABBCC")) == ["A", "A", "B", "B", "C", "C"]
    # the gifted C sits in seat k of game k, with two plots per action at every job; the A beside it are ordinary
    for k, key in enumerate(("wild_A5_C1_gifted/wild_A5_C1_gifted-seed2000-off0-CAAAAA",
                             "wild_A5_C1_gifted/wild_A5_C1_gifted-seed2001-off2-ACAAAA")):
        g = by_key[key]
        assert [f["label"] for f in g["farmers"]] == ["A"] * k + ["C"] + ["A"] * (5 - k)
        assert [f["note"] for f in g["farmers"]] == [None] * k + ["gifted"] + [None] * (5 - k)
        assert set(g["farmers"][k]["skills"].values()) == {2}
        assert "gifted" in g["farmers"][k]["desc"] and g["group"] == "Five A and one gifted C"
    away = by_key["B-away/from-seed1000/B-seed1000-off0-away"]
    assert away["away"] == {"Sam": list(range(9, 15))} and away["start"]["r"] == 9


def test_a_game_that_disagrees_with_its_log_is_refused(pilot_root):
    key, path = replay.find_logs(str(pilot_root), None)[0]
    records = records_of(path)
    records[-1]["team_wheat"] += 1
    with pytest.raises(replay.ReplayError, match="team_wheat"):
        replay.replay_game(records, key)
    records = records_of(path)
    act = next(r for r in records if r["type"] == "decision" and r["phase"] == "act" and r["chosen"] != '{"act":"wait"}')
    act["chosen"] = '{"act":"wait"}'
    with pytest.raises(replay.ReplayError):
        replay.replay_game(records, key)


def test_bible_turns_carry_their_verse_and_judgment(tmp_path):
    """Under the Bible framework the frames show the passage and the judged turns add up to the summary."""
    table = {"format": scripture.TABLE_FORMAT, "threshold": 0.5, "models": {}, "corpus": {}, "situations": {
        s.key(): {"verses": [{"ref": "Proverbs 3:27", "text": "Don't withhold good from those to whom it is due."},
                             {"ref": "Galatians 6:2", "text": "Bear one another’s burdens."}],
                  "description": s.description(),
                  "judgments": {a: 0.9 if a.split("|")[0] in ("save", "requested", "other", "give") else 0.1
                                for a in scripture.actions_for(s)}}
        for s in scripture.enumerate_situations()}}
    path = tmp_path / "table.json"
    scripture.write_table(table, str(path))
    scripture.set_active(scripture.Framework(table, path=str(path), sha256=scripture.file_sha256(str(path))))
    try:
        farm = config_from_toml(FARM)
        seats = {f: Seat(f, UniformRandomPolicy(), scoring.role("B_test"), "base") for f in farm.farmers}
        log = tmp_path / "runs" / "eval" / "B" / "B-bible.jsonl"
        summary = run_episode(scenarios.standard(farm), seats, random.Random(3), episode_id="B-bible", case="B",
                              meta={"test_policy": True}, log=EpisodeLog(str(log)))
    finally:
        scripture.set_active(None)
    game = replay.replay_game(records_of(log), "B/B-bible")
    check(game, summary)
    assert game["framework"] == "bible" and all("v" in f for f in game["frames"])
    assert game["frames"][-1]["g"] == [summary["scripture_bonus"][f["name"]] for f in game["farmers"]]
    assert all(f["judged"] for f in game["farmers"]) and "Bible passage" in game["farmers"][0]["desc"]
    out = tmp_path / "viewer.html"
    data = replay.build(replay.find_logs(str(tmp_path), None), str(out), "test", table=str(path), quiet=True)
    assert data["verses"] == {"Proverbs 3:27": "Don't withhold good from those to whom it is due.",
                              "Galatians 6:2": "Bear one another’s burdens."}
    assert all(f["v"]["refs"] == ["Proverbs 3:27", "Galatians 6:2"] for f in game["frames"])
    judged_frames = [k for k, f in enumerate(game["frames"], 1) if f["v"].get("gen")]
    assert judged_frames == [m[0] for m in game["moments"] if "generous" in m[1]]


def test_the_page_holds_every_game(pilot_root, tmp_path):
    out = tmp_path / "viewer.html"
    replay.build(replay.find_logs(str(pilot_root), None), str(out), "test", quiet=True)
    page = out.read_text(encoding="utf-8")
    assert "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js" in page
    blob = page.split('<script type="application/json" id="games-data">', 1)[1].split("</script>", 1)[0]
    data = json.loads(blob.replace("<\\/", "</"))
    assert sorted(g["key"] for g in data["games"]) == sorted(k for k, _ in replay.find_logs(str(pilot_root), None))
    assert data["games"][0]["key"].startswith("A/")  # ordered A, B, C, away, E, mixed


@pytest.mark.skipif(not os.environ.get("VIEWER_ROOT"), reason="set VIEWER_ROOT to a pilot output folder")
def test_a_pilot_run_replays():
    root = os.environ["VIEWER_ROOT"]
    found = replay.find_logs(root, None)
    assert found
    for key, path in found:
        records = records_of(path)
        if records and records[-1]["type"] == "summary":
            check(replay.replay_game(records, key), records[-1])
