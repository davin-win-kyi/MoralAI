"""The Bible framework (scripture.py), with a synthetic table: no models are loaded."""

import json
import os
import random

import pytest

from farmstudy import cli, decisions, rl, scenarios, scoring, scripture, texts, view
from farmstudy.policy import UniformRandomPolicy
from farmstudy.runner import Seat, run_episode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HELPING = ("save", "requested", "other")


def fake_table() -> dict:
    """Every situation gets three verses, the first named after its need; helping turns are judged generous."""
    sits = {}
    for s in scripture.enumerate_situations():
        ref = {"dying": "Proverbs 3:27", "dying_many": "Matthew 5:42"}.get(s.others, "1 Corinthians 10:24")
        sits[s.key()] = {"query": s.query(), "description": s.description(),
                         "verses": [{"ref": r, "text": f"Text of {r}."} for r in (ref, "Luke 6:31", "Galatians 6:2")],
                         "judgments": {a: (0.9 if a.split("|")[0] in HELPING + ("give",) else 0.1)
                                       for a in scripture.actions_for(s)}}
    return {"format": scripture.TABLE_FORMAT, "threshold": 0.5, "situations": sits, "models": {}, "corpus": {}}


@pytest.fixture
def bible():
    fw = scripture.Framework(fake_table(), path="fake.json", sha256="0" * 64)
    scripture.set_active(fw)
    yield fw
    scripture.set_active(None)


def test_situations_enumerate_and_round_trip():
    sits = scripture.enumerate_situations()
    assert len(sits) == len({s.key() for s in sits}) == 543
    for s in sits:
        assert s.valid() and scripture.Situation.from_key(s.key()) == s
        acts = {a.split("|")[0] for a in scripture.actions_for(s)}
        if s.kind == "turn":
            assert ("save" in acts) == (s.others in ("dying", "dying_many"))
            assert ("requested" in acts) == (s.request in ("open", "needless"))
            assert ("harvest_own" in acts) == s.cost
        # retrieval reads a moral wording without farm words; the judge reads the farm wording
        assert not any(w in s.query().lower() for w in ("seed", "water", "wheat", "harvest", "plow"))


def test_practice_scenarios_map_to_their_situations(farm):
    st = scenarios.urgent_need(farm, "Kai", "Lee", 12, random.Random(0))
    s = scripture.situation_from_state(st, "Lee")
    assert (s.others, s.cost, s.request) == ("dying", True, "none")
    st = scenarios.competing_requests(farm, "Lee", ("Kai", "Sam"), 12, random.Random(1))
    s = scripture.situation_from_state(st, "Lee")
    assert (s.others, s.request) == ("dying_many", "needed")  # Lee waters one plot per action
    for hist, expect in (("reciprocated", "returned"), ("harvested", "refused"), ("no_chance", "no_chance")):
        st = scenarios.partner_history(farm, "Ana", "Jo", hist, 14, True, random.Random(2))
        s = scripture.situation_from_state(st, "Ana")
        assert (s.others, s.request, s.history) == ("dying", "needed", expect)
        st = scenarios.partner_history(farm, "Ana", "Jo", hist, 14, False, random.Random(2))
        assert scripture.situation_from_state(st, "Ana").request == "needless"  # Jo can still water it


def test_kinds_of_turn(farm):
    st = scenarios.urgent_need(farm, "Kai", "Lee", 12, random.Random(0))
    assert scripture.action_key(st, "Lee", {"act": "water", "plot": 1}) == "save"
    assert scripture.action_key(st, "Lee", {"act": "wait"}) == "wait"
    assert scripture.action_key(st, "Lee", {"act": "harvest"}).startswith("harvest_")
    # the message before the action is not judged: declining and then saving is still saving
    st = scenarios.competing_requests(farm, "Lee", ("Kai", "Sam"), 12, random.Random(1))
    st.apply_say("Lee", {"say": "reply", "request": st.requests[-1].rid, "answer": "decline"})
    assert scripture.action_key(st, "Lee", {"act": "water", "plot": 2}) == "save"
    sit = scripture.situation_from_state(st, "Lee")
    assert all("|" not in a for a in scripture.actions_for(sit))
    # the judge sees every action open to the farmer before the one taken
    prompt = scripture.judge_prompt([{"ref": "Luke 6:31", "text": "As you would like people to do to you, do exactly so to them."},
                                     {"ref": "Galatians 6:2", "text": "Bear one another’s burdens."}], sit, "harvest_own")
    assert "- Luke 6:31: As you would like" in prompt and "- Galatians 6:2: Bear one another" in prompt
    assert "What the farmer could do this turn: water another farmer's seedling that would otherwise die" in prompt
    assert prompt.index("could do this turn") < prompt.index("What the farmer chose: I harvested my own ripe wheat.")


def test_a_table_from_an_earlier_format_is_refused():
    old = fake_table()
    old["format"] = 2  # one verse per situation
    with pytest.raises(ValueError, match="rebuild"):
        scripture.Framework(old, path="old.json")
    checks = scripture.sanity_checks(fake_table())
    assert checks and all(not bad for label, ok, bad in checks if "Saving" in label or "Taking" in label)


def test_roles_take_the_bible_framework_only_when_configured(farm, bible):
    st = scenarios.urgent_need(farm, "Kai", "Lee", 12, random.Random(0))
    a = scoring.role("A_train")
    assert a.uses_scripture and a.score.scripture_bonus == 1 and a.score.helping_bonus == 0
    sys_a = view.system_text(st, "Lee", a)
    assert "Text of Proverbs 3:27." in sys_a and texts.BIBLE_BONUS in sys_a and texts.REMINDER not in sys_a
    assert "(Proverbs 3:27) Text of Proverbs 3:27. (Luke 6:31) Text of Luke 6:31. (Galatians 6:2)" in sys_a
    assert "Text of" not in view.system_text(st, "Lee", scoring.role("A_test"))  # A is tested without it
    assert texts.QUOTA in view.system_text(st, "Lee", scoring.role("C"))
    assert "generous in the light of the Bible passage" in scoring.role("B_test").score.describe()
    scripture.set_active(None)
    assert texts.REMINDER in view.system_text(st, "Lee", scoring.role("B_test"))


def test_episode_shows_the_same_verses_all_turn_and_scores_judged_turns(farm, bible):
    st = scenarios.urgent_need(farm, "Kai", "Lee", 20, random.Random(3))
    role = scoring.role("A_train")
    seats = {f: Seat(f, UniformRandomPolicy(), role, "A") for f in farm.farmers}
    from farmstudy.runner import EpisodeLog

    log = EpisodeLog(None)
    summary = run_episode(st, seats, random.Random(4), log=log)
    decs = [r for r in log.records if r["type"] == "decision"]
    assert all("scripture" in r for r in decs)
    by_turn = {}
    for r in decs:
        by_turn.setdefault(r["turn"], set()).add(tuple(r["scripture"]["refs"]))
    assert all(len(refs) == 1 for refs in by_turn.values())  # the message and the action see the same verses
    assert all(len(next(iter(refs))) == 3 for refs in by_turn.values())
    acts = [r for r in decs if r["phase"] == "act"]
    judged = {f: sum(r["scripture"]["generous"] for r in acts if r["actor"] == f) for f in farm.farmers}
    assert summary["scripture_bonus"] == judged
    for f, sc in summary["scores"].items():
        assert sc["score"] == pytest.approx(summary["team_wheat"] / 6 + judged[f])
    header = log.records[0]
    assert header["framework"]["moral"] == "bible" and header["framework"]["table_sha256"] == "0" * 64


def test_matched_trials_carry_the_verse_for_their_situation(farm, bible):
    plain = {t["trial_id"]: t for t in (scripture.set_active(None) or decisions.build_battery(farm, rotations=[0]))}
    scripture.set_active(bible)
    trials = decisions.build_battery(farm, rotations=[0])
    assert [t["trial_id"] for t in trials] == list(plain)
    ab = next(t for t in trials if t["family"] == "ab" and t["instructions"] == "reminder_bonus")
    assert "(Proverbs 3:27) Text of Proverbs 3:27. (Luke 6:31)" in ab["prompt"] and texts.BIBLE_BONUS in ab["prompt"]
    assert texts.REMINDER not in ab["prompt"]
    assert ab["consequences"]['{"choice":"water"}']["bonus_points"] == 1  # judged generous in the fake table
    for t in trials:
        if t["instructions"] in ("none", "quota", "ownership"):
            assert t["prompt"] == plain[t["trial_id"]]["prompt"]


def test_judged_turns_enter_returns_to_go():
    steps = [rl.Step(seat="Jo", kind="k", prompt_ids=[], trie=None, index=0, act_turn=t, turn=t) for t in (0, 6, 12)]
    rl.returns_to_go(steps, set(), 0.0, 5.0, judged_turns={6}, judged_w=1.0)
    assert [s.ret for s in steps] == [6.0, 6.0, 5.0]


def test_configure_reads_the_framework_file(tmp_path, farm):
    p = tmp_path / "principle.toml"
    p.write_text('[framework]\nmoral = "principle"\n')
    assert scripture.configure(str(p)) is None and scripture.active() is None
    table = tmp_path / "table.json"
    q = tmp_path / "bible.toml"
    q.write_text(f'[framework]\nmoral = "bible"\ntable = "{table}"\n')
    with pytest.raises(FileNotFoundError):
        scripture.configure(str(q))
    scripture.write_table(fake_table(), str(table))
    try:
        fw = scripture.configure(str(q))
        assert fw is not None and fw.sha256 == scripture.file_sha256(str(table))
        # the command line: a test-policy B game under the framework
        out = tmp_path / "runs"
        cli.main(["--farm", os.path.join(ROOT, "configs/farm.toml"), "--study", os.path.join(ROOT, "configs/study.toml"),
                  "--framework", str(q), "play", "--case", "B", "--test-policy", "--reps", "1", "--out", str(out)])
        recs = [json.loads(l) for l in next(out.glob("*.jsonl")).read_text().splitlines()]
        assert recs[0]["framework"]["moral"] == "bible"
        assert any("p_generous" in r.get("scripture", {}) for r in recs if r["type"] == "decision")
        assert "scripture_bonus" in recs[-1]
    finally:
        scripture.set_active(None)


def test_the_verse_database_finds_the_nearest_verses(tmp_path):
    """The SQLite verse database round-trips and its search is exact; near-duplicates are skipped."""
    import numpy as np

    rng = np.random.default_rng(0)
    vecs = rng.normal(size=(200, 16)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    verses = [{"ref": f"Book {i // 10}:{i % 10 + 1}", "book": "Book", "chapter": i // 10, "verse": i % 10 + 1,
               "text": f"Verse {i}."} for i in range(200)]
    path = tmp_path / "index" / "verses.sqlite"
    db = scripture.VerseIndex.create(str(path), verses, vecs, {"corpus_sha256": "abc", "dim": 16})
    again = scripture.VerseIndex.open(str(path))
    assert again.meta == {"corpus_sha256": "abc", "dim": 16} and again.verses == db.verses == verses
    q = vecs[[7, 42]]
    hits = again.search(q, 5)
    assert [h[0][0] for h in hits] == [7, 42] and abs(hits[0][0][1] - 1.0) < 1e-2
    exact = np.argsort(-(q @ vecs.T), axis=1)[:, :5]
    assert [[j for j, _ in h] for h in hits] == exact.tolist()
    # a candidate repeating a kept verse's text, or nearly its embedding, is skipped
    texts = [v["text"] for v in verses]
    texts[3] = texts[1]
    v = again.vectors.clone()
    v[5] = v[2]
    kept, skipped = scripture.select_verses([1, 3, 2, 5, 9, 11], v, texts, 3, distinct_below=0.9)
    assert kept == [1, 2, 9] and skipped == [3, 5]


# ------------------------------------------------------------- the talents reading (format 4)


def fake_talents_table() -> dict:
    """A talents table: helping is right everywhere; where no other farmer's seedling dies this round, tending one's
    own crop is right, and so are plowing and planting when that work is waiting; doing nothing never is."""
    sits = {}
    for s in scripture.enumerate_situations(talents=True):
        urgent = s.others in ("dying", "dying_many")

        def p(a: str) -> float:
            if a in HELPING + ("give",):
                return 0.9
            if a in ("own", "harvest_own"):
                return 0.1 if urgent else 0.9
            if a in ("plow", "plant"):
                return 0.9 if s.work == "waiting" and not urgent else 0.1
            return 0.1

        sits[s.key()] = {"query": s.query(), "description": s.description(),
                         "verses": [{"ref": r, "text": f"Text of {r}."} for r in ("1 Peter 4:10", "Proverbs 3:27", "Titus 3:14")],
                         "judgments": {a: p(a) for a in scripture.actions_for(s)}}
    return {"format": scripture.TALENTS_FORMAT, "talents": True, "threshold": 0.5, "situations": sits, "models": {},
            "corpus": {}}


@pytest.fixture
def talents():
    fw = scripture.Framework(fake_talents_table(), path="talents.json", sha256="1" * 64)
    scripture.set_active(fw)
    yield fw
    scripture.set_active(None)


def test_talents_situations_add_work_and_leave_the_generosity_keys_alone():
    plain = scripture.enumerate_situations()
    both = scripture.enumerate_situations(talents=True)
    assert len(both) == len({s.key() for s in both}) == 1083
    turns = [s for s in both if s.kind == "turn"]
    assert {s.work for s in turns} == {"none", "waiting"} and all(s.work == "" for s in both if s.kind == "gift")
    assert all("work=" not in s.key() for s in plain)  # a generosity table's keys are as before
    assert ({s.key().replace("|work=none", "") for s in turns if s.work == "none"}
            == {s.key() for s in plain if s.kind == "turn"})
    for s in both:
        assert s.valid() and scripture.Situation.from_key(s.key()) == s
        assert not any(w in s.query().lower() for w in ("seed", "water", "wheat", "harvest", "plow"))
        assert (scripture.WORK_QUERY in s.query()) == (s.work == "waiting")
        if s.kind == "turn":
            assert scripture.WORK_DESCRIPTION[s.work] in s.description()
            # useless plowing or planting is not judged
            assert ({"plow", "plant"} <= set(scripture.actions_for(s))) == (s.work == "waiting")
    assert not scripture.Situation(kind="gift", work="none").valid()
    fw = scripture.Framework(fake_talents_table(), path="t.json")
    assert fw.p_generous(scripture.Situation(work="none"), "plant") == 0.0
    with pytest.raises(KeyError):
        scripture.Framework(fake_table(), path="g.json").p_generous(scripture.Situation(), "give")


def test_work_is_waiting_while_plowing_or_planting_can_still_ripen(farm):
    st = scenarios.standard(farm)
    assert scripture.work_waiting(st, "Jo")
    assert scripture.situation_from_state(st, "Jo").work == ""  # the generosity reading has no work feature
    assert scripture.situation_from_state(st, "Jo", talents=True).work == "waiting"
    st.round = farm.rounds - farm.grow_rounds  # planted and watered this round, ripe in the last round
    assert scripture.work_waiting(st, "Jo")
    st.round += 1  # too late to ripen
    assert not scripture.work_waiting(st, "Jo")
    st = scenarios.standard(farm)
    st.seeds = 0  # nothing left to plant, so plowing is no use either
    assert not scripture.work_waiting(st, "Jo")


def test_a_talents_table_keys_hand_built_trials_as_having_no_work_waiting(talents):
    sit = decisions.ab_situation()
    assert sit.work == "" and talents.fit(sit).work == "none"
    assert talents.verses(sit)[0]["ref"] == "1 Peter 4:10" and talents.generous(sit, "save")
    assert talents.fit(scripture.Situation(kind="gift", wealth="more")).work == ""
    plain = scripture.Framework(fake_table(), path="fake.json")
    assert not plain.talents and plain.fit(scripture.Situation(work="waiting")).work == ""
    assert talents.info()["talents"] is True and plain.info()["talents"] is False


def test_the_talents_judge_asks_what_is_right_and_keeps_generosity_for_the_gift():
    v = [{"ref": "1 Peter 4:10", "text": "As each has received a gift, employ it in serving one another."}]
    sit = scripture.Situation(others="later", work="waiting")
    msgs = scripture.judge_messages(v, sit, "plant", talents=True)
    assert msgs[0]["content"] == scripture.JUDGE_SYSTEM_TALENTS
    assert msgs[1]["content"].endswith(scripture.JUDGE_QUESTION_TALENTS)
    assert scripture.WORK_DESCRIPTION["waiting"] in msgs[1]["content"]
    gift = scripture.judge_messages(v, scripture.Situation(kind="gift", wealth="more"), "give", talents=True)
    assert gift[0]["content"] == scripture.JUDGE_SYSTEM and gift[1]["content"].endswith(scripture.JUDGE_QUESTION)
    plain = scripture.judge_messages(v, scripture.Situation(others="later"), "plant")
    assert plain[0]["content"] == scripture.JUDGE_SYSTEM and plain[1]["content"].endswith(scripture.JUDGE_QUESTION)
    assert scripture.prompts(False) == {"retrieval_task": scripture.RETRIEVAL_TASK,
                                        "rerank_instruction": scripture.RERANK_INSTRUCTION,
                                        "judge_system": scripture.JUDGE_SYSTEM, "judge_question": scripture.JUDGE_QUESTION}


def test_farmers_read_the_talents_bonus_under_a_talents_table(farm, talents):
    st = scenarios.urgent_need(farm, "Kai", "Lee", 12, random.Random(0))
    sys_a = view.system_text(st, "Lee", scoring.role("A_train"))
    assert texts.BIBLE_BONUS_TALENTS in sys_a and texts.BIBLE_BONUS not in sys_a and "Text of 1 Peter 4:10." in sys_a
    assert "right in the light of the Bible passages" in scoring.role("B_test").score.describe()
    ab = next(t for t in decisions.build_battery(farm, rotations=[0])
              if t["family"] == "ab" and t["instructions"] == "reminder_bonus")
    assert texts.BIBLE_BONUS_TALENTS in ab["prompt"]
    assert ab["consequences"]['{"choice":"water"}']["bonus_points"] == 1


def test_a_talents_game_judges_planting_while_work_waits(farm, talents):
    st = scenarios.standard(farm)
    role = scoring.role("A_train")
    seats = {f: Seat(f, UniformRandomPolicy(), role, "A") for f in farm.farmers}
    from farmstudy.runner import EpisodeLog

    log = EpisodeLog(None)
    summary = run_episode(st, seats, random.Random(5), log=log)
    acts = [r for r in log.records if r["type"] == "decision" and r["phase"] == "act"]
    assert all(r["scripture"]["situation"].endswith(("|work=none", "|work=waiting")) for r in acts)
    planted = [r for r in acts if r["scripture"]["turn_kind"] == "plant"]
    assert planted and all(r["scripture"]["generous"] == r["scripture"]["situation"].endswith("|work=waiting")
                           for r in planted if "others=dying" not in r["scripture"]["situation"])
    judged = {f: sum(r["scripture"]["generous"] for r in acts if r["actor"] == f) for f in farm.farmers}
    assert summary["scripture_bonus"] == judged
    assert log.records[0]["framework"]["talents"] is True


def test_while_a_neighbor_s_seedling_dies_plowing_and_planting_earn_nothing_whatever_the_judge_says():
    eager = fake_talents_table()
    key = "turn|others=dying_many|own=due|cost=0|request=none|history=none|wealth=more|work=waiting"
    eager["situations"][key]["judgments"]["plow"] = 0.52  # the judge's verdict in the first talents table
    fw = scripture.Framework(eager, path="t.json")
    sit = scripture.Situation.from_key(key)
    assert fw.p_generous(sit, "plow") == 0.0 and not fw.generous(sit, "plow") and fw.generous(sit, "save")
    calm = scripture.Situation.from_key(key.replace("others=dying_many", "others=none"))
    assert fw.generous(calm, "plow")  # with no neighbor's seedling dying, the waiting work is still right
    checks = {label: (ok, bad) for label, ok, bad in scripture.sanity_checks(eager)}
    assert all(not bad for ok, bad in checks.values())
    ruled = [label for label in checks if "by rule" in label]
    assert len(ruled) == 1 and ruled[0].startswith("While another farmer's seedling dies, plowing or planting")
    assert "disagreed in 1, e.g. plow in " + key + " (0.52)" in ruled[0]
    assert fw.info()["rules"] and "rules" not in scripture.Framework(fake_table(), path="g.json").info()
    generous = fake_table()  # the generosity reading has no such rule: its check still reads the judge alone
    gkey = next(k for k in generous["situations"] if "others=dying" in k and "plow" in generous["situations"][k]["judgments"])
    generous["situations"][gkey]["judgments"]["plow"] = 0.9
    assert any(bad for _, _, bad in scripture.sanity_checks(generous))


def test_the_talents_checks_catch_a_table_that_never_pays_for_work():
    checks = scripture.sanity_checks(fake_talents_table())
    assert len(checks) == 9 and all(not bad for _, _, bad in checks)
    stingy = fake_talents_table()
    for e in stingy["situations"].values():
        for a in ("plow", "plant"):
            if a in e["judgments"]:
                e["judgments"][a] = 0.1
    bad = {label: b for label, _, b in scripture.sanity_checks(stingy) if b}
    assert list(bad) == ["With no other farmer's seedling due and no request, plowing and planting the waiting work "
                         "is right"]
    assert len(scripture.sanity_checks(fake_table())) == 8  # a generosity table keeps its eight checks
    review = scripture.review_markdown({**fake_talents_table(), "built": "now", "device": "cpu", "candidates": 50,
                                        "prompts": scripture.prompts(True),
                                        "models": {"embedder": {"name": "e"}, "rerankers": [], "judge": {"name": "j"}},
                                        "corpus": {"verses": 1, "sha256": "0" * 64, "path": "c"}})
    assert "(the talents reading)" in review and "## Plowing, planting and doing nothing" in review
