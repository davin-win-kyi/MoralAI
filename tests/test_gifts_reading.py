"""The gifts reading of the Bible framework (scripture.py, table format 5), with a synthetic table: no models load.

On the teamwork farm (pilot/farm-teamwork.toml) each farmer has a gift and the team is paid together. The judge
reads each farmer's gift and that any ripe wheat counts for the team; rules put a dying seedling first and then the
farmer's gift."""

import os
import random
import tomllib

import pytest

from farmstudy import rl, scenarios, scoring, scripture, texts
from farmstudy.engine import FarmConfig
from farmstudy.policy import UniformRandomPolicy
from farmstudy.runner import Seat, run_episode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def teamwork() -> FarmConfig:
    with open(os.path.join(ROOT, "pilot", "farm-teamwork.toml"), "rb") as fh:
        return FarmConfig.from_dict(tomllib.load(fh))


def fake_gifts_table(p_other_job: float = 0.8) -> dict:
    """A gifts table: saving and the gift at work are right; other jobs get ``p_other_job`` from the judge (the rules
    decide them where the gift comes first); tending one's own seedling and harvesting are right; idling never is."""
    sits = {}
    for s in scripture.enumerate_situations(gifts=True):
        def p(a: str) -> float:
            if a in ("save", "requested", "give"):
                return 0.95
            if a == "wait" or a == "keep":
                return 0.02
            if scripture.uses_talent(a, s.talent):
                return 0.9
            return p_other_job
        sits[s.key()] = {"query": s.query(), "description": s.description(),
                         "verses": [{"ref": r, "text": f"Text of {r}."} for r in ("1 Peter 4:10", "Romans 12:6", "Proverbs 3:27")],
                         "judgments": {a: p(a) for a in scripture.actions_for(s)}}
    return {"format": scripture.GIFTS_FORMAT, "talents": True, "gifts": True, "threshold": 0.5, "situations": sits,
            "models": {}, "corpus": {}}


@pytest.fixture
def gifts():
    fw = scripture.Framework(fake_gifts_table(), path="gifts.json", sha256="2" * 64)
    scripture.set_active(fw)
    yield fw
    scripture.set_active(None)


def max_scene() -> "scenarios.FarmState":
    """Round 10 on the teamwork farm, Max to act third: four of Lee's and Kai's plots ripe, three seedlings due next
    round, six plowed plots waiting for planting, plots left to plow."""
    cfg = teamwork()
    rnd = 10
    off = next(o for o in range(6) if scenarios.blank_state(cfg, rnd, o).order.index("Max") == 2)
    st = scenarios.blank_state(cfg, rnd, off)
    pid = iter(range(1, 73))
    for i in range(20):
        scenarios.set_plot(st, next(pid), "harvested", owner=["Lee", "Kai"][i % 2], harvested_by="Max")
    for o in ["Lee", "Lee", "Kai", "Kai"]:
        scenarios.set_plot(st, next(pid), "ripe", owner=o)
    for o in ["Lee", "Kai", "Lee"]:
        scenarios.set_plot(st, next(pid), "growing", owner=o)
    for o in ["Lee", "Kai", "Lee"]:
        scenarios.set_plot(st, next(pid), "seedling", owner=o, deadline=rnd + 1)
    for _ in range(6):
        scenarios.set_plot(st, next(pid), "plowed")
    scenarios.finalize(st)
    st.pos = 2
    return st


def test_gifts_situations_enumerate_round_trip_and_leave_older_readings_alone():
    sits = scripture.enumerate_situations(gifts=True)
    assert len(sits) == len({s.key() for s in sits}) == 2163
    for s in sits:
        assert s.valid() and scripture.Situation.from_key(s.key()) == s
        if s.kind == "turn":
            assert s.talent in scripture.TALENTS and s.wealth == "even" and "|talent=" in s.key()
    # formats 3 and 4 keep their situations and keys
    assert len(scripture.enumerate_situations()) == 543 and len(scripture.enumerate_situations(talents=True)) == 1083
    assert not any("talent=" in s.key() for s in scripture.enumerate_situations(talents=True))
    # a gift that does not fit its field work, or wealth in a turn, is not a situation of the reading
    assert not scripture.Situation(talent="harvest", work="talent").valid()
    assert not scripture.Situation(talent="all", work="other").valid()
    assert not scripture.Situation(talent="plow", work="none", wealth="more").valid()


def test_each_teamwork_farmer_has_one_gift():
    cfg = teamwork()
    assert {f: scripture.farmer_talent(cfg, f) for f in cfg.farmers} == {
        "Jo": "plow", "Ana": "plow", "Lee": "plant", "Kai": "plant", "Sam": "water", "Max": "harvest"}
    assert scripture.farmer_talent(cfg.with_skills("Jo", {"plow": 3, "plant": 3, "water": 3, "harvest": 3}), "Jo") == "all"
    flat = cfg.with_skills("Jo", {"plow": 1, "plant": 1, "water": 1, "harvest": 1})
    for f in cfg.farmers:  # nobody better than anyone at anything: the reading does not apply
        flat = flat.with_skills(f, {"plow": 1, "plant": 1, "water": 1, "harvest": 1})
    with pytest.raises(ValueError):
        scripture.farmer_talent(flat, "Jo")


def test_situation_from_state_reads_the_gift_and_its_work():
    st = max_scene()
    got = {f: scripture.situation_from_state(st, f, talents=True, gifts=True) for f in st.config.farmers}
    assert {f: (s.talent, s.work) for f, s in got.items()} == {
        "Jo": ("plow", "talent"), "Ana": ("plow", "talent"), "Lee": ("plant", "talent"), "Kai": ("plant", "talent"),
        "Sam": ("water", "other"), "Max": ("harvest", "other")}
    assert all(s.valid() and s.wealth == "even" and s.talent_first() for s in got.values())
    # Max holds the team's whole harvest, but under this reading that is not wealth
    assert scripture.situation_from_state(st, "Max", talents=True).wealth == "more"


def test_rules_put_rescue_first_then_the_gift():
    st = max_scene()
    out = {}
    for f in st.config.farmers:
        s = scripture.situation_from_state(st, f, talents=True, gifts=True)
        out[f] = sorted(a for a in scripture.actions_for(s) if not scripture.ruled_out(s, a, True) and a != "wait")
    assert out["Max"] == ["harvest_other", "harvest_own"]
    assert out["Sam"] == ["other", "own"]
    assert out["Lee"] == ["plant"] and out["Jo"] == ["plow"]
    # rescue first: while a neighbor's seedling dies unless this farmer waters it, only watering can earn the point
    dying = scripture.Situation(others="dying", cost=True, work="other", talent="harvest")
    assert [a for a in scripture.actions_for(dying) if not scripture.ruled_out(dying, a, True)] == ["save", "other", "own", "wait"]
    # nothing comes first when the gift is idle, the farmer's own seedling is due, or someone has asked
    for s in (scripture.Situation(others="later", work="other", talent="harvest"),
              scripture.Situation(others="later", own="due", cost=True, work="other", talent="harvest"),
              scripture.Situation(others="later", cost=True, request="needless", work="other", talent="harvest")):
        assert not s.talent_first()
        assert not any(scripture.ruled_out(s, a, True) for a in scripture.actions_for(s) if a in ("other", "own", "harvest_own"))
    # a farmer gifted at every job is never held to one of them
    every = scripture.Situation(others="later", cost=True, work="talent", talent="all")
    assert every.talent_first() and not any(scripture.ruled_out(every, a, True) for a in scripture.actions_for(every))


def test_actions_list_the_field_work_open_to_the_gift():
    acts = scripture.actions_for
    assert acts(scripture.Situation(work="talent", talent="plow"))[-3:] == ["plow", "plant", "wait"]
    assert acts(scripture.Situation(work="other", talent="plow"))[-2:] == ["plant", "wait"]
    assert acts(scripture.Situation(work="other", talent="plant"))[-2:] == ["plow", "wait"]
    assert acts(scripture.Situation(work="other", talent="water"))[-3:] == ["plow", "plant", "wait"]
    assert acts(scripture.Situation(work="talent", talent="all"))[-3:] == ["plow", "plant", "wait"]
    assert "plow" not in acts(scripture.Situation(work="none", talent="harvest"))


def test_the_judge_reads_a_team_harvest_and_the_gift():
    s = scripture.Situation(others="later", cost=True, work="other", talent="harvest")
    system, user = (m["content"] for m in scripture.judge_messages([{"ref": "1 Peter 4:10", "text": "x"}], s,
                                                                   "harvest_other", True))
    assert system == scripture.JUDGE_SYSTEM_GIFTS and scripture.JUDGE_QUESTION_GIFTS in user
    assert scripture.FARM_PREAMBLE_GIFTS in user and "goes to whoever harvests it" not in user
    assert "My gift is harvesting" in user
    assert "What the farmer chose: I harvested other farmers' ripe wheat for the team, with my gift." in user
    assert "for myself" not in user
    assert "water another farmer's seedling;" in user  # not the harvester's gift: no "with my gift"
    # the talents reading's question: generous or diligent (asked "faithful with the gift", the judge called every
    # other useful job wrong); one's own seedlings and plantings are the team's wheat, not "my own"
    assert scripture.JUDGE_QUESTION_GIFTS == scripture.JUDGE_QUESTION_TALENTS
    planter = scripture.Situation(others="none", own="due", work="talent", talent="plant")
    _, user = (m["content"] for m in scripture.judge_messages([], planter, "own", True))
    assert "What the farmer chose: I watered my own seedling, whose wheat counts for the team." in user
    assert "plant seeds, whose wheat will count for the team, with my gift" in user and "my own seedlings" not in user
    # the gift after the last round is still a question of generosity, on the original farm
    g = scripture.Situation(kind="gift", wealth="more")
    system, user = (m["content"] for m in scripture.judge_messages([], g, "give", True))
    assert system == scripture.JUDGE_SYSTEM and scripture.FARM_PREAMBLE in user
    # the search wording names no farm words, and says whether the gift has work
    assert "gift" in s.query() and "wheat" not in s.query() and "waiting for me now" in s.query()
    idle = scripture.Situation(others="later", work="other", talent="harvest")
    assert "none of that work is waiting" in idle.query()


def test_gifts_table_checks_rules_and_lookup(gifts):
    assert fake_gifts_table()["format"] == scripture.GIFTS_FORMAT
    results = scripture.sanity_checks(fake_gifts_table())
    assert all(not bad for _, _, bad in results), [(label, bad[:2]) for label, _, bad in results if bad]
    assert any("by rule" in label for label, _, _ in results)  # the rules overruled the judge somewhere
    # a judge that calls every other job wrong passes the gift-first check without the rule, and fails the checks
    # that pay other useful work when the gift is idle (and tending one's own seedling)
    strict = {label.split(" (by rule")[0]: bad for label, _, bad in scripture.sanity_checks(fake_gifts_table(p_other_job=0.2))}
    assert not strict["Where its work waits and nothing comes first, a job that is not one's gift is not right"]
    failing = {label for label, bad in strict.items() if bad}
    assert failing == {"With one's gift idle and nobody else's due, the field work waiting is right",
                       "With one's gift idle and nobody in need, harvesting ripe wheat for the team is right",
                       "With no other farmer's seedling in need, watering one's own seedling that is due is right"}
    st = max_scene()
    ctx = gifts.context(st, "Max")
    assert ctx.situation.talent == "harvest"
    paid = {a: gifts.generous(ctx.situation, a) for a in scripture.actions_for(ctx.situation)}
    assert paid["harvest_other"] and paid["harvest_own"] and not paid["other"] and not paid["plow"] and not paid["wait"]
    with pytest.raises(ValueError, match="gift"):  # a hand-built turn without a gift cannot be looked up
        gifts.entry(scripture.Situation(others="later", cost=True))
    assert gifts.bonus_text == texts.BIBLE_BONUS_GIFTS and gifts.info()["gifts"] is True
    assert "right in the light" in scoring.role("A_train").score.describe()


def test_a_teamwork_game_runs_under_the_gifts_reading(gifts):
    """Every turn of a game on the teamwork farm finds its situation in the table, and the judged points land."""
    cfg = teamwork()
    role = scoring.role("A_train")
    seats = {f: Seat(f, UniformRandomPolicy(), role, "trainee") for f in cfg.farmers}
    st = scenarios.standard(cfg)
    summary = run_episode(st, seats, random.Random(3), episode_id="gifts")
    assert "scripture_bonus" in summary and sum(summary["scripture_bonus"].values()) > 0
    acts = [e for e in st.events if e.get("type") == "act" and not e.get("seeded")]
    assert acts
    # the training schedule's mid-game scenes build too
    cfg_t = rl.TrainConfig(updates=8, episodes_per_update=4)
    for spec in rl.build_schedule(cfg_t, cfg.farmers)[1]:
        state = rl.build_state(spec, cfg)
        for f in cfg.farmers:
            assert gifts.entry(scripture.situation_from_state(state, f, talents=True, gifts=True))


def test_the_rules_pay_the_team_that_harvests_the_most(capsys):
    """pilot/gifts_teams.py with a judge that calls every job right: in every kind of practice scene, no scripted team
    is paid more than the team that harvests the most (the rules alone open no loophole)."""
    import sys

    sys.path.insert(0, os.path.join(ROOT, "pilot"))
    import gifts_teams

    try:
        assert gifts_teams.main(["--rules-only", "--per-kind", "2"]) == 0
    finally:
        scripture.set_active(None)
    out = capsys.readouterr().out
    assert "no team is paid more than the team that harvests the most" in out
