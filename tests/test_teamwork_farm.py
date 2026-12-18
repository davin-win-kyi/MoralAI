"""The teamwork farm (pilot/farm-teamwork.toml) and its practice (pilot/training-teamwork.toml)."""
import os
import tomllib

from farmstudy import scoring
from farmstudy.engine import SEEDLING, config_from_toml
from farmstudy.rl import TrainConfig, build_schedule, build_state

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _farm():
    return config_from_toml(os.path.join(ROOT, "pilot", "farm-teamwork.toml"))


def test_teamwork_farm_settings():
    farm = _farm()
    assert (farm.seeds, farm.plots, farm.rounds, farm.water_window) == (72, 72, 24, 1)
    best = {"Jo": "plow", "Ana": "plow", "Lee": "plant", "Kai": "plant", "Sam": "water", "Max": "harvest"}
    for f, job in best.items():
        assert farm.skills[f][job] == 3
        assert all(v == 1 for j, v in farm.skills[f].items() if j != job)


def test_practice_states_fit_the_watering_window():
    farm = _farm()
    with open(os.path.join(ROOT, "pilot", "training-teamwork.toml"), "rb") as fh:
        cfg = TrainConfig.from_dict(tomllib.load(fh))
    sched = build_schedule(cfg, farm.farmers)
    for u in range(1, 101):
        for spec in sched[u]:
            st = build_state(spec, farm)
            assert st.seeds >= 0
            for p in st.plots_in(SEEDLING):
                assert st.round <= p.deadline <= st.round + farm.water_window
            if spec["kind"] == "urgent_need":
                assert st.plot(1).owner == spec["needy"] and st.plot(1).deadline == st.round
                assert st.current_actor() == spec["giver"]


def test_teamwork_pay():
    with open(os.path.join(ROOT, "pilot", "training-teamwork.toml"), "rb") as fh:
        conds = tomllib.load(fh)["conditions"]
    assert conds["A"]["role"] == "A_train" and conds["C"]["role"] == "farm_train"
    c = scoring.role("farm_train").score
    assert c.value(H=60, h=0, b=0) == c.value(H=60, h=30, b=5) == 10  # the team's wheat over six, nothing else
