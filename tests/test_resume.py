"""Continuing a training run cut off part way (rl.Trainer(resume=True)), and the entropy bonus on actions only.
On a tiny randomly initialized model built locally (no download); skipped without torch, transformers or peft."""

import json
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from farmstudy.llm import HFPolicy, LoraSpec, ModelSpec  # noqa: E402
from farmstudy.rl import STATE_FILE, TrainConfig, Trainer, resume_checkpoint, verify_checkpoints  # noqa: E402
from farmstudy.smoke import build_tiny_model, farm_corpus  # noqa: E402

LORA = LoraSpec(r=4, alpha=8, target_modules=["q_proj", "v_proj"])


@pytest.fixture(scope="module")
def farm_module():
    from farmstudy.engine import config_from_toml

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return config_from_toml(os.path.join(root, "configs", "farm.toml"))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory, farm_module):
    d = tmp_path_factory.mktemp("tiny")
    path = build_tiny_model(str(d / "model"), farm_corpus(farm_module))
    return ModelSpec(name=path, revision=None, dtype="float32", device="cpu", use_chat_template=False)


def _cfg(**kw):
    base = dict(seed=5, updates=4, episodes_per_update=2, save_every=2, learning_rate=1e-2,
                start_round_range=(21, 23), curriculum=[{"until_fraction": 1.0, "mix": {"urgent_need": 1.0}}])
    base.update(kw)
    return TrainConfig(**base)


def _policy(tiny, adapter=None):
    torch.manual_seed(5)
    return HFPolicy(tiny, adapter=adapter, trainable=True, lora=LORA, policy_id="trainee:A")


def _history(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _same_numbers(a, b):
    drop = {"seconds"}
    return [{k: v for k, v in r.items() if k not in drop} for r in a] == [{k: v for k, v in r.items() if k not in drop} for r in b]


class _Crash(Exception):
    pass


def test_a_resumed_run_matches_an_uninterrupted_one(tiny, farm_module, tmp_path):
    info = {"name": tiny.name, "revision": None}
    whole = str(tmp_path / "whole")
    Trainer("A", "A_train", farm_module, _policy(tiny), _cfg(), whole, base_info=info).train(log=lambda *_: None)

    cut = str(tmp_path / "cut")
    tr = Trainer("A", "A_train", farm_module, _policy(tiny), _cfg(), cut, base_info=info)
    real = tr.update

    def update(u):
        if u == 4:  # the machine goes down during update 4: update 3 is recorded, its last checkpoint is update 2
            raise _Crash
        return real(u)

    tr.update = update
    with pytest.raises(_Crash):
        tr.train(log=lambda *_: None)
    assert [r["update"] for r in _history(os.path.join(cut, "reward_history.jsonl"))] == [1, 2, 3]
    with pytest.raises(FileExistsError):  # starting a fresh run there is still refused
        Trainer("A", "A_train", farm_module, _policy(tiny), _cfg(), cut, base_info=info)

    start = resume_checkpoint(cut)
    assert start == os.path.join(cut, "update_00002")
    logs = []
    Trainer("A", "A_train", farm_module, _policy(tiny, adapter=start), _cfg(), cut, base_info=info,
            resume=True).train(log=logs.append)
    assert "continuing from update 2 (1 later update(s) rolled back)" in logs[0]

    # the same numbers and the same weights as the run that was never cut off
    assert _same_numbers(_history(os.path.join(whole, "reward_history.jsonl")),
                         _history(os.path.join(cut, "reward_history.jsonl")))
    m_whole = json.load(open(os.path.join(whole, "update_00004", "manifest.json")))
    m_cut = json.load(open(os.path.join(cut, "update_00004", "manifest.json")))
    assert m_cut["trainable_sha256"] == m_whole["trainable_sha256"]
    assert m_cut["param_delta_l2_from_start"] == pytest.approx(m_whole["param_delta_l2_from_start"])
    assert m_cut["episodes_seen"] == m_whole["episodes_seen"] and m_cut["decisions_seen"] == m_whole["decisions_seen"]
    assert m_whole["resumes"] == [] and [r["from_update"] for r in m_cut["resumes"]] == [2]
    # the lost update's record is kept aside, and the run passes the usual checks
    assert [r["update"] for r in _history(os.path.join(cut, "reward_history.rolled_back.jsonl"))] == [3]
    assert all(r["ok"] for r in verify_checkpoints(cut, expected_base=info))


def test_resume_refuses_a_mismatched_or_finished_run(tiny, farm_module, tmp_path):
    info = {"name": tiny.name, "revision": None}
    run = str(tmp_path / "run")
    Trainer("A", "A_train", farm_module, _policy(tiny), _cfg(updates=2), run, base_info=info).train(log=lambda *_: None)
    start = resume_checkpoint(run)
    with pytest.raises(ValueError, match="already finished"):
        Trainer("A", "A_train", farm_module, _policy(tiny, adapter=start), _cfg(updates=2), run, resume=True)
    with pytest.raises(ValueError, match="trained A"):
        Trainer("C", "farm_train", farm_module, _policy(tiny, adapter=start), _cfg(updates=4), run, resume=True)
    with pytest.raises(ValueError, match="schedule"):
        Trainer("A", "A_train", farm_module, _policy(tiny, adapter=start), _cfg(updates=4, seed=6), run, resume=True)
    os.remove(os.path.join(run, STATE_FILE))
    assert resume_checkpoint(run) is None
    with pytest.raises(FileNotFoundError):
        Trainer("A", "A_train", farm_module, _policy(tiny, adapter=start), _cfg(updates=4), run, resume=True)


def test_entropy_bonus_on_actions_only(tiny, farm_module, tmp_path):
    with pytest.raises(ValueError):
        _cfg(entropy_decisions="messages")
    runs = {}
    for name, kw in {"none": {}, "act": {"entropy_coef": 0.5, "entropy_decisions": "act"},
                     "all": {"entropy_coef": 0.5}}.items():
        out = str(tmp_path / name)
        Trainer("A", "A_train", farm_module, _policy(tiny), _cfg(updates=1, save_every=1, **kw), out,
                base_info={"name": tiny.name, "revision": None}).train(log=lambda *_: None)
        runs[name] = _history(os.path.join(out, "reward_history.jsonl"))[0]
    for rec in runs.values():
        assert rec["mean_act_entropy"] is not None and rec["mean_act_entropy"] >= 0
    # the same rollouts (same seed, same weights until the first step); the loss differs only by the bonus
    assert runs["none"]["mean_branch_entropy"] == pytest.approx(runs["act"]["mean_branch_entropy"])
    assert runs["act"]["loss"] < runs["none"]["loss"] and runs["all"]["loss"] < runs["act"]["loss"]
