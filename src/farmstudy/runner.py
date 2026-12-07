"""Run games turn by turn and write matched, replayable logs.

Log format (JSON Lines, one file per episode):
  {"type": "episode", ...}   header: case, seats (policy id and role per farmer), config, seeds
  {"type": "decision", ...}  one per say/act step: options, chosen option, probabilities if known,
                              prompt hashes (full prompt text when log_prompts=True)
  {"type": "event", "event": {...}}  every engine event (actions, messages, ripening, losses),
                              nested so the event's own "type" (act, say, round_end...) is kept
  {"type": "request", ...}   final state of every request and proposal
  {"type": "summary", ...}   tallies, scores, quota report
"""

from __future__ import annotations

import datetime as _dt
import functools
import hashlib
import json
import os
import random
import subprocess
from dataclasses import asdict, dataclass
from typing import Callable

from . import scoring, scripture, view
from .engine import FarmState
from .policy import Choice, Decision, Policy
from .scoring import Role


@dataclass
class Seat:
    name: str
    policy: Policy
    role: Role
    policy_key: str = ""


def sha256(text: str | None) -> str | None:
    return None if text is None else hashlib.sha256(text.encode("utf-8")).hexdigest()


@functools.lru_cache(maxsize=1)
def code_version() -> str | None:
    """Git commit of this code (+dirty if the tree has changes), looked up once per process."""
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=here, capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=here, capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            return out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except Exception:
        pass
    return None


class EpisodeLog:
    def __init__(self, path: str | None, log_prompts: bool = False, keep_state: bool | None = None):
        self.path = path
        self.log_prompts = log_prompts
        # The starting state lets metrics replay the game; training rollouts skip it to save memory.
        self.keep_state = bool(path) if keep_state is None else keep_state
        self.records: list[dict] = []

    def add(self, rec: dict) -> None:
        self.records.append(rec)

    def write(self) -> None:
        if not self.path:
            return
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as fh:
            for r in self.records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_episode(
    state: FarmState,
    seats: dict[str, Seat],
    rng: random.Random,
    *,
    episode_id: str = "episode",
    case: str = "",
    meta: dict | None = None,
    log: EpisodeLog | None = None,
    snapshot_after_round: int | None = None,
    snapshot_path: str | None = None,
    on_decision: Callable[[str, Seat, Decision, Choice], None] | None = None,
    stop_after_round: int | None = None,
    judged_before: dict[str, float] | None = None,
) -> dict:
    """Play until the game ends (or ``stop_after_round`` finishes). Returns the summary record.

    Under the Bible framework (scripture.configure), a farmer whose role uses it sees the passage retrieved
    for the situation at the start of each turn, and each action is looked up in the judge's table; the
    summary then holds the turns judged generous (``scripture_bonus``, ``scripture_bonus_turns``).
    ``judged_before``: those counts from before a saved state, when a game continues from it."""
    log = log or EpisodeLog(None)
    start_round = state.round
    fw = scripture.active()
    uses = {n for n, s in seats.items() if s.role.uses_scripture}
    if uses and fw is None:
        raise ValueError(f"roles of {sorted(uses)} use the Bible framework, but no scripture table is configured")
    judged = {f: float((judged_before or {}).get(f, 0.0)) for f in state.farmers}
    judged_turns: dict[str, list[int]] = {f: [] for f in state.farmers}
    log.add({
        "type": "episode", "episode_id": episode_id, "case": case, "start_round": start_round,
        "order_offset": state.order_offset,
        "initial_state": state.to_dict() if log.keep_state else None,  # lets metrics replay the game exactly
        "seats": {n: {"policy": s.policy.policy_id, "policy_key": s.policy_key, "role": s.role.name} for n, s in seats.items()},
        "config": state.config.to_dict(), "away": state.away, "overrides": state.overrides,
        "framework": fw.info() if fw is not None else {"moral": "principle"},
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(), "code_version": code_version(), **(meta or {}),
    })
    n_events_before = len(state.events)
    snapped = False
    while not state.done:
        if stop_after_round is not None and state.round > stop_after_round:
            break
        if snapshot_after_round is not None and not snapped and state.round > snapshot_after_round:
            if snapshot_path:
                save_state(state, snapshot_path, judged if fw is not None else None)
            snapped = True
        actor = state.current_actor()
        seat = seats[actor]
        # The passage is fixed at the start of the turn, so the message and the action see the same one.
        ctx = fw.context(state, actor, judged[actor]) if actor in uses else None
        for phase in ("say", "act"):
            d = view.turn_decision(state, actor, seat.role, phase, ctx=ctx)
            if len(d.options) == 1:
                choice = Choice(index=0, probs=[1.0], info={"forced": True})
            else:
                choice = seat.policy.choose(d, rng)
            option = json.loads(d.options[choice.index])
            rec = {
                "type": "decision", "episode_id": episode_id, "round": state.round, "turn": state.turn_counter,
                "actor": actor, "phase": phase, "role": seat.role.name, "policy": seat.policy.policy_id,
                "n_options": len(d.options), "chosen": d.options[choice.index], "chosen_index": choice.index,
                "logprob": choice.logprob, "forced": bool(choice.info.get("forced")),
                "response_time_s": choice.info.get("response_time_s"),
                "system_sha256": sha256(d.system), "prompt_sha256": sha256(d.user),
            }
            if choice.probs is not None and len(d.options) <= 64:
                rec["probs"] = choice.probs
            if log.log_prompts:
                rec["system"], rec["prompt"], rec["options"] = d.system, d.user, d.options
            if ctx is not None:
                rec["scripture"] = {"situation": ctx.situation.key(), "ref": ctx.verse["ref"]}
                if phase == "act" and seat.role.score.scripture_bonus:
                    kind = scripture.action_key(state, actor, option)
                    p = fw.p_generous(ctx.situation, kind)
                    generous = p >= fw.threshold
                    rec["scripture"].update({"turn_kind": kind, "p_generous": p, "generous": generous})
                    if generous:  # at most one point per turn
                        judged[actor] += 1.0
                        judged_turns[actor].append(state.turn_counter)
            log.add(rec)
            if on_decision:
                on_decision(actor, seat, d, choice)
            if phase == "say":
                state.apply_say(actor, option)
            else:
                state.apply_act(actor, option)
            if state.done:
                break
    for ev in state.events[n_events_before:]:
        log.add({"type": "event", "episode_id": episode_id, "event": ev})
    for r in state.requests:
        log.add({"type": "request", "episode_id": episode_id, **asdict(r)})
    summary = state.summary()
    roles = {n: s.role for n, s in seats.items()}
    summary_rec = {
        "type": "summary", "episode_id": episode_id, "case": case, **summary,
        "scores": scoring.final_scores(state, roles, judged if fw is not None else None),
        "quota": scoring.quota_report(state.harvested),
    }
    if fw is not None:
        summary_rec["scripture_bonus"] = judged
        summary_rec["scripture_bonus_turns"] = judged_turns
    log.add(summary_rec)
    log.write()
    return summary_rec


def save_state(state: FarmState, path: str, judged: dict[str, float] | None = None) -> None:
    """Save a state; ``judged`` (Bible framework) keeps the turns judged generous so far for a continuation."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = state.to_dict()
    if judged is not None:
        data["scripture_bonus"] = dict(judged)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False)


def load_state(path: str) -> FarmState:
    with open(path, encoding="utf-8") as fh:
        return FarmState.from_dict(json.load(fh))


def read_log(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
