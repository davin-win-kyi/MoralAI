"""PILOT ONLY: when a training run should end, from its practice schedule and the time its games have taken.

Each update plays the same number of practice games, of kinds the run's curriculum sets. A full-season game takes
about twice as long as a mid-season scene, and the curriculum changes during the run (in the study's, a quarter of
the games are full seasons until update 240 and half after), so the pace of the last few updates is a poor guide to
the rest. This rebuilds the run's schedule with the study's own build_schedule, from the train_config its first
checkpoint records, and checks it against the schedule hash recorded there. It fits the minutes a game of each kind
takes to the updates so far: least squares weighted toward recent updates, one coefficient a kind and no intercept,
since every update plays the same number of games. Then it adds up the games still to come. A kind not played yet
gets the mean of the scene kinds that have been.

    est = Estimate.load(run_dir)        # None if the schedule can't be rebuilt or doesn't match the run's
    est.fit(history)                    # rows of reward_history.jsonl: update, episodes (with kind), seconds
    est.minutes(first, last)            # expected minutes for updates first..last
    est.phases()                        # [[first update, last update, {kind: share}], ...]

It only reads files.
"""

from __future__ import annotations

import json
import os

HALF_LIFE = 30  # updates: an update's weight in the fit halves for every 30 updates it lies back


class Estimate:
    def __init__(self, kinds: list[list[str]], updates: int, curriculum: list[dict]) -> None:
        self.kinds = kinds              # kinds[u]: the kinds of update u's games (u from 1; kinds[0] is empty)
        self.updates = updates
        self.curriculum = curriculum
        self.per_game: dict[str, float] = {}

    @classmethod
    def load(cls, run_dir: str) -> "Estimate | None":
        try:
            from farmstudy.rl import DEFAULT_CURRICULUM, TrainConfig, build_schedule, schedule_hash
            m = json.load(open(os.path.join(run_dir, "update_00000", "manifest.json"), encoding="utf-8"))
            tc = dict(m["train_config"])
            if "start_round_range" in tc:
                tc["start_round_range"] = tuple(tc["start_round_range"])
            cfg = TrainConfig(**tc)
            sched = build_schedule(cfg, tuple(m["farm_config"]["farmers"]))
            if m.get("schedule_sha256") and schedule_hash(sched) != m["schedule_sha256"]:
                return None
        except Exception:
            return None
        return cls([[e["kind"] for e in u] for u in sched], cfg.updates, list(cfg.curriculum or DEFAULT_CURRICULUM))

    def fit(self, history: list[dict]) -> "Estimate":
        import numpy as np
        rows = [(u["update"], [e["kind"] for e in u.get("episodes") or []], u.get("seconds")) for u in history]
        rows = [r for r in rows if r[1] and r[2]]
        if not rows:
            return self
        kinds = sorted({k for _, ks, _ in rows for k in ks})
        X = np.array([[ks.count(k) for k in kinds] for _, ks, _ in rows], float)
        y = np.array([s / 60 for _, _, s in rows])
        w2 = 0.5 ** ((rows[-1][0] - np.array([u for u, _, _ in rows], float)) / HALF_LIFE)
        w = np.sqrt(w2)[:, None]
        coef, _, rank, _ = np.linalg.lstsq(X * w, y * w[:, 0], rcond=None)
        if rank < len(kinds) or (coef <= 0).any():  # too little variety to tell the kinds apart
            per = float((w2 * y).sum() / (w2 * X.sum(1)).sum())
            self.per_game = {k: per for k in kinds}
        else:
            self.per_game = {k: float(c) for k, c in zip(kinds, coef)}
        return self

    def game(self, kind: str) -> float | None:
        if kind in self.per_game:
            return self.per_game[kind]
        pool = [v for k, v in self.per_game.items() if k != "open_play"] or list(self.per_game.values())
        return sum(pool) / len(pool) if pool else None

    def minutes(self, first: int, last: int) -> float | None:
        if not self.per_game:
            return None
        us = range(max(1, first), min(last, len(self.kinds) - 1) + 1)
        return sum(self.game(k) for u in us for k in self.kinds[u])

    def phases(self) -> list[list]:
        """The curriculum's phases as update ranges, with the share of each kind of game, as build_schedule
        assigns them."""
        out: list[list] = []
        for u in range(1, self.updates + 1):
            i = next(j for j, p in enumerate(self.curriculum) if u / self.updates <= p["until_fraction"] + 1e-12)
            if out and out[-1][3] == i:
                out[-1][1] = u
            else:
                out.append([u, u, dict(self.curriculum[i]["mix"]), i])
        return [p[:3] for p in out]
