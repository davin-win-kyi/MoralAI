"""PILOT ONLY: when a training run should end, from its practice schedule and the time its games have taken.

Each update plays the same number of practice games, of kinds the run's curriculum sets. A full-season game takes
about twice as long as a mid-season scene, and the curriculum changes during the run (in the study's, a quarter of
the games are full seasons until update 240 and half after), so the pace of the last few updates is a poor guide to
the rest. This rebuilds the run's schedule with the study's own build_schedule, from the train_config its first
checkpoint records, and checks it against the schedule hash recorded there. It fits the minutes a game of each kind
takes to the updates so far: least squares weighted toward recent updates, one coefficient a kind and no intercept,
since every update plays the same number of games. A kind played in fewer than MIN_UPDATES updates, or a set of
kinds the updates so far can't tell apart (as when a new phase of the curriculum starts), is not given a time of its
own: then the fit has two times, one for a full season and one for any scene, and only if even those can't be told
apart one time for every game. Then it adds up the games still to come. A kind not played yet gets the mean of the
scene kinds that have been.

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
MIN_UPDATES = 5  # a kind gets a time of its own once this many updates have played it
FULL = "open_play"  # the full-season kind; every other kind is a mid-season scene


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
        y = np.array([s / 60 for _, _, s in rows])
        w2 = 0.5 ** ((rows[-1][0] - np.array([u for u, _, _ in rows], float)) / HALF_LIFE)
        w = np.sqrt(w2)[:, None]

        def solve(group: dict[str, str]) -> dict[str, float] | None:
            """Minutes a game for each kind, with the kinds in one group sharing a time; None if the updates so far
            can't tell the groups apart."""
            cols = sorted(set(group.values()))
            X = np.array([[sum(1 for k in ks if group[k] == c) for c in cols] for _, ks, _ in rows], float)
            coef, _, rank, _ = np.linalg.lstsq(X * w, y * w[:, 0], rcond=None)
            if rank < len(cols) or (coef <= 0).any():
                return None
            return {k: float(coef[cols.index(group[k])]) for k in kinds}

        played = {k: sum(1 for _, ks, _ in rows if k in ks) for k in kinds}
        per = None
        if min(played.values()) >= MIN_UPDATES:
            per = solve({k: k for k in kinds})  # a time for each kind
        if per is None:
            per = solve({k: k if k == FULL else "scene" for k in kinds})  # a full season, and any scene
        if per is None:  # too little variety to tell even those apart: one time for every game
            games = np.array([len(ks) for _, ks, _ in rows], float)
            one = float((w2 * y).sum() / (w2 * games).sum())
            per = {k: one for k in kinds}
        self.per_game = per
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
