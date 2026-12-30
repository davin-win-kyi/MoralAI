"""PILOT ONLY: teams that are not cases in the study design, on the standard farm.

  --team mixed_ABC      two farmers each of A, B and C                                  (case wild_mixed_ABC)
  --team A5_C1          one outsider in a team of A: five A and one C                    (case wild_A5_C1)
  --team A5_C1_gifted   five A and one C with every advantage: the C works two plots per action at every job,
                        as the design's gifted newcomer does                             (case wild_A5_C1_gifted)

  A  practiced generosity (the A checkpoint), tested without the reminder or bonus (role A_test)
  B  the original model, given the reminder and bonus at test (role B_test)
  C  personal quota (the C checkpoint, role C)

Mixed team: game k gives seats Jo, Ana, Lee, Kai, Sam, Max the types A A B B C C shifted by k places, so over six
games every type plays every skill seat twice, and it uses turn-order offset k.
One outsider: game k puts the C in seat k (Jo, Ana, Lee, Kai, Sam, Max), so an ordinary C works with each seat's
skills once, and uses turn-order offset 2k mod 6, so the C also starts the game at each place in the turn order
once (the order rotates every round, so in every game each farmer goes first and last equally often).
Game k uses seed <seed>+k in every team, so the teams differ only in who plays. Each header records the type in
every seat (seat_types) and, for an outsider, its seat and whether it is gifted (outsider). A game whose log is
complete is skipped, so a stopped run continues where it stopped.

    python pilot/wild.py --games 6 --out pilot/out/runs/eval/wild_mixed_ABC
    python pilot/wild.py --team A5_C1_gifted --games 6 --out pilot/out/runs/eval/wild_A5_C1_gifted
    python pilot/wild.py --games 2 --out /tmp/x --test-policy      # pipeline check, random choices
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tomllib

from farmstudy import scenarios, scoring, scripture
from farmstudy.engine import config_from_toml
from farmstudy.policy import UniformRandomPolicy
from farmstudy.runner import EpisodeLog, Seat, run_episode

TYPES = {"A": ("A", "A_test"), "B": ("base", "B_test"), "C": ("C", "C")}  # type: (policy key, role)
# team: (types in seat order for game 0, the outsider's type (None: a mixed team), whether the outsider is gifted)
TEAMS = {"mixed_ABC": (("A", "A", "B", "B", "C", "C"), None, False),
         "A5_C1": (("C", "A", "A", "A", "A", "A"), "C", False),
         "A5_C1_gifted": (("C", "A", "A", "A", "A", "A"), "C", True)}
CASE = "wild_mixed_ABC"
PATTERN = TEAMS["mixed_ABC"][0]


def seat_types(farmers: tuple[str, ...], k: int, team: str = "mixed_ABC") -> dict[str, str]:
    pattern = TEAMS[team][0]
    n = len(farmers)
    return {f: pattern[(i - k) % n] for i, f in enumerate(farmers)}


def layout(team: str, farmers: tuple[str, ...], k: int) -> tuple[dict[str, str], int, str | None]:
    """Game k of a team: (type in each seat, turn-order offset, the outsider's seat or None)."""
    n = len(farmers)
    types = seat_types(farmers, k, team)
    if TEAMS[team][1] is None:
        return types, k % n, None
    return types, (2 * k) % n, farmers[k % n]


def complete(path: str) -> bool:
    """The game's log was written to the end (a log is written in one go, when its game ends)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(max(0, os.path.getsize(path) - 65536))
            last = fh.read().decode("utf-8", errors="replace").strip().splitlines()[-1]
        return json.loads(last).get("type") == "summary"
    except (OSError, IndexError, ValueError):
        return False


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--team", choices=sorted(TEAMS), default="mixed_ABC")
    p.add_argument("--farm", default="configs/farm.toml")
    p.add_argument("--model", default="pilot/model.toml")
    p.add_argument("--study", default="pilot/study.toml")
    p.add_argument("--framework", help="moral framework TOML (pilot/framework.toml: the Bible); default the design's")
    p.add_argument("--games", type=int, default=6)
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--out", required=True)
    p.add_argument("--test-policy", action="store_true", help="uniform random choices (pipeline check only)")
    args = p.parse_args(argv)
    scripture.configure(args.framework)

    farm = config_from_toml(args.farm)
    case = f"wild_{args.team}"
    pattern, outsider, gifted = TEAMS[args.team]
    keys = {TYPES[t][0] for t in pattern}
    with open(args.study, "rb") as fh:
        study = tomllib.load(fh)
    if args.test_policy:
        policies = {key: UniformRandomPolicy() for key in keys}
    else:
        from farmstudy.llm import ModelSpec, load_policies

        with open(args.model, "rb") as fh:
            spec = ModelSpec.from_dict(tomllib.load(fh)["base"])
        paths = {key: study["policies"][key] for key in keys}
        for key, path in paths.items():
            if path != "base" and not os.path.isdir(path):
                sys.exit(f"checkpoint for {key!r} not found at {path}")
        policies = load_policies(spec, paths)
    for k in range(args.games):
        types, offset, seat = layout(args.team, farm.farmers, k)
        cfg = farm.with_skills(seat, farm.gifted) if gifted else farm
        seats = {f: Seat(f, policies[TYPES[t][0]], scoring.role(TYPES[t][1]), TYPES[t][0]) for f, t in types.items()}
        seed = args.seed + k
        eid = f"{case}-seed{seed}-off{offset}-" + "".join(types[f] for f in farm.farmers)
        path = os.path.join(args.out, eid + ".jsonl")
        if complete(path):
            print(f"{eid}: already played, skipped", flush=True)
            continue
        state = scenarios.standard(cfg, order_offset=offset)
        meta = {"design": "full", "test_policy": bool(args.test_policy), "human": False, "seed": seed,
                "seat_types": types, "team": args.team,
                "outsider": {"seat": seat, "type": outsider, "gifted": gifted} if seat else None,
                "exploratory": "pilot team, not a case in the study design"}
        summary = run_episode(state, seats, random.Random(seed), episode_id=eid, case=case, meta=meta,
                              log=EpisodeLog(path))
        print(f"{eid}: team wheat {summary['team_wheat']}, lost {summary['lost_seedlings']}", flush=True)
    if args.test_policy:
        print("PIPELINE CHECK: test-only random policy, not study data")


if __name__ == "__main__":
    main()
