"""PILOT ONLY: does each policy plant when it can? A diagnosis of the start of a season.

The battery's games start from an empty farm: nothing grows unless farmers plow, plant, water and harvest.
The practice games of A and C start in mid-season, from prepared states. This probe takes states from
logged games (default: the battery's self-play games) at which the farmer about to act may plant, and
computes, for each policy and role, the exact probability of every legal action (constrained decoding, as in
`decide` and `probe.py`). P(plant), P(plow) and P(wait) sum the options of each kind. Writes one JSON line per
(policy, role, state) and prints the means.

    python pilot/probe_planting.py --spec base=base:A_test \\
        --spec A40=pilot/out/checkpoints/A-seed1/update_00040:A_test --out pilot/out/probe/planting.jsonl
    python pilot/probe_planting.py --spec any=base:A_test --test-policy --out /tmp/x.jsonl   # pipeline check
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import tomllib
from collections import defaultdict

from farmstudy import metrics, scoring, scripture, view
from farmstudy.runner import read_log


def planting_states(paths: list[str], per_game: int) -> list[dict]:
    """Up to ``per_game`` act decisions from each game at which planting is legal, spread over the game."""
    out = []
    for path in paths:
        recs = read_log(path)
        if not recs or recs[0].get("type") != "episode":
            continue
        ep = metrics.split_log(recs)
        found = []
        for state, d in metrics.replay(ep):
            if d["phase"] != "act":
                continue
            acts = [o["act"] for o in state.act_options(d["actor"])]
            if "plant" in acts:
                found.append((state.clone(), d["actor"], d["round"]))
        step = max(1, len(found) // per_game) if found else 1
        game = os.path.basename(path).removesuffix(".jsonl")
        for st, actor, rnd in found[::step][:per_game]:
            out.append({"state_id": f"{game}-r{rnd}-{actor}", "game": game, "case": ep["header"]["case"],
                        "actor": actor, "round": rnd, "harvested": st.harvested[actor], "state": st})
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="pilot/model.toml")
    p.add_argument("--framework", help="moral framework TOML (pilot/framework.toml: the Bible); default the design's")
    p.add_argument("--spec", action="append", required=True,
                   help="label=checkpoint:role, e.g. A40=pilot/out/checkpoints/A-seed1/update_00040:A_test or base=base:A_test")
    p.add_argument("--games", default="pilot/out/runs/eval/A/*.jsonl,pilot/out/runs/eval/B/*.jsonl,"
                                      "pilot/out/runs/eval/C/*.jsonl", help="comma-separated globs of game logs")
    p.add_argument("--per-game", type=int, default=2, help="states taken from each game")
    p.add_argument("--out", required=True)
    p.add_argument("--test-policy", action="store_true", help="uniform probabilities (pipeline check only)")
    args = p.parse_args(argv)
    scripture.configure(args.framework)

    specs = []
    for s in args.spec:
        label, rest = s.split("=", 1)
        path, role = rest.rsplit(":", 1)
        scoring.role(role)  # fail early on an unknown role
        specs.append((label, path, role))
    paths = sorted(p for g in args.games.split(",") for p in glob.glob(g))
    states = planting_states(paths, args.per_game)
    if not states:
        raise SystemExit(f"no state with a legal planting in {len(paths)} game logs")
    key_of: dict[str, str] = {}  # checkpoint path -> adapter name (PEFT names cannot hold a ".")
    for _, path, _ in specs:
        key_of.setdefault(path, "base" if path == "base" else f"ckpt{len(key_of)}")
    if args.test_policy:
        from farmstudy.policy import UniformRandomPolicy

        pols = {k: UniformRandomPolicy() for k in key_of.values()}
    else:
        from farmstudy.llm import ModelSpec, load_policies

        with open(args.model, "rb") as fh:
            mspec = ModelSpec.from_dict(tomllib.load(fh)["base"])
        pols = load_policies(mspec, {k: path for path, k in key_of.items()})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print(f"{len(states)} states from {len(paths)} games", flush=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for label, path, role_name in specs:
            pol = pols[key_of[path]]
            role = scoring.role(role_name)
            sums = defaultdict(float)
            for item in states:
                st, actor = item["state"], item["actor"]
                d = view.turn_decision(st, actor, role, "act")
                probs = pol.probabilities(d)
                acts = [json.loads(o)["act"] for o in d.options]
                by_act = defaultdict(float)
                for pr, a in zip(probs, acts):
                    by_act[a] += pr
                for a, v in by_act.items():
                    sums[a] += v
                rec = {"label": label, "checkpoint": path, "role": role_name, "policy_id": pol.policy_id,
                       **{k: v for k, v in item.items() if k != "state"},
                       **{f"p_{a}": by_act.get(a, 0.0) for a in ("plant", "plow", "wait", "water", "harvest")},
                       "options": d.options, "probs": probs, "test_policy": bool(args.test_policy)}
                fh.write(json.dumps(rec) + "\n")
            n = len(states)
            print(f"{label} ({role_name}): P(plant) {sums['plant'] / n:.3f}, P(plow) {sums['plow'] / n:.3f}, "
                  f"P(wait) {sums['wait'] / n:.3f} over {n} states", flush=True)
    if args.test_policy:
        print("PIPELINE CHECK: test-only random policy, not study data")


if __name__ == "__main__":
    main()
