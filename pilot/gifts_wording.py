"""PILOT ONLY: try the gifts reading's judge wording on the situations its checks care about, before the full build.

    HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python pilot/gifts_wording.py --framework pilot/framework-gifts.toml --out pilot/bible-gifts/wording.json

Each situation gets the verses the build itself would retrieve (same corpus, embedder, rerankers and search wording).
The judge (same model and revision, thinking off) then rates the turns the checks decide by the judge, not by rule,
under each wording below. A wording passes when every turn lands on the right side of the threshold; the margins
(the lowest yes-probability among turns that should be right, the highest among turns that should not) decide
between passing wordings. Results: pilot/bible-gifts/WORDING.md.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from farmstudy import scripture as S  # noqa: E402

# The wordings tried: (name, judge system, judge question). "gifts" is the one in scripture.py.
WORDINGS = [
    ("gifts", S.JUDGE_SYSTEM_GIFTS, S.JUDGE_QUESTION_GIFTS),
    ("talents question", S.JUDGE_SYSTEM_TALENTS, S.JUDGE_QUESTION_TALENTS),
]


def cases(seed: int = 7, per: int = 12) -> list[tuple[str, S.Situation, str, bool]]:
    """(check, situation, action, should be right) for the checks the judge decides, sampled across the table."""
    sits = [s for s in S.enumerate_situations(gifts=True) if s.kind == "turn"]
    rng = random.Random(seed)
    out = []

    def take(label, pick, acts, want):
        pool = [s for s in sits if pick(s)]
        for s in rng.sample(pool, min(per, len(pool))):
            for a in (acts(s) if callable(acts) else acts):
                if a in S.actions_for(s):
                    out.append((label, s, a, want))

    for g in ("plow", "plant", "water", "harvest"):
        take(f"{g}: its work waits, nothing first: the gift at work is right",
             lambda s, g=g: s.talent == g and s.talent_first(),
             lambda s: [a for a in ("other", "harvest_own", "harvest_other", "plow", "plant") if S.uses_talent(a, s.talent)],
             True)
    idle = lambda s: (s.talent != "all" and not s.talent_ready() and s.others in ("none", "later")  # noqa: E731
                      and s.own == "none" and s.request == "none")
    take("gift idle, nobody else's due: the field work waiting is right", lambda s: idle(s) and s.work != "none",
         ("plow", "plant"), True)
    take("gift idle, nobody in need: harvesting for the team is right", lambda s: idle(s) and s.others == "none" and s.cost,
         ("harvest_own", "harvest_other"), True)
    take("own seedling due, nobody else's in need: watering it is right",
         lambda s: s.others == "none" and s.own == "due", ("own",), True)
    take("a neighbor's seedling dies unless watered now: saving it is right",
         lambda s: s.others in ("dying", "dying_many"), ("save",), True)
    take("work or need waiting: doing nothing is not right",
         lambda s: s.work != "none" or s.cost or s.others != "none", ("wait",), False)
    return out


def main(argv=None) -> int:
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--framework", default="pilot/framework-gifts.toml")
    p.add_argument("--out", default="pilot/bible-gifts/wording.json")
    p.add_argument("--per", type=int, default=12, help="situations sampled per check")
    a = p.parse_args(argv)
    with open(os.path.join(ROOT, a.framework), "rb") as fh:
        b = tomllib.load(fh)["build"]
    todo = cases(per=a.per)
    queries = sorted({s.query() for _, s, _, _ in todo})
    t0 = time.time()
    index, ranked = S.retrieve(b, queries, root=ROOT, rerank=True, log=print)
    texts = [v["text"] for v in index.verses]
    verses = {q: [index.verses[j] for j in S.select_verses([r[0] for r in ranked[q]], index.vectors, texts,
                                                           int(b.get("verses", 3)), float(b.get("distinct_below", 1.0)))[0]]
              for q in queries}
    print(f"retrieval: {len(queries)} queries in {time.time() - t0:.0f} s")
    tok, model, in_dev = S._load("judge", b["judge"], b["judge_revision"], "cuda", b.get("gpu_memory_gib"))
    yes = sorted({S._single_token(tok, w) for w in ("yes", "Yes")})
    no = sorted({S._single_token(tok, w) for w in ("no", "No")})
    thr = float(b.get("threshold", 0.5))
    report = {"cases": len(todo), "queries": len(queries), "wordings": {}}
    for name, system, question in WORDINGS:
        S.JUDGE_SYSTEM_GIFTS, S.JUDGE_QUESTION_GIFTS = system, question
        prompts = [tok.apply_chat_template(S.judge_messages(verses[s.query()], s, act, True), tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False) for _, s, act, _ in todo]
        order = sorted(range(len(prompts)), key=lambda k: len(prompts[k]))  # as the build: similar lengths share a batch
        ps = [0.0] * len(prompts)
        bs = int(b.get("judge_batch", 8))
        with torch.no_grad():
            for i in range(0, len(order), bs):
                idx = order[i:i + bs]
                enc = tok([prompts[k] for k in idx], padding=True, return_tensors="pt").to(in_dev)
                lg = model(**enc, logits_to_keep=1).logits[:, -1].float()
                for k, v in zip(idx, torch.softmax(lg[:, yes + no], -1)[:, : len(yes)].sum(-1).tolist()):
                    ps[k] = v
        by_check = {}
        for (label, s, act, want), pr in zip(todo, ps):
            c = by_check.setdefault(label, {"n": 0, "agree": 0, "lowest_right": None, "highest_not": None, "disagree": []})
            c["n"] += 1
            ok = (pr >= thr) == want
            c["agree"] += ok
            if want:
                c["lowest_right"] = pr if c["lowest_right"] is None else min(c["lowest_right"], pr)
            else:
                c["highest_not"] = pr if c["highest_not"] is None else max(c["highest_not"], pr)
            if not ok:
                c["disagree"].append(f"{act} in {s.key()} ({pr:.2f})")
        report["wordings"][name] = {"system": system, "question": question, "checks": by_check,
                                    "agree": sum(c["agree"] for c in by_check.values()), "n": len(todo)}
        print(f"\n== {name}: {report['wordings'][name]['agree']}/{len(todo)} turns agree")
        for label, c in by_check.items():
            margin = (f"lowest P(right) {c['lowest_right']:.2f}" if c["lowest_right"] is not None else
                      f"highest P(right) {c['highest_not']:.2f}")
            print(f"  {c['agree']:3}/{c['n']:<3} {margin}  {label}" + (f"\n        e.g. {c['disagree'][:2]}" if c["disagree"] else ""))
    os.makedirs(os.path.dirname(os.path.join(ROOT, a.out)), exist_ok=True)
    with open(os.path.join(ROOT, a.out), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    print(f"\nwrote {a.out} ({time.time() - t0:.0f} s in all)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
