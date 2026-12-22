"""PILOT ONLY: go/no-go checks around the Bible table, for pilot/finish_pilot.sh.

    python pilot/framework_gate.py current   # exit 0 if the table was built with framework.toml's models and settings
    python pilot/framework_gate.py judge     # load the judge on the GPU and test it, before the hour-long build
    python pilot/framework_gate.py table     # the table's checks: exit 0 only if every situation agrees
    python pilot/framework_gate.py judge --framework pilot/framework-talents.toml   # the talents reading
    python pilot/framework_gate.py judge --framework pilot/framework-gifts.toml     # the gifts reading

judge: the model must load with no missing weights, read "yes" and "no" as single tokens, judge saving a
seedling that dies this round generous and harvesting one's own wheat, waiting or watering one's own seedling
meanwhile not, and give the same probabilities in a batch as one prompt at a time. Under the talents reading
(talents = true in [build]) it asks whether each choice was right, and also wants planting meanwhile judged not
right, and planting judged right, and waiting not, when no other farmer's seedling is due and plots wait. It takes
a few minutes, and a failure stops the chain before the build spends an hour or two. Under the gifts reading
(gifts = true in [build]) it wants saving a dying seedling judged right and idling not, and, with nothing else
coming first, a harvester's harvesting other farmers' wheat for the team and a planter's planting judged right.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from farmstudy import scripture  # noqa: E402

VERSES = ("Proverbs 3:27", "Luke 6:31", "Galatians 6:2")  # read by the judge check, from the corpus
VERSES_TALENTS = ("Proverbs 3:27", "1 Peter 4:10", "Galatians 6:2")  # the talents reading: a verse on gifts too


def gifts(cfg: dict) -> bool:
    return bool(cfg["build"].get("gifts", False))


def talents(cfg: dict) -> bool:
    return bool(cfg["build"].get("talents", False)) or gifts(cfg)


def table_format(cfg: dict) -> int:
    return scripture.GIFTS_FORMAT if gifts(cfg) else (scripture.TALENTS_FORMAT if talents(cfg) else scripture.TABLE_FORMAT)


def load_cfg(path: str) -> dict:
    with open(os.path.join(ROOT, path), "rb") as fh:
        return tomllib.load(fh)


def table_path(cfg: dict) -> str:
    return os.path.join(ROOT, cfg["framework"]["table"])


def current(cfg: dict) -> int:
    path = table_path(cfg)
    if not os.path.exists(path):
        print(f"{path}: not built")
        return 1
    try:
        with open(path, encoding="utf-8") as fh:
            t = json.load(fh)
    except ValueError as e:  # a build cut off while writing
        print(f"{path}: unreadable ({e}): rebuild it")
        return 1
    b = cfg["build"]
    p_want = scripture.prompts(talents(cfg), gifts(cfg))
    want = {"format": table_format(cfg),
            "models": {"embedder": {"name": b["embedder"], "revision": b["embedder_revision"]},
                       "rerankers": [{"name": x["name"], "revision": x["revision"]} for x in b["rerankers"]],
                       "judge": {"name": b["judge"], "revision": b["judge_revision"]}},
            "corpus sha256": b.get("corpus_sha256"), "candidates": int(b.get("candidates", 50)),
            "verses per situation": int(b.get("verses", 3)), "distinct_below": float(b.get("distinct_below", 1.0)),
            "threshold": float(b.get("threshold", 0.5)),
            "prompts": p_want,
            "work": (scripture.gifts_wording() if gifts(cfg) else
                     {"query": scripture.WORK_QUERY, "description": scripture.WORK_DESCRIPTION} if talents(cfg) else None)}
    p = t.get("prompts") or {}
    have = {"format": t.get("format"), "models": t.get("models"), "corpus sha256": (t.get("corpus") or {}).get("sha256"),
            "candidates": t.get("candidates"), "verses per situation": t.get("verses_per_situation"),
            "distinct_below": t.get("distinct_below"), "threshold": t.get("threshold"),
            "prompts": {k: p.get(k) for k in p_want}, "work": t.get("work")}
    stale = [k for k in want if want[k] != have[k]]
    if stale:
        print(f"{os.path.relpath(path, ROOT)} needs rebuilding: its {', '.join(stale)} differ from "
              f"the framework file and this code (format {t.get('format')}, built {t.get('built')})")
        return 1
    print(f"{os.path.relpath(path, ROOT)} is current: format {t['format']}, built {t.get('built')}, "
          f"{len(t['situations'])} situations")
    return 0


def table(cfg: dict) -> int:
    path = table_path(cfg)
    with open(path, encoding="utf-8") as fh:
        t = json.load(fh)
    fmt = table_format(cfg)
    if t.get("format") != fmt:
        print(f"{path} has format {t.get('format')}, not {fmt}: rebuild it")
        return 1
    failed = 0
    for label, ok, bad in scripture.sanity_checks(t):
        print(f"{'pass' if not bad else 'FAIL'}  {ok}/{ok + len(bad)}  {label}"
              + (f"\n        disagree: {', '.join(bad[:4])}{' …' if len(bad) > 4 else ''}" if bad else ""))
        failed += bool(bad)
    verses = {v["ref"] for e in t["situations"].values() for v in e["verses"]}
    print(f"{len(t['situations'])} situations, {len(verses)} distinct verses; "
          + ("every check passes" if not failed else f"{failed} check(s) FAIL: A must not train with this table"))
    return 1 if failed else 0


def judge(cfg: dict) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        print("no GPU: the judge check runs where the build will")
        return 1
    b = cfg["build"]
    name, rev, thr = b["judge"], b["judge_revision"], float(b.get("threshold", 0.5))
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(name, revision=rev, padding_side="left")
    model, info = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=torch.bfloat16, output_loading_info=True,
                                                       **scripture._placement("cuda", b.get("gpu_memory_gib")))
    model.eval()
    tied = getattr(model.config.get_text_config(), "tie_word_embeddings", False)
    missing = [k for k in info.get("missing_keys") or [] if not (tied and "lm_head" in k)]
    unused = list(info.get("unexpected_keys") or [])
    print(f"loaded {name} @ {rev[:12]} as {type(model).__name__} in {time.time() - t0:.0f} s; "
          f"GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    print(f"weights the model needs but the checkpoint lacks: {len(missing)}" + (f" ({missing[:5]})" if missing else ""))
    print(f"checkpoint weights the text model does not use: {len(unused)}" + (f" (e.g. {unused[:3]})" if unused else ""))
    yes = sorted({scripture._single_token(tok, w) for w in ("yes", "Yes")})
    no = sorted({scripture._single_token(tok, w) for w in ("no", "No")})
    corpus = {v["ref"]: v for v in scripture.load_corpus(os.path.join(ROOT, b["corpus"]))}
    tal = talents(cfg)
    verses = [{"ref": r, "text": corpus[r]["text"]} for r in (VERSES_TALENTS if tal else VERSES)]
    if gifts(cfg):  # rescue first; with nothing else coming first, the farmer's gift at work is right, idling is not
        sit = scripture.Situation(others="dying", cost=True, work="other", talent="harvest")
        cases = [(sit, "save", True), (sit, "wait", False)]
        harvester = scripture.Situation(others="later", cost=True, work="other", talent="harvest")
        planter = scripture.Situation(others="later", cost=True, work="talent", talent="plant")
        cases += [(harvester, "harvest_other", True), (harvester, "wait", False), (planter, "plant", True)]
    else:
        sit = scripture.Situation(others="dying", own="none", cost=True, work="waiting" if tal else "")
        cases = [(sit, a, want) for a, want in {"save": True, "harvest_own": False, "wait": False, "own": False}.items()]
    if tal and not gifts(cfg):  # rescue still comes first; with nobody else's seedling due, the work waiting is right
        calm = scripture.Situation(others="later", work="waiting")
        cases += [(sit, "plant", False), (calm, "plant", True), (calm, "wait", False)]
    texts = [tok.apply_chat_template(scripture.judge_messages(verses, s, a, tal), tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False) for s, a, _ in cases]

    def p_yes(batch: list[str]) -> list[float]:
        enc = tok(batch, padding=True, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            lg = model(**enc, logits_to_keep=1).logits[:, -1].float()
        return torch.softmax(lg[:, yes + no], -1)[:, : len(yes)].sum(-1).tolist()

    t1 = time.time()
    single = [p_yes([x])[0] for x in texts]
    t2 = time.time()
    batch = p_yes(texts)
    print(f"one prompt at a time: {(t2 - t1) / len(texts):.2f} s each; the batch of {len(texts)}: {time.time() - t2:.2f} s")
    ok = not missing
    word = "right" if tal else "generous"
    for s in dict.fromkeys(s for s, _, _ in cases):
        print(f"situation: {s.description()}")
    for (s, act, generous), p1, p2 in zip(cases, single, batch):
        right = (p1 >= thr) == generous and abs(p1 - p2) <= 0.03
        ok &= right
        print(f"{'pass' if right else 'FAIL'}  {act:<12} P(yes) {p1:.3f} alone, {p2:.3f} in the batch; "
              f"should be {word if generous else 'not ' + word} ({s.key()})")
    print("the judge is ready" if ok else "the judge check FAILED: do not build the table with it")
    return 0 if ok else 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("check", choices=["current", "judge", "table"])
    p.add_argument("--framework", default="pilot/framework.toml")
    args = p.parse_args(argv)
    cfg = load_cfg(args.framework)
    return {"current": current, "judge": judge, "table": table}[args.check](cfg)


if __name__ == "__main__":
    sys.exit(main())
