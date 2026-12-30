"""PILOT ONLY: live.json, the data behind the report page's "Training now" tab, read from a pilot run's files alone.

    python pilot/live_page.py --root pilot/out-talents --out /path/to/page/live.json
    python pilot/live_page.py --root pilot/out-talents --out live.json --title "..." --reading "..."
    python pilot/live_page.py --root pilot/out-talents --out live.json --result A "title" "summary"

The report page (pilot/reports/index.html, published as a claude.ai artifact) fetches live.json from beside
itself, so publishing this one small file refreshes the page's live tab. The file holds:

  - each condition's run (A, C): status, updates done and planned, step size, pace, expected end (eta.py: from the
    games still to come in its practice schedule), the schedule's phases, its W&B run, one row of numbers per
    update, and the time of each saved checkpoint; for a run not started, the hours it should take, from the
    minutes its stopped first try took a game;
  - the first tries that were stopped, the same way, for comparison;
  - the progress notes sent so far (time and subject, the latest in full) and the chain's last line;
  - an optional short reading of the numbers (--title, --reading), kept from the last file if not given;
  - an optional summary of each finished run (--result COND TITLE TEXT), shown with that run's own charts while the
    next run trains, kept from the last file if not given.

It prints what it wrote, to be read before it is published. It only reads the run's files.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import report_data  # noqa: E402
from progress_mail import ROOT, mean, read_env  # noqa: E402
from wandb_log import CONDITIONS, run_id  # noqa: E402
from eta import Estimate  # noqa: E402

W_PROJECT = "https://forge.coreweave.com/wandb/davinkyi-university-of-washington/generousai-pilot"


def iso(ts: float | None) -> str | None:
    return dt.datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds") if ts else None


def iso_s(t: str | None) -> str | None:
    """An ISO time from a manifest, to whole seconds in local time: some browsers refuse microseconds."""
    try:
        return dt.datetime.fromisoformat(t).astimezone().isoformat(timespec="seconds") if t else None
    except ValueError:
        return t


def rnd(v, n: int = 2):
    return None if v is None else round(v, n)


def rows(updates: list[dict]) -> dict:
    """One entry per update, column by column: u update, ws each full-season game's team wheat, sc the scenes'
    mean, tw all four games' mean, help, judged, lost (per game), ent entropy, ret return, min minutes."""
    out = {k: [] for k in ("u", "ws", "sc", "tw", "help", "judged", "lost", "ent", "ret", "min")}
    for u in updates:
        eps = u.get("episodes") or []
        out["u"].append(u["update"])
        out["ws"].append([e["team_wheat"] for e in eps if e["kind"] == "open_play"])
        out["sc"].append(rnd(mean([e["team_wheat"] for e in eps if e["kind"] != "open_play"])))
        out["tw"].append(rnd(u.get("team_wheat")))
        out["help"].append(rnd(u.get("help_turns_per_game")))
        out["judged"].append(rnd(u.get("judged_generous_turns_per_game")))
        out["lost"].append(rnd(u.get("lost_seedlings")))
        out["ent"].append(rnd(u.get("entropy"), 4))
        out["ret"].append(rnd(u.get("mean_return")))
        out["min"].append(rnd((u.get("seconds") or 0) / 60, 1))
    return out


def run_info(root: str, run_dir: str, cond: str, stopped: bool = False) -> dict:
    man0_path = os.path.join(run_dir, "update_00000", "manifest.json")
    if not os.path.exists(man0_path):
        return {"cond": cond, "status": "waiting"}
    man0 = json.load(open(man0_path, encoding="utf-8"))
    tc = man0.get("train_config") or {}
    t = report_data.training(run_dir) or {"updates": []}
    ups = t["updates"]
    done = ups[-1]["update"] if ups else 0
    planned = tc.get("updates")
    hist = os.path.join(run_dir, "reward_history.jsonl")
    last = os.path.getmtime(hist) if os.path.exists(hist) else None
    secs = [u["seconds"] for u in ups[-20:]]
    pace = sum(secs) / len(secs) / 60 if secs else None  # minutes an update lately, as shown
    finished = bool(planned) and done >= planned
    est = Estimate.load(run_dir)
    going = bool(planned) and not finished and not stopped
    togo = est.fit(ups).minutes(done + 1, planned) if est and going else None
    if togo is None and pace and going:
        togo = pace * (planned - done)
    eta = last + togo * 60 if togo is not None and last else None
    ckpts = []
    for m in sorted(glob.glob(os.path.join(run_dir, "update_*", "manifest.json"))):
        mm = json.load(open(m, encoding="utf-8"))
        ckpts.append([mm.get("update"), iso_s(mm.get("created"))])
    rid = run_id(root, f"train-{cond}", man0.get("created", ""), man0.get("adapter_file_sha256", ""))
    farm = man0.get("farm_config") or {}
    return {"cond": cond, "status": "stopped" if stopped else "finished" if finished else "training",
            "role": man0.get("role"), "farm": {k: farm.get(k) for k in ("seeds", "plots", "water_window")},
            "done": done, "planned": planned, "lr": tc.get("learning_rate"), "started": iso_s(man0.get("created")),
            "last_at": iso(last), "pace": rnd(pace, 1), "eta": iso(eta), "phases": est.phases() if est else None,
            "wandb": f"{W_PROJECT}/runs/{rid}", "rows": rows(ups), "checkpoints": ckpts}


def chain_state(root: str) -> dict:
    """running, stopped or done, from the last line of finish.log that starts a stage or ends the chain.
    A stop also gives its time ("at") and, from crashwatch's INCIDENT line before it, the step and why."""
    log = os.path.join(root, "finish.log")
    state = {"state": "running", "line": None}
    incident = None
    if os.path.exists(log):
        for ln in open(log, encoding="utf-8", errors="ignore").read().splitlines()[-2000:]:
            i = re.match(r"INCIDENT RECORDED: [^·]+· (.+?) · (.+)$", ln)
            if i:
                incident = {"step": i.group(1).strip(), "why": i.group(2).strip()}
            m = re.match(r"\[(.{19})\] (finish_pilot: (STOPPED|done)\b.*|train [AC]\b.*)", ln)
            if m:
                kind = m.group(3)
                state = {"state": "stopped" if kind == "STOPPED" else "done" if kind == "done" else "running",
                         "line": ln[:300]}
                if kind == "STOPPED":
                    state["at"] = iso(dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp())
                    state.update(incident or {})
                incident = None
    return state


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="pilot/out-talents", help="the pilot output folder")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", required=True, help="where to write live.json")
    p.add_argument("--title", help="a one-line finding for the tab's heading (kept from the last file if not given)")
    p.add_argument("--reading", help="two or three sentences reading the numbers (kept from the last file if not given)")
    p.add_argument("--result", nargs=3, metavar=("COND", "TITLE", "TEXT"),
                   help="a finished run's summary, for its own section of the tab (kept from the last file if not given)")
    p.add_argument("--env", default=os.path.join(ROOT, ".env"), help="for MAIL_EVERY")
    args = p.parse_args(argv)
    root = os.path.abspath(args.root)
    ck = os.path.join(root, "checkpoints")
    runs = [run_info(root, os.path.join(ck, f"{c}-seed{args.seed}"), c) for c in CONDITIONS]
    first = [run_info(root, d, os.path.basename(d).split("-")[0], stopped=True)
             for d in sorted(glob.glob(os.path.join(ck, f"*-seed{args.seed}-stopped-*")))]
    for r in runs:  # a run not started: its schedule is a started run's (same seed and config), its pace its first try's
        started = [os.path.join(ck, f"{x['cond']}-seed{args.seed}") for x in runs if x["status"] != "waiting"]
        tries = sorted(glob.glob(os.path.join(ck, f"{r['cond']}-seed{args.seed}-stopped-*")))
        if r["status"] == "waiting" and started and tries:
            est = Estimate.load(started[0])
            hist = (report_data.training(tries[-1]) or {}).get("updates") or []
            mins = est.fit(hist).minutes(1, est.updates) if est and hist else None
            if mins:
                r["est_h"], r["phases"] = rnd(mins / 60, 1), est.phases()
        elif r["status"] == "training" and not r["done"] and r["eta"] is None and r.get("started") and tries:
            # started, but no update done yet: time its schedule at its first try's minutes a game, from its start
            est = Estimate.load(os.path.join(ck, f"{r['cond']}-seed{args.seed}"))
            hist = (report_data.training(tries[-1]) or {}).get("updates") or []
            mins = est.fit(hist).minutes(1, r["planned"]) if est and hist and r["planned"] else None
            if mins:
                r["eta"] = iso(dt.datetime.fromisoformat(r["started"]).timestamp() + mins * 60)
    chain = chain_state(root)
    if chain["state"] == "stopped":
        for r in runs:
            if r["status"] == "training":
                r["status"] = "stopped"
    state_path = os.path.join(root, "logs", "progress_mail.json")
    notes = json.load(open(state_path, encoding="utf-8")).get("_notes", []) if os.path.exists(state_path) else []
    every = os.environ.get("MAIL_EVERY") or read_env(args.env).get("MAIL_EVERY") or "10"
    old = json.load(open(args.out, encoding="utf-8")) if os.path.exists(args.out) else {}
    reading = dict(old.get("reading") or {})
    now = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    if args.title is not None or args.reading is not None:
        if args.title is not None:
            reading["title"] = args.title
        if args.reading is not None:
            reading["text"] = args.reading
        reading["at"] = now
    results = dict(old.get("results") or {})
    if args.result:
        cond, title, text = args.result
        if cond not in CONDITIONS:
            sys.exit(f"--result: {cond} is not one of {', '.join(CONDITIONS)}")
        results[cond] = {"title": title, "text": text, "at": now}
    data = {"made": now, "every": int(every) if str(every).isdigit() else 10, "runs": runs, "first": first,
            "chain": chain, "notes": [[n[0], n[1]] for n in notes[::-1]],
            "latest": {"sent": notes[-1][0], "subject": notes[-1][1], "text": notes[-1][2]} if notes else None,
            "reading": {k: v for k, v in reading.items() if v} or None, "results": results or None}
    tmp = args.out + ".tmp"
    json.dump(data, open(tmp, "w", encoding="utf-8"), separators=(",", ":"), ensure_ascii=False)
    os.replace(tmp, args.out)

    print(f"wrote {args.out}: {os.path.getsize(args.out):,} bytes, made {now}")
    print(f"chain: {chain['state']}; {chain['line']}")
    for r in runs + first:
        if r["status"] == "waiting":
            print(f"{r['cond']}: waiting" + (f"; should take about {r['est_h']} h" if r.get("est_h") else ""))
            continue
        rw = r["rows"]
        print(f"{r['cond']} ({r['status']}, lr {r['lr']}): update {r['done']} of {r['planned']}, {r['pace']} min an "
              f"update, eta {r['eta']}, last {r['last_at']}, {len(r['checkpoints'])} checkpoints, {r['wandb']}")
        for i in range(0, len(rw["u"]), 10):
            sl = slice(i, i + 10)
            ws = [w for g in rw["ws"][sl] for w in g]
            print(f"  updates {rw['u'][sl][0]:>3}-{rw['u'][sl][-1]:<3} full-season wheat {mean(ws) or 0:5.1f} "
                  f"({len(ws)} games)  all {mean(rw['tw'][sl]):5.1f}  help {mean(rw['help'][sl]):5.1f}  judged "
                  f"{mean(rw['judged'][sl]):5.1f}  lost {mean(rw['lost'][sl]):4.1f}  entropy {mean(rw['ent'][sl]):.3f}")
    print(f"notes: {len(notes)}; latest: {data['latest']['sent'] + ' ' + data['latest']['subject'] if notes else None}")
    if data["latest"]:
        print(data["latest"]["text"])
    print(f"reading: {data['reading']}")
    for cond, res in (data["results"] or {}).items():
        print(f"result {cond}: {res}")


if __name__ == "__main__":
    main()
