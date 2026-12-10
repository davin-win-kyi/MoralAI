"""PILOT ONLY: progress reports by email while a pilot run trains, read from its files alone.

    python pilot/progress_mail.py --root pilot/out-talents --dry-run   # print what is due now; send nothing
    python pilot/progress_mail.py --root pilot/out-talents --test      # send one short test message
    python pilot/progress_mail.py --root pilot/out-talents --follow    # look every 10 minutes and send what is due

What it sends
  - A progress report every --every updates of each training run (default 10, at each checkpoint: every 1.5 to
    2.5 hours on the 4080): how far each run is, its pace and when it should end, its last 10 updates against
    its first 10, and one line for each update since the last report. MAIL_EVERY in .env overrides --every,
    and is read again at every look, so the pace of reports can change while it runs.
  - A note at once when a run starts or finishes, when the chain stops (a STOPPED line in finish.log), and
    when the chain is done.
  - A warning when whole-season games stop producing: the last three each grew under 5 wheat, or the last 10
    updates average under half of the first 10. The farm stops producing, as A's did in the pilot.

How it sends
  - As W&B alerts, from a small run of its own in the same group. W&B emails them to the address on your W&B
    account if email alerts are on in your W&B user settings. W&B cuts an alert to 1000 characters, so an alert
    carries the running agent's summary and the links first; the email and the table below carry everything.
  - Into W&B as a table, progress_notes in that run, newest first, which pilot/wandb_live_report.py shows.
  - By email too, if .env sets SMTP_HOST, SMTP_USER, SMTP_PASSWORD and MAIL_TO (SMTP_PORT defaults to 587 with
    STARTTLS; MAIL_FROM defaults to SMTP_USER). .env is in .gitignore: keep passwords there, never in git.

What it sent is kept in <root>/logs/progress_mail.json, so a restart sends nothing twice. It never writes to
the run's other files, so it can start and stop at any time.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import smtplib
import sys
import time
from email.message import EmailMessage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import report_data  # noqa: E402
from wandb_log import CONDITIONS, api_host, logged_in, run_id  # noqa: E402

WATCH = ("team_wheat", "open_play_team_wheat", "scene_team_wheat", "help_turns_per_game",
         "judged_generous_turns_per_game", "lost_seedlings", "entropy", "mean_return")
LABELS = {"team_wheat": "total team wheat, all games", "open_play_team_wheat": "total team wheat, full seasons",
          "scene_team_wheat": "total team wheat, mid-season scenes", "help_turns_per_game": "turns spent helping a game",
          "judged_generous_turns_per_game": "turns the judge rated right a game",
          "lost_seedlings": "seedlings that died a game", "entropy": "variety of choices (entropy)",
          "mean_return": "training signal (return)"}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def per_update(u: dict) -> dict:
    """One update's numbers, with team wheat split into whole seasons and scenes."""
    row = {k: u.get(k) for k in WATCH}
    for tag, keep in (("open_play_team_wheat", lambda k: k == "open_play"),
                      ("scene_team_wheat", lambda k: k != "open_play")):
        row[tag] = mean([e["team_wheat"] for e in u.get("episodes") or [] if keep(e["kind"])])
    return row


def fmt(v) -> str:
    if v is None:
        return "–"
    return f"{v:.3f}" if abs(v) < 1 else f"{v:.1f}"


class Run:
    """One training run's state, from its checkpoint folder."""

    def __init__(self, root: str, cond: str, seed: int):
        self.cond = cond
        self.dir = os.path.join(root, "checkpoints", f"{cond}-seed{seed}")
        self.t = report_data.training(self.dir) or {"updates": [], "checkpoints": []}
        self.updates = self.t["updates"]
        man0 = os.path.join(self.dir, "update_00000", "manifest.json")
        self.man0 = json.load(open(man0, encoding="utf-8")) if os.path.exists(man0) else None
        tc = (self.man0 or {}).get("train_config") or {}
        self.planned = tc.get("updates")
        self.done = self.updates[-1]["update"] if self.updates else 0
        self.started = self.man0 is not None

    @property
    def finished(self) -> bool:
        return bool(self.planned) and self.done >= self.planned

    def window(self, first: bool, n: int = 10) -> dict:
        us = self.updates[:n] if first else self.updates[-n:]
        rows = [per_update(u) for u in us]
        return {k: mean([r[k] for r in rows]) for k in WATCH}

    def pace(self, n: int = 20) -> float | None:
        """Minutes per update over the last n updates."""
        s = [u["seconds"] for u in self.updates[-n:]]
        return sum(s) / len(s) / 60 if s else None

    def eta(self) -> dt.datetime | None:
        """From the games still to come in the run's practice schedule and the minutes each kind has taken
        (eta.py), or, if the schedule can't be rebuilt, from the pace of the last 20 updates."""
        if not self.planned or not self.updates:
            return None
        from eta import Estimate
        est = Estimate.load(self.dir)
        mins = est.fit(self.updates).minutes(self.done + 1, self.planned) if est else None
        if mins is None:
            p = self.pace()
            mins = p * (self.planned - self.done) if p else None
        if mins is None:
            return None
        last = os.path.getmtime(os.path.join(self.dir, "reward_history.jsonl"))
        return dt.datetime.fromtimestamp(last) + dt.timedelta(minutes=mins)

    def collapsing(self) -> str | None:
        """A warning when whole-season games stop producing: the last three each under 5 wheat, or the last 10
        updates under half of the first 10. In the talents run's first C, the last three whole-season games
        before it was stopped grew 0, 0 and 1 wheat, after 24 to 34."""
        games = [(u["update"], e["team_wheat"]) for u in self.updates for e in u.get("episodes") or []
                 if e["kind"] == "open_play"]
        if len(games) >= 6 and all(w < 5 for _, w in games[-3:]):
            return (f"{self.cond}'s last three whole-season games grew {', '.join(f'{w:g}' for _, w in games[-3:])} "
                    f"wheat (updates {games[-3][0]}–{games[-1][0]}); its first ten grew "
                    f"{min(w for _, w in games[:10]):g}–{max(w for _, w in games[:10]):g}. Its teams may have stopped "
                    "planting, as A's did in the pilot.")
        if len(self.updates) < 30:
            return None
        a, b = self.window(True)["open_play_team_wheat"], self.window(False)["open_play_team_wheat"]
        if a and b is not None and b < 0.5 * a:
            return (f"{self.cond}'s whole-season team wheat fell from {a:.1f} (first 10 updates) to {b:.1f} "
                    f"(last 10): its teams may be planting less, as A's did in the pilot.")
        return None

    def recent(self, n: int) -> str:
        """One line for each of the last n updates: total team wheat of each full-season game, the scenes' mean,
        the mean of all four games, and entropy."""
        lines = [f"  {'':10} {'total team wheat: full seasons':<31} {'scenes':>6} {'all':>5}   entropy"]
        for u in self.updates[-n:]:
            eps = u.get("episodes") or []
            op = [f"{e['team_wheat']:g}" for e in eps if e["kind"] == "open_play"]
            sc = mean([e["team_wheat"] for e in eps if e["kind"] != "open_play"])
            lines.append(f"  update {u['update']:>3} {', '.join(op) or '–':<31} {fmt(sc):>6} {fmt(u.get('team_wheat')):>5}"
                         f"   {fmt(u.get('entropy'))}")
        return "\n".join(lines)

    def summary(self) -> str:
        if not self.started:
            return f"{self.cond}: not started."
        eta = self.eta()
        head = (f"{self.cond}: update {self.done} of {self.planned or '?'}"
                + (f", {self.pace():.1f} min per update lately" if self.pace() else "")
                + (f", done about {eta:%a %d %b %H:%M} (counting the practice games still to come)"
                   if eta and not self.finished else "")
                + (" (finished)" if self.finished else "") + ".")
        if len(self.updates) < 2:
            return head
        f10, l10 = self.window(True), self.window(False)
        lines = [head, f"  {'average a game':36} {'first 10':>9} {'last 10':>9}"]
        for k in WATCH:
            lines.append(f"  {LABELS[k]:36} {fmt(f10[k]):>9} {fmt(l10[k]):>9}")
        return "\n".join(lines)


SMTP_KEYS = ("SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASSWORD", "MAIL_TO", "MAIL_FROM")


def read_env(path: str) -> dict:
    """KEY=VALUE lines of the env file; read again at every send, so SMTP settings can be added while it runs."""
    out = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                v = v.strip().strip('"').strip("'")
                if v:
                    out[k.strip()] = v
    return out


class Sender:
    def __init__(self, args, notes: list | None = None):
        self.a = args
        self.run = None
        self.wandb_ok = not args.no_wandb and logged_in()
        self.notes = notes if notes is not None else []  # [sent, subject, note], kept in the state file

    def every(self) -> int:
        """Updates between progress reports: MAIL_EVERY in .env if set, else --every."""
        v = os.environ.get("MAIL_EVERY") or read_env(self.a.env).get("MAIL_EVERY")
        try:
            return max(1, int(v)) if v else self.a.every
        except ValueError:
            return self.a.every

    def conf(self) -> dict:
        env = read_env(self.a.env)
        return {k: os.environ.get(k) or env.get(k) for k in SMTP_KEYS}

    @property
    def smtp(self) -> bool:
        c = self.conf()
        return all(c[k] for k in ("SMTP_HOST", "SMTP_USER", "SMTP_PASSWORD", "MAIL_TO"))

    def wandb_run(self):
        if self.run is None:
            import wandb
            group = os.path.basename(os.path.abspath(self.a.root).rstrip("/"))
            self.run = wandb.init(
                project=os.environ.get("WANDB_PROJECT", "generousai-pilot"),
                entity=os.environ.get("WANDB_ENTITY") or None, group=group, name=f"{group}: progress mail",
                job_type="alerts", id=run_id(os.path.abspath(self.a.root), "progress-mail"), resume="allow",
                dir=os.path.abspath(self.a.root), settings=wandb.Settings(x_disable_stats=True, console="off",
                                                                          silent=True))
        return self.run

    def send(self, title: str, text: str, warn: bool = False, short: str | None = None) -> list[str]:
        """Send title and text; short, if given, is the alert's text (W&B keeps 1000 characters of it)."""
        how = []
        if self.a.dry_run:
            print(f"--- would send: {title}\n{text}\n" + (f"--- as a W&B alert:\n{short}\n" if short else ""),
                  flush=True)
            return ["dry run"]
        if self.wandb_ok:
            try:
                import wandb
                level = wandb.AlertLevel.WARN if warn else wandb.AlertLevel.INFO
                self.wandb_run().alert(title=title[:64], text=(short or text)[:1000], level=level, wait_duration=0)
                how.append("W&B alert")
            except Exception as e:  # keep going: the next look tries again
                print(f"W&B alert failed: {e}", flush=True)
            try:
                self.note(title, text)
                how.append("W&B table")
            except Exception as e:
                print(f"W&B table failed: {e}", flush=True)
        if self.smtp:
            c = self.conf()
            try:
                msg = EmailMessage()
                msg["Subject"], msg["To"] = title, c["MAIL_TO"]
                msg["From"] = c["MAIL_FROM"] or c["SMTP_USER"]
                msg.set_content(text)
                with smtplib.SMTP(c["SMTP_HOST"], int(c["SMTP_PORT"] or 587), timeout=60) as s:
                    s.starttls()
                    s.login(c["SMTP_USER"], c["SMTP_PASSWORD"])
                    s.send_message(msg)
                how.append("email")
            except Exception as e:
                print(f"email failed: {type(e).__name__}: {e}", flush=True)
        print(f"{time.strftime('%H:%M:%S')} sent ({', '.join(how) or 'nowhere'}): {title}", flush=True)
        return how

    def note(self, title: str, text: str) -> None:
        """Log every note so far as the table progress_notes, newest first, and the latest in the run summary."""
        import wandb
        self.notes.append([dt.datetime.now().strftime("%a %d %b %H:%M"), title, text])
        run = self.wandb_run()
        run.log({"progress_notes": wandb.Table(columns=["sent", "subject", "note"], data=self.notes[::-1])})
        run.summary["latest_note"] = f"{title}\n\n{text}"

    def finish(self):
        if self.run is not None:
            self.run.finish()


def links(args) -> str:
    """The link(s) under each note: give --page-url alone for one link to the page that holds everything."""
    out = []
    if args.page_url:
        out.append(f"Everything on one page (status, charts, every update, report, links): {args.page_url}")
    if args.wandb_url:
        out.append(f"W&B: {args.wandb_url}")
    return "\n".join(out)


def look(args, sender: Sender, sent: dict) -> None:
    root, group = os.path.abspath(args.root), os.path.basename(os.path.abspath(args.root).rstrip("/"))
    runs = {c: Run(root, c, args.seed) for c in CONDITIONS}
    tail = links(args)
    every = sender.every()

    def status(first: str | None = None, recent: int = 0) -> tuple[str, str]:
        """The full text, and the alert's: the agent the note is about first, then the links, then the others."""
        order = sorted(runs, key=lambda c: (c != first, not (runs[c].started and not runs[c].finished)))
        head = runs[order[0]].summary()
        if recent and runs[order[0]].updates:
            head += f"\n\nThe last {min(recent, len(runs[order[0]].updates))} updates:\n" + runs[order[0]].recent(recent)
        rest = "\n\n".join(runs[c].summary() for c in order[1:])
        return f"{head}\n\n{rest}\n\n{tail}", f"{runs[order[0]].summary()}\n\n{tail}"

    def due(key: str) -> bool:
        return key not in sent

    def mark(key: str, how: list[str]) -> None:
        if how:  # sent somewhere (or a dry run): remember it
            sent[key] = {"at": dt.datetime.now().isoformat(timespec="seconds"), "how": how}

    for c, r in runs.items():
        if r.started and due(f"start-{c}-{r.man0.get('created')}"):
            text, short = status(c)
            mark(f"start-{c}-{r.man0.get('created')}",
                 sender.send(f"{group}: {c} started training", text, short=short))
        if r.finished and due(f"finish-{c}-{r.man0.get('created')}"):
            text, short = status(c, recent=min(every, 20))
            mark(f"finish-{c}-{r.man0.get('created')}",
                 sender.send(f"{group}: {c} finished {r.planned} updates", text, short=short))
        if r.started and not r.finished:
            mark_at = r.done - r.done % every
            key = f"progress-{c}-{r.man0.get('created')}-{mark_at}"
            if mark_at > 0 and due(key):
                text, short = status(c, recent=min(every, 20))
                mark(key, sender.send(f"{group}: {c} at update {r.done} of {r.planned}", text, short=short))
        warning = r.collapsing()
        wkey = f"collapse-{c}-{r.man0.get('created') if r.man0 else ''}"
        if warning and due(wkey):
            text, short = status(c, recent=10)
            mark(wkey, sender.send(f"{group}: warning, {c}'s farm is producing less", f"{warning}\n\n{text}",
                                   warn=True, short=f"{warning}\n\n{short}"))

    log = os.path.join(root, "finish.log")
    if os.path.exists(log):
        lines = open(log, encoding="utf-8", errors="ignore").read().splitlines()[-400:]
        for ln in lines:
            m = re.match(r"\[(.{19})\] finish_pilot: (STOPPED: .*|done: .*)", ln)
            if m and due(f"chain-{m.group(1)}"):
                kind = "stopped" if m.group(2).startswith("STOPPED") else "done"
                if sent.get("_since", "") > m.group(1):  # a line from before this mailer started stays quiet
                    sent[f"chain-{m.group(1)}"] = {"at": "before the mailer started, not sent", "how": [], "kind": kind}
                    continue
                text, short = status()
                how = sender.send(f"{group}: the chain {'stopped' if kind == 'stopped' else 'is done'}",
                                  f"{m.group(2)}\n\n{text}", warn=kind == "stopped", short=f"{m.group(2)}\n\n{short}")
                mark(f"chain-{m.group(1)}", how)
                if how:
                    sent[f"chain-{m.group(1)}"]["kind"] = kind


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="pilot/out-talents", help="the pilot output folder")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--every", type=int, default=10,
                   help="a progress report every this many updates of a run (MAIL_EVERY in .env overrides it)")
    p.add_argument("--interval", type=float, default=600, help="seconds between looks (--follow)")
    p.add_argument("--follow", action="store_true", help="keep looking until the chain is done or stops")
    p.add_argument("--dry-run", action="store_true", help="print what is due now; send nothing, remember nothing")
    p.add_argument("--test", action="store_true", help="send one short test message and stop")
    p.add_argument("--note", nargs=2, metavar=("SUBJECT", "TEXT"),
                   help="send one note of your own, with how far each run is, and stop; while no --follow runs, "
                        "or that one's next save drops the note from the W&B table")
    p.add_argument("--no-wandb", action="store_true", help="do not send W&B alerts")
    p.add_argument("--env", default=os.path.join(ROOT, ".env"), help="KEY=VALUE file with the SMTP settings")
    p.add_argument("--page-url", help="link to put in each message: the report page, which holds everything")
    p.add_argument("--wandb-url", help="a second link to put in each message (the W&B report or project)")
    args = p.parse_args(argv)
    if not os.path.isdir(args.root):
        sys.exit(f"{args.root} not found")
    state_path = os.path.join(os.path.abspath(args.root), "logs", "progress_mail.json")
    sent = json.load(open(state_path, encoding="utf-8")) if os.path.exists(state_path) else {}
    sent.setdefault("_since", dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))  # chain lines before now stay quiet
    sender = Sender(args, sent.setdefault("_notes", []) if not args.dry_run else [])
    if not args.dry_run and not sender.wandb_ok and not sender.smtp:
        sys.exit("nothing to send with: not logged in to W&B, and .env has no SMTP settings")
    print(f"sending by: {', '.join(n for n, ok in (('W&B alerts on ' + api_host(), sender.wandb_ok), ('email', sender.smtp)) if ok) or 'dry run'}",
          flush=True)
    def save() -> None:
        if not args.dry_run:
            os.makedirs(os.path.dirname(state_path), exist_ok=True)
            tmp = state_path + ".tmp"
            json.dump(sent, open(tmp, "w", encoding="utf-8"), indent=1)
            os.replace(tmp, state_path)

    try:
        if args.test:
            sender.send("GenerousAI: test message", f"Progress reports for {args.root} will come this way.\n\n"
                        + links(args))
            save()
            return
        if args.note:
            group = os.path.basename(os.path.abspath(args.root).rstrip("/"))
            runs = [Run(os.path.abspath(args.root), c, args.seed) for c in CONDITIONS]
            body = "\n\n".join([args.note[1]] + [r.summary() for r in runs] + [links(args)])
            sender.send(f"{group}: {args.note[0]}", body, short="\n\n".join([args.note[1], links(args)]))
            save()
            return
        while True:
            look(args, sender, sent)
            save()
            done = any(k.startswith("chain-") and v.get("kind") == "done" and v.get("how") for k, v in sent.items()
                       if isinstance(v, dict))
            if not args.follow or args.dry_run or done:
                break
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        sender.finish()


if __name__ == "__main__":
    main()
