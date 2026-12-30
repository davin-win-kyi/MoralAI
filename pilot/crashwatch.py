"""PILOT ONLY: notice when a pilot job crashes, fails or is stopped, and record it in pilot/CRASHLOG.md.

    python pilot/crashwatch.py status        # each job: running or how it ended, its stage, the last health reading
    python pilot/crashwatch.py check         # record jobs that died without a word, and system crashes
    python pilot/crashwatch.py run --name scripture-build -- farmstudy --framework pilot/framework.toml scripture-build

pilot/run_pilot.py and pilot/finish_pilot.sh use it on every run; `run` watches any other long command, and
keeps its output in <out>/logs/<name>.log as well as printing it.

How a crash is noticed. A watched job keeps a state file, <out>/logs/watch/<job>.json, and rewrites it every
15 seconds (the heartbeat) with its stage, its process and the machine's boot id. Each beat also adds a health
reading (GPU temperature, power, memory, use, clock and its limit reasons; free RAM, swap, load) to
<out>/logs/health.jsonl, so the minutes before a crash stay on disk. Both are written with fsync, so a power cut
keeps them.
  - A stage that exits with an error, or a job stopped by SIGTERM or SIGHUP (kill, closing its tmux session), is
    recorded at once, with the end of its log and the likely cause.
  - A job that dies without a word leaves a state that still says "running": the machine froze, panicked or lost
    power, or the kernel's out-of-memory killer sent SIGKILL. The next check finds it. A new boot id means the
    machine went down; the same boot id with the process gone means it was killed. The record adds what the
    system logs show: how the previous boot ended, any kernel crash dump (pstore), OOM kills, GPU errors.
  - check also records a system crash while no watched job was running, once per boot.
Every record goes into pilot/CRASHLOG.md, newest first, and is committed by itself (only that file, so that the
code version later stages record stays clean; never on main or master; CRASHWATCH_COMMIT=0 turns it off). A
desktop notification pops up and a banner is printed. Pipeline checks (--test-policy) are watched but not logged.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CRASHLOG = os.environ.get("CRASHWATCH_LOG") or os.path.join(HERE, "CRASHLOG.md")  # tests point it elsewhere
MARKER = "<!-- new entries go below this line -->"
BEAT_SECONDS = 15
PSTORE = "/var/lib/systemd/pstore"
GPU_FIELDS = ("temperature.gpu", "power.draw", "memory.used", "memory.total", "utilization.gpu", "clocks.sm",
              "clocks_event_reasons.active", "pstate")
# Lines systemd and logind write only when the machine is shut down or rebooted on purpose.
CLEAN_END = re.compile(r"Journal stopped|Reached target .*(Shutdown|Power-Off|Reboot|Halt|Final Step)"
                       r"|System is (powering down|rebooting)|Power key pressed")
HEADER = f"""# Crash and failure log

Every crash, failure or stop of a pilot job is recorded here, newest first: by `pilot/crashwatch.py` as it
happens, or by hand when it needed a closer look. Each entry says what was running, what the system showed,
what was lost and what to do.

- `python pilot/crashwatch.py status`: what is running now, how far it got, the GPU's last reading.
- `python pilot/crashwatch.py check`: record a job that died without a word. `run_pilot.py` and
  `finish_pilot.sh` run it before they start.
- Health readings every 15 s: `pilot/out/logs/health.jsonl`; job states: `pilot/out/logs/watch/`.

{MARKER}
"""


# --------------------------------------------------------------- small tools

def now() -> dt.datetime:
    return dt.datetime.now().astimezone()


def iso(t: dt.datetime) -> str:
    return t.isoformat(timespec="seconds")


def when(t: dt.datetime | str | None) -> str:
    if t is None:
        return "–"
    t = dt.datetime.fromisoformat(t) if isinstance(t, str) else t
    return t.strftime("%Y-%m-%d %H:%M:%S")


def run_quiet(cmd: list[str], timeout: float = 15) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def boot_id() -> str:
    with open("/proc/sys/kernel/random/boot_id") as fh:
        return fh.read().strip().replace("-", "")


def boot_time() -> dt.datetime:
    with open("/proc/stat") as fh:
        for line in fh:
            if line.startswith("btime"):
                return dt.datetime.fromtimestamp(int(line.split()[1])).astimezone()
    return now()


def proc_start(pid: int) -> str | None:
    """The process's start time in clock ticks since boot: with the pid, it names one process (pids are reused)."""
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def alive(st: dict) -> bool:
    return st.get("boot_id") == boot_id() and proc_start(st["pid"]) == st.get("pid_start")


def gpu_reading() -> dict | None:
    out = run_quiet(["nvidia-smi", "--query-gpu=" + ",".join(GPU_FIELDS), "--format=csv,noheader,nounits"], 10)
    vals = [v.strip() for v in (out.strip().splitlines() or [""])[0].split(",")]
    if len(vals) != len(GPU_FIELDS):
        return None

    def num(v):
        try:
            return float(v)
        except ValueError:
            return None

    return {"temp_c": num(vals[0]), "power_w": num(vals[1]), "mem_used_mb": num(vals[2]), "mem_total_mb": num(vals[3]),
            "util_pct": num(vals[4]), "sm_mhz": num(vals[5]), "clock_limits": vals[6], "pstate": vals[7]}


def mem_reading() -> dict:
    info = {}
    with open("/proc/meminfo") as fh:
        for line in fh:
            k, v = line.split(":", 1)
            info[k] = int(v.split()[0])  # kB
    return {"ram_free_gb": round(info["MemAvailable"] / 1e6, 1), "ram_total_gb": round(info["MemTotal"] / 1e6, 1),
            "swap_used_gb": round((info.get("SwapTotal", 0) - info.get("SwapFree", 0)) / 1e6, 1),
            "load1": round(os.getloadavg()[0], 2)}


def write_json(path: str, data: dict) -> None:
    """Replace the file in one step and push it to disk, so a crash leaves the old or the new version, whole."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    fd = os.open(os.path.dirname(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def append_line(path: str, data: dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(data) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def read_json(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def tail(path: str | None, n: int = 30) -> list[str]:
    """The last n lines of a log; of a progress bar redrawn with \\r, only its last state."""
    if not path or not os.path.exists(path):
        return []
    with open(path, "rb") as fh:
        fh.seek(max(0, os.path.getsize(path) - 256_000))
        text = fh.read().decode("utf-8", errors="replace")
    lines = [ln.rsplit("\r", 1)[-1].rstrip() for ln in text.split("\n")]
    return [re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", ln) for ln in lines if ln.strip()][-n:]


def git(*args: str) -> str:
    return run_quiet(["git", "-C", ROOT, *args]).strip()


def health_text(h: dict | None) -> str | None:
    if not h:
        return None
    g = h.get("gpu") or {}
    parts = []
    if g:
        mem = (f"{g['mem_used_mb'] / 1024:.1f} of {g['mem_total_mb'] / 1024:.1f} GB" if g.get("mem_used_mb") is not None
               and g.get("mem_total_mb") else "memory ?")
        parts.append(f"GPU {g.get('temp_c') or 0:.0f} °C, {g.get('power_w') or 0:.0f} W, {mem}, {g.get('util_pct') or 0:.0f}% busy")
    parts.append(f"RAM {h['ram_free_gb']} of {h['ram_total_gb']} GB free, swap {h['swap_used_gb']} GB used, "
                 f"load {h['load1']}")
    return "; ".join(parts)


def health_trend(out: str, job: str, until: str | None, minutes: int = 5) -> str | None:
    """The highest GPU temperature, power and memory, and the least free RAM, in the minutes before ``until``."""
    if not until:
        return None
    end = dt.datetime.fromisoformat(until)
    rows = []
    for line in tail(os.path.join(out, "logs", "health.jsonl"), 2000):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("job") == job and end - dt.timedelta(minutes=minutes) <= dt.datetime.fromisoformat(r["t"]) <= end:
            rows.append(r)
    if not rows:
        return None
    gpus = [r["gpu"] for r in rows if r.get("gpu")]
    parts = []
    if gpus:
        parts.append(f"GPU up to {max(g.get('temp_c') or 0 for g in gpus):.0f} °C and "
                     f"{max(g.get('power_w') or 0 for g in gpus):.0f} W, memory up to "
                     f"{max(g.get('mem_used_mb') or 0 for g in gpus) / 1024:.1f} GB")
    parts.append(f"free RAM down to {min(r['ram_free_gb'] for r in rows)} GB")
    return f"{', '.join(parts)} ({len(rows)} readings in the last {minutes} minutes)"


def notify(title: str, body: str) -> None:
    """A desktop notification that stays until dismissed; nothing happens where there is no desktop."""
    env = dict(os.environ)
    bus = f"/run/user/{os.getuid()}/bus"
    if "DBUS_SESSION_BUS_ADDRESS" not in env and os.path.exists(bus):
        env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus}"
    try:
        subprocess.run(["notify-send", "-u", "critical", "-a", "GenerousAI pilot", title, body], env=env,
                       capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        pass


# ------------------------------------------------------- what the system saw

def boots() -> list[dict]:
    """journalctl --list-boots: index, id, first and last entry (local time)."""
    out = []
    for line in run_quiet(["journalctl", "--list-boots", "--no-pager"], 30).splitlines():
        m = re.match(r"\s*(-?\d+)\s+([0-9a-f]{32})\s+\w{3} (\S+ \S+) \S+\s*[—–-]+\s*\w{3} (\S+ \S+) \S+", line)
        if m:
            out.append({"index": int(m.group(1)), "id": m.group(2),
                        "first": dt.datetime.fromisoformat(m.group(3)).astimezone(),
                        "last": dt.datetime.fromisoformat(m.group(4)).astimezone()})
    return out


def boot_end(bid: str) -> tuple[str | None, bool | None]:
    """(the boot's last log line, whether it shut down on purpose); (None, None) when the journal can't be read."""
    out = run_quiet(["journalctl", "-b", bid, "-n", "300", "--no-pager", "-o", "short-iso"], 30).strip()
    if not out or "No entries" in out:
        return None, None
    return out.splitlines()[-1], bool(CLEAN_END.search(out))


def crash_dumps(since: dt.datetime, until: dt.datetime) -> list[tuple[str, dt.datetime]]:
    """Kernel crash dumps (pstore) written between ``since`` and ``until``: (folder, time of the dump)."""
    out = []
    for d in sorted(glob.glob(os.path.join(PSTORE, "*"))):
        try:
            times = [os.stat(f).st_mtime for f in glob.glob(os.path.join(d, "*"))]
        except OSError:
            continue
        if times:
            t = dt.datetime.fromtimestamp(min(times)).astimezone()
            if since - dt.timedelta(minutes=10) <= t <= until + dt.timedelta(minutes=10):
                out.append((d, t))
    return out


def panic_lines(folder: str) -> list[str]:
    """The kernel's own account of the crash, when the dump is readable (it usually needs root)."""
    path = os.path.join(folder, "dmesg.txt")
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            lines = fh.read().splitlines()
    except OSError:
        return []
    for i, ln in enumerate(lines):
        if re.search(r"Kernel panic|BUG:|Oops|general protection|watchdog: .*lockup|Hardware Error|RIP:", ln):
            return lines[max(0, i - 3): i + 40]
    return []


def kernel_lines(pattern: str, boot: str | None = None, since: dt.datetime | None = None) -> list[str]:
    cmd = ["journalctl", "-k", "--no-pager", "-o", "short-iso"] + (["-b", boot] if boot else [])
    if since:
        cmd += ["--since", since.strftime("%Y-%m-%d %H:%M:%S")]
    return [ln for ln in run_quiet(cmd, 30).splitlines() if re.search(pattern, ln)][-8:]


OOM = r"Out of memory|oom-kill|Killed process"
GPU_ERR = r"NVRM: Xid|fallen off the bus|NVRM: .*error"


# ------------------------------------------------------------ the entries

def cell(v) -> str:
    return str(v).replace("|", "\\|").replace("\n", " ")


def code(s) -> str | None:
    return f"`{str(s).replace('`', chr(39))}`" if s else None


def entry(title: str, what: str, rows: list[tuple[str, str | None]], todo: str, log: list[str] | None = None,
          extra: list[str] | None = None, boot: str | None = None) -> str:
    md = [f"## {title}", "", f"**What happened.** {what}", "", "| | |", "| --- | --- |"]
    md += [f"| {k} | {cell(v)} |" for k, v in rows if v]
    if extra:
        md += ["", "```text", *[ln.replace("```", "'''") for ln in extra], "```"]
    md += ["", f"**What to do.** {todo}"]
    if log:
        md += ["", "<details><summary>The end of the log</summary>", "", "```text",
               *[ln.replace("```", "'''") for ln in log], "```", "", "</details>"]
    if boot:
        md += ["", f"<!-- boot {boot} -->"]
    return "\n".join(md) + "\n"


def job_rows(st: dict) -> list[tuple[str, str | None]]:
    stage = st.get("stage")
    return [("Job", f"`{st['job']}`, pid {st['pid']} on {st.get('host')}, started {when(st.get('started'))}"),
            ("Command", code(" ".join(shlex.quote(a) for a in st.get("argv") or []))),
            ("Stage", f"`{stage}`, running since {when(st.get('stage_started'))}" if stage else "between stages"),
            ("Stages finished", ", ".join(s["stage"] for s in st.get("stages_done") or []) or None),
            ("Last heartbeat", f"{when(st.get('heartbeat'))} (one every {BEAT_SECONDS} s)"),
            ("Last log line", code(st.get("last_line"))),
            ("Health at the last beat", health_text(st.get("health"))),
            ("Just before", health_trend(st["out"], st["job"], st.get("heartbeat"))),
            ("Code", f"`{st.get('commit')}` on branch `{st.get('branch')}`")]


def at(st: dict) -> str:
    return f"during `{st['stage']}`" if st.get("stage") else "between stages"


RERUN = ("Run the same command again (or `bash pilot/finish_pilot.sh`): finished stages are skipped. A training run "
         "cut off part way starts again from update 0; `--restart-unfinished` keeps the partial run beside it.")


def unclean_end(st: dict) -> dict:
    """A job whose state still says running, but whose process is gone."""
    stage = st.get("stage") or "between stages"
    last = dt.datetime.fromisoformat(st.get("heartbeat") or st["started"])
    rows = job_rows(st)
    extra = None
    if st.get("boot_id") == boot_id():
        ooms = kernel_lines(OOM, since=last - dt.timedelta(minutes=2))
        kind = "killed by the out-of-memory killer" if ooms else "killed"
        what = (f"`{st['job']}` stopped {at(st)} without recording how. "
                + ("The kernel's out-of-memory killer ended it (below)." if ooms else
                   "Something ended it with SIGKILL: the out-of-memory killer, `kill -9`, or its session closing hard."))
        extra = ooms or None
        todo = (("Free memory (close other programs) or lower the batch sizes, then: " if ooms else "") + RERUN)
        bid = None
    else:
        bid = st.get("boot_id")
        line, clean = boot_end(bid)
        up = boot_time()
        dumps = crash_dumps(last, up)
        gpu = kernel_lines(GPU_ERR, boot=bid, since=last - dt.timedelta(hours=1))
        if clean:
            kind = "the machine was shut down or rebooted"
            how = "it shut down or rebooted on purpose"
        elif clean is None:
            kind = "the machine went down"
            how = "unknown (the system log could not be read)"
        else:
            kind = "the machine crashed" if dumps else "the machine went down"
            how = (f"its system log stops with no shutdown, at {line.split()[0] if line else '?'}: "
                   "it froze, crashed or lost power")
        rows += [("How that boot ended", how),
                 ("Kernel crash dump", "; ".join(f"written {when(t)}, `{d}` (read it as root: "
                                                 f"`sudo cat {d}/dmesg.txt`)" for d, t in dumps)
                  or "none (a power cut or a freeze leaves none)"),
                 ("GPU errors in the kernel log", "; ".join(gpu) or "none"),
                 ("The machine came back", when(up))]
        what = (f"The machine went down while `{st['job']}` was {at(st)}." if not clean else
                f"The machine was shut down or rebooted while `{st['job']}` was {at(st)}.")
        extra = [ln for d, _ in dumps for ln in panic_lines(d)] or None
        todo = RERUN + (" To see what crashed, read the crash dump: "
                        f"`sudo grep -a -B5 -A40 -E 'Kernel panic|BUG:|Oops|RIP:' {dumps[0][0]}/dmesg.txt`."
                        if dumps and not extra else "")
    title = f"{when(last)[:16]} · {stage} · {kind}"
    log = tail(st.get("stage_log"), 25)
    return {"title": title, "summary": f"{stage}: {kind} (last sign of life {when(last)[11:]})",
            "markdown": entry(title, what, rows, todo, log, extra, bid)}


def describe_exit(rc: int) -> str:
    if rc < 0:
        return f"signal {signal.Signals(-rc).name}" if -rc in signal.Signals._value2member_map_ else f"signal {-rc}"
    if rc > 128 and rc - 128 in signal.Signals._value2member_map_:
        return f"exit code {rc} (signal {signal.Signals(rc - 128).name})"
    return f"exit code {rc}"


CAUSES = [
    (r"CUDA out of memory|OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED", "the GPU ran out of memory",
     "set gradient_checkpointing = true in the model TOML or close other GPU programs, then: "),
    (r"No space left on device", "the disk is full", "free disk space (`df -h`), then: "),
    (r"NVRM|Xid|illegal memory access|device-side assert|CUDA error|cuDNN error", "a GPU error",
     "check `nvidia-smi` and `journalctl -k | grep -i xid`; if the GPU looks fine, "),
    (r"ConnectionError|ReadTimeout|ConnectTimeout|HTTPError|Temporary failure in name resolution|RemoteDisconnected",
     "a network error", "check the connection, then: "),
    (r"MemoryError|Killed\b", "it ran out of memory", "free memory (close other programs), then: "),
]


def stage_failure(st: dict, rc: int) -> dict:
    stage = st.get("stage") or st["job"]
    log = tail(st.get("stage_log"), 60)
    tb = max((i for i, ln in enumerate(log) if ln.startswith("Traceback")), default=None)
    shown = log[tb:][-45:] if tb is not None else log[-25:]
    text = "\n".join(log)
    cause, fix = next(((c, f) for pat, c, f in CAUSES if re.search(pat, text)), (None, ""))
    extra = None
    if rc in (-9, 137):
        ooms = kernel_lines(OOM, since=dt.datetime.fromisoformat(st.get("stage_started") or st["started"]))
        if ooms:
            cause, fix, extra = "killed by the out-of-memory killer", CAUSES[-1][2], ooms
        else:
            cause = cause or "killed (SIGKILL)"
    errors = [ln for ln in log if re.search(r"^\w*(Error|Exception)\b|Error:", ln)]
    what = (f"`{stage}` stopped with {describe_exit(rc)}" + (f": {cause}." if cause else ".")
            + (f" The error: {code(errors[-1][:300])}." if errors else ""))
    title = f"{when(now())[:16]} · {stage} · failed ({cause or describe_exit(rc)})"
    todo = (f"Read the log below (all of it: `{st.get('stage_log')}`). " + (fix[:1].upper() + fix[1:] if fix else "Fix it, then: ")
            + RERUN[0].lower() + RERUN[1:])
    return {"title": title, "summary": f"{stage} failed: {cause or describe_exit(rc)}",
            "markdown": entry(title, what, job_rows(st), todo, shown, extra)}


def signal_stop(st: dict, signame: str) -> dict:
    stage = st.get("stage") or "between stages"
    why = {"SIGHUP": "its terminal or tmux session closed", "SIGTERM": "`kill`, or the machine shutting down"}
    title = f"{when(now())[:16]} · {stage} · stopped by {signame}"
    what = f"`{st['job']}` got {signame} ({why.get(signame, 'a signal')}) {at(st)} and stopped."
    return {"title": title, "summary": f"{stage}: stopped by {signame}",
            "markdown": entry(title, what, job_rows(st), RERUN, tail(st.get("stage_log"), 15))}


def job_error(st: dict, message: str, tb: list[str] | None = None) -> dict:
    stage = st.get("stage") or "between stages"
    title = f"{when(now())[:16]} · {st['job']} · stopped: {message.splitlines()[0][:80]}"
    what = f"`{st['job']}` stopped {at(st)}: {message.strip()}"
    return {"title": title, "summary": message.splitlines()[0][:120],
            "markdown": entry(title, what, job_rows(st), "Fix what the message says, then: " + RERUN[0].lower()
                              + RERUN[1:], tb or tail(st.get("stage_log"), 15))}


def system_down(b: dict, line: str) -> dict:
    up = boot_time()
    dumps = crash_dumps(b["last"], up)
    extra = [ln for d, _ in dumps for ln in panic_lines(d)] or None
    title = f"{when(b['last'])[:16]} · no pilot job running · {'the machine crashed' if dumps else 'the machine went down'}"
    what = ("The machine went down without shutting down, while no watched pilot job was running. Anything else "
            "that was running then (a download, a job not run through crashwatch) stopped too.")
    rows = [("System log stops at", line.split()[0] if line else "?"), ("The machine came back", when(up)),
            ("Kernel crash dump", "; ".join(f"written {when(t)}, `{d}`" for d, t in dumps) or "none")]
    todo = ("Check that nothing was left half done. " + (f"To see what crashed: `sudo grep -a -B5 -A40 -E "
            f"'Kernel panic|BUG:|Oops|RIP:' {dumps[0][0]}/dmesg.txt`." if dumps and not extra else ""))
    return {"title": title, "summary": "the machine went down (no pilot job was running)",
            "markdown": entry(title, what, rows, todo, None, extra, b["id"])}


# ------------------------------------------------------------ recording

def record(inc: dict, branch: str | None = None, commit: bool = True) -> None:
    """Add the entry to pilot/CRASHLOG.md, commit that file alone, notify, and print a banner."""
    text = open(CRASHLOG, encoding="utf-8").read() if os.path.exists(CRASHLOG) else HEADER
    if MARKER not in text:
        text = text.rstrip() + "\n\n" + MARKER + "\n"
    i = text.index(MARKER) + len(MARKER)
    text = text[:i] + "\n\n" + inc["markdown"].rstrip() + "\n\n" + text[i:].lstrip("\n")
    tmp = CRASHLOG + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text.rstrip() + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, CRASHLOG)
    committed = commit and os.environ.get("CRASHWATCH_COMMIT", "1") != "0" and commit_log(inc["title"], branch)
    bar = "=" * 78
    where = os.path.relpath(CRASHLOG, ROOT) if CRASHLOG.startswith(ROOT + os.sep) else CRASHLOG
    print(f"\n{bar}\nINCIDENT RECORDED: {inc['title']}\n  in {where}"
          + (" (committed)" if committed else " (not committed)") + "; status: python pilot/crashwatch.py status\n"
          + bar, file=sys.stderr, flush=True)
    notify("GenerousAI pilot: " + inc["summary"], f"Recorded in pilot/CRASHLOG.md\n{inc['title']}")


def commit_log(title: str, branch: str | None) -> bool:
    """Commit pilot/CRASHLOG.md by itself, on the branch the job ran on; never on main or master."""
    cur = git("rev-parse", "--abbrev-ref", "HEAD")
    gitdir = git("rev-parse", "--absolute-git-dir")
    busy = any(os.path.exists(os.path.join(gitdir, p)) for p in ("MERGE_HEAD", "rebase-merge", "rebase-apply",
                                                                 "CHERRY_PICK_HEAD", "index.lock"))
    if not cur or cur in ("HEAD", "main", "master") or busy or (branch and cur != branch):
        print(f"crashwatch: pilot/CRASHLOG.md updated but not committed (branch {cur or '?'}"
              + (f", the job ran on {branch}" if branch and branch != cur else "") + ")", file=sys.stderr)
        return False
    rel = os.path.relpath(CRASHLOG, ROOT)
    add = subprocess.run(["git", "-C", ROOT, "add", "--", rel], capture_output=True, text=True)
    done = add.returncode == 0 and subprocess.run(
        ["git", "-C", ROOT, "commit", "-q", "-m", f"Record an incident: {title}", "--", rel],
        capture_output=True, text=True).returncode == 0
    if not done:
        print("crashwatch: pilot/CRASHLOG.md updated but the commit failed; commit it yourself", file=sys.stderr)
    return done


# ---------------------------------------------------------------- watching

class Stopped(BaseException):
    """The watched job got SIGTERM or SIGHUP."""

    def __init__(self, signum: int):
        super().__init__(signal.Signals(signum).name)
        self.signum = signum


class Watch:
    """The state file and heartbeat of one job. ``record`` False (pipeline checks): nothing goes to CRASHLOG.md."""

    def __init__(self, out: str, name: str, record: bool = True, argv: list[str] | None = None):
        self.out = os.path.abspath(out)
        self.name = name
        self.record = record
        self.dir = os.path.join(self.out, "logs", "watch")
        os.makedirs(self.dir, exist_ok=True)
        self.path = os.path.join(self.dir, f"{name}.json")
        self.health = os.path.join(self.out, "logs", "health.jsonl")
        self.lock = threading.Lock()
        self.halt = threading.Event()
        self.thread: threading.Thread | None = None
        pid = os.getpid()
        self.state = {"job": name, "status": "running", "record": record, "out": self.out, "pid": pid,
                      "pid_start": proc_start(pid), "boot_id": boot_id(), "host": socket.gethostname(),
                      "argv": list(argv or sys.argv), "cwd": os.getcwd(), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                      "commit": git("rev-parse", "--short=12", "HEAD"), "started": iso(now()), "heartbeat": None,
                      "stage": None, "stage_log": None, "stage_started": None, "stages_done": [], "last_line": None,
                      "health": None}

    def start(self) -> "Watch":
        check(self.out, quiet=True, system=self.record)  # record an earlier run that died without a word first
        old = read_json(self.path)
        if old and old.get("status") == "running" and alive(old):
            raise SystemExit(f"{self.name} is already running for {self.out} (pid {old['pid']}): "
                             "python pilot/crashwatch.py status")
        self.beat()
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, self._signal)
        self.thread = threading.Thread(target=self._loop, name="crashwatch-heartbeat", daemon=True)
        self.thread.start()
        return self

    def _signal(self, signum, frame):
        raise Stopped(signum)

    def _loop(self) -> None:
        while not self.halt.wait(BEAT_SECONDS):
            try:
                self.beat()
            except Exception as e:  # a missed beat must never stop the job
                print(f"crashwatch: heartbeat failed: {e}", file=sys.stderr)

    def beat(self, status: str | None = None) -> None:
        h = {"gpu": gpu_reading(), **mem_reading()}
        with self.lock:
            t = iso(now())
            self.state.update(heartbeat=t, health=h)
            if status:
                self.state["status"] = status
            last = tail(self.state["stage_log"], 1)
            if last:
                self.state["last_line"] = last[-1][:240]
            write_json(self.path, self.state)
            append_line(self.health, {"t": t, "job": self.name, "stage": self.state["stage"], **h})

    def stage(self, name: str, log: str | None = None) -> None:
        with self.lock:
            self.state.update(stage=name, stage_log=log and os.path.abspath(log), stage_started=iso(now()),
                              last_line=None)
        self.beat()

    def stage_done(self, seconds: float | None = None) -> None:
        with self.lock:
            self.state["stages_done"].append({"stage": self.state["stage"], "ended": iso(now()),
                                              "seconds": None if seconds is None else round(seconds)})
            self.state.update(stage=None, stage_log=None, stage_started=None)
        self.beat()

    def _report(self, inc: dict) -> None:
        if self.record:
            record(inc, branch=self.state.get("branch"))
        else:
            print(f"crashwatch (pipeline check, not logged): {inc['title']}", file=sys.stderr)

    def failed(self, rc: int) -> None:
        """The current stage exited with ``rc``: record it and end the watch."""
        self.beat()
        self._report(stage_failure(dict(self.state), rc))
        self.finish("failed", f"{self.state.get('stage')}: {describe_exit(rc)}")

    def stopped(self, signame: str) -> None:
        self.beat()
        self._report(signal_stop(dict(self.state), signame))
        self.finish("stopped", signame)

    def error(self, message: str, tb: list[str] | None = None) -> None:
        self.beat()
        self._report(job_error(dict(self.state), message, tb))
        self.finish("failed", message.splitlines()[0][:200] if message else None)

    def finish(self, status: str = "finished", why: str | None = None) -> None:
        self.halt.set()
        if self.thread:
            self.thread.join(timeout=BEAT_SECONDS + 15)
        with self.lock:
            self.state.update(ended=iso(now()), why=why)
        self.beat(status)
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_DFL)


def guard(watch: Watch, body) -> None:
    """Run ``body()`` under ``watch``: record how it ends, whatever the way. For run_pilot.py's main."""
    try:
        body()
    except Stopped as e:
        watch.stopped(str(e))
        raise SystemExit(128 + e.signum)
    except KeyboardInterrupt:
        watch.finish("stopped", "Ctrl-C")
        raise
    except SystemExit as e:
        if watch.state["status"] == "running":  # not yet recorded: a refusal such as a missing checkpoint
            if e.code in (0, None):
                watch.finish("finished")
            else:
                watch.error(str(e.code))
        raise
    except BaseException as e:
        watch.error(f"{type(e).__name__}: {e}", traceback.format_exc().splitlines()[-40:])
        raise
    else:
        watch.finish("finished")


# ----------------------------------------------------------------- commands

def check(out: str = os.path.join(ROOT, "pilot", "out"), quiet: bool = False, system: bool = True) -> list[str]:
    """Record every job under ``out`` that died without a word and, with ``system``, a system crash of the previous
    boot while no watched job was running (once per boot)."""
    titles, covered = [], set()
    for path in sorted(glob.glob(os.path.join(os.path.abspath(out), "logs", "watch", "*.json"))):
        st = read_json(path)
        if not st or st.get("status") != "running" or alive(st):
            continue
        inc = unclean_end(st)
        if st.get("record", True):
            record(inc, branch=st.get("branch"))
        st.update(status="crashed", reported=iso(now()), why=inc["title"])
        write_json(path, st)
        covered.add(st.get("boot_id"))
        titles.append(inc["title"])
    prev = next((b for b in boots() if b["index"] == -1), None) if system else None
    logged = open(CRASHLOG, encoding="utf-8").read() if os.path.exists(CRASHLOG) else ""
    if system and prev and prev["id"] not in covered and f"boot {prev['id']}" not in logged:
        line, clean = boot_end(prev["id"])
        if clean is False:
            inc = system_down(prev, line or "")
            record(inc)
            titles.append(inc["title"])
    if not quiet and not titles:
        print("crashwatch: no unrecorded crash")
    return titles


def status(out: str) -> None:
    out = os.path.abspath(out)
    states = [s for s in (read_json(p) for p in sorted(glob.glob(os.path.join(out, "logs", "watch", "*.json")))) if s]
    print(f"{out}   (boot {boot_id()[:8]}, up since {when(boot_time())})")
    if not states:
        print("  no watched job yet")
    for st in sorted(states, key=lambda s: s.get("started") or ""):
        state = st["status"]
        if state == "running" and not alive(st):
            state = "DEAD (not yet recorded: run `python pilot/crashwatch.py check`)"
        beat = st.get("heartbeat")
        age = (now() - dt.datetime.fromisoformat(beat)).total_seconds() if beat else None
        line = f"  {st['job']:<18} {state}"
        if st["status"] == "running":
            line += (f" · stage {st.get('stage') or '(between stages)'} since {when(st.get('stage_started'))[11:]}"
                     f" · last beat {age:.0f} s ago" if age is not None else "")
        else:
            line += f" · ended {when(st.get('ended') or st.get('reported'))}" + (f" · {st['why']}" if st.get("why") else "")
        print(line)
        if st["status"] == "running":
            if st.get("last_line"):
                print(f"  {'':<18} {st['last_line'][:150]}")
            if st.get("health"):
                print(f"  {'':<18} {health_text(st['health'])}")
    if os.path.exists(CRASHLOG):
        heads = [ln[3:] for ln in open(CRASHLOG, encoding="utf-8") if ln.startswith("## ")]
        print(f"pilot/CRASHLOG.md: {len(heads)} incident(s)" + (f"; newest: {heads[0]}" if heads else ""))


def cmd_run(args) -> int:
    """Run one command under a watch, its output both printed and kept in <out>/logs/<name>.log."""
    if not args.command:
        sys.exit("crashwatch run: give the command after --")
    watch = Watch(args.out, args.name, record=not args.no_record, argv=args.command).start()
    log = os.path.abspath(args.log or os.path.join(watch.out, "logs", f"{args.name}.log"))
    watch.stage(args.name, log)
    proc = None
    try:
        with open(log, "ab") as fh:
            fh.write(f"\n$ {shlex.join(args.command)}   [{iso(now())}]\n".encode())
            proc = subprocess.Popen(args.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, PYTHONUNBUFFERED="1"))  # a traceback stays after its lines
            for chunk in iter(lambda: proc.stdout.read1(65536), b""):
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()
                fh.write(chunk)
                fh.flush()
            rc = proc.wait()
    except Stopped as e:
        if proc and proc.poll() is None:
            proc.send_signal(e.signum)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
        watch.stopped(str(e))
        return 128 + e.signum
    except KeyboardInterrupt:
        if proc:
            proc.wait()
        watch.finish("stopped", "Ctrl-C")
        return 130
    except OSError as e:  # the command could not start
        watch.error(f"could not run {args.command[0]}: {e}")
        return 127
    if rc != 0:
        watch.failed(rc)
        return rc if rc > 0 else 128 - rc
    watch.stage_done()
    watch.finish("finished")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("status", "check"):
        s = sub.add_parser(name)
        s.add_argument("--out", default=os.path.join(ROOT, "pilot", "out"), help="the pilot output folder")
    r = sub.add_parser("run", help="run a command under a watch: crashwatch.py run --name NAME -- command ...")
    r.add_argument("--out", default=os.path.join(ROOT, "pilot", "out"))
    r.add_argument("--name", required=True, help="the job's name (its state file and log are named after it)")
    r.add_argument("--log", help="where to keep its output (default <out>/logs/<name>.log)")
    r.add_argument("--no-record", action="store_true", help="watch, but write nothing to pilot/CRASHLOG.md")
    r.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args(argv)
    if args.cmd == "status":
        status(args.out)
    elif args.cmd == "check":
        check(args.out)
    else:
        if args.command and args.command[0] == "--":
            args.command = args.command[1:]
        return cmd_run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
