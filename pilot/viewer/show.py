"""PILOT ONLY: open the 3D viewer on the farmers' collaboration moments, in the browser.

    python pilot/viewer/show.py                       # a tour: rescues, answered requests, deals, help turns
    python pilot/viewer/show.py --kinds rescue        # one kind; or all (adds turns judged generous, other help)
    python pilot/viewer/show.py --list                # print every moment with a link to it, then exit
    python pilot/viewer/show.py --live                # while the battery runs: games appear as they finish
    python pilot/viewer/show.py --root /tmp/pilot-check --port 8766 --no-browser

A moment is a turn in which one farmer helps another: a rescue (a seedling saved on its last round, with no
one else left to act, as metrics.help_measures counts it), an answered request (a farmer waters the seedling
another farmer asked about), an accepted deal (a proposal to divide the work), a help turn (watering another
farmer's seedling while ripe wheat waits), a turn judged generous under the Bible framework, or other watering
of another farmer's seedling.

The page is <root>/viewer.html, built from the game logs by replay.py with the same checks. This command serves
it at http://127.0.0.1:<port>/ and opens the browser there; the tour plays each moment from three turns before
it to the turn after, then moves on. Over SSH or VS Code Remote, forward the port and open the printed
address. Ctrl-C stops the server.
"""

from __future__ import annotations

import argparse
import http.server
import json
import os
import sys
import threading
import time
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import replay  # noqa: E402

TOUR_DEFAULT = ("rescue", "request", "deal", "help")


def kinds_of(text: str) -> list[str]:
    if text == "all":
        return list(replay.MOMENT_KINDS)
    kinds = [k.strip() for k in text.split(",") if k.strip()]
    bad = [k for k in kinds if k not in replay.MOMENT_KINDS]
    if bad or not kinds:
        sys.exit(f"--kinds: unknown {', '.join(bad) or 'empty'}; use {', '.join(replay.MOMENT_KINDS)} or all")
    return kinds


def signature(root: str) -> tuple:
    """Changes when a game log is added or grows (a finished game writes its whole log at once)."""
    return tuple((p, os.path.getsize(p)) for _, p in replay.find_logs(root, None))


def build(root: str, table: str | None) -> dict:
    data = replay.build(replay.find_logs(root, None), os.path.join(root, "viewer.html"),
                        f"Farm replays: {os.path.basename(os.path.normpath(root))}", table, quiet=True)
    with open(os.path.join(root, "live.json"), "w", encoding="utf-8") as fh:
        json.dump({"built": data["built"], "games": len(data["games"])}, fh)
    return data


def moments(data: dict, kinds: list[str]) -> list[tuple[str, dict, list]]:
    out = []
    for g in data["games"]:
        for m in g["moments"]:
            kind = next((k for k in m[1] if k in kinds), None)
            if kind:
                out.append((kind, g, m))
    return sorted(out, key=lambda t: kinds.index(t[0]))  # stable: games keep the page's order


def link(base: str, g: dict, m: list) -> str:
    turn = g["frames"][max(0, m[0] - 4)]["t"] if m[0] > 3 else None  # start a few turns before the moment
    return f"{base}?game={g['key']}" + (f"&turn={turn}" if turn is not None else "")


def serve(root: str, port: int) -> tuple[http.server.ThreadingHTTPServer, int]:
    """Serve viewer.html and live.json from root, and nothing else, on 127.0.0.1."""
    files = {"/viewer.html": "viewer.html", "/live.json": "live.json"}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path == "/":
                self.send_response(302)
                self.send_header("Location", "/viewer.html")
                self.end_headers()
                return
            name = files.get(path)
            if not name or not os.path.exists(os.path.join(root, name)):
                self.send_error(404)
                return
            with open(os.path.join(root, name), "rb") as fh:
                body = fh.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8" if name.endswith(".html") else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):  # quiet
            pass

    for p in range(port, port + 20):
        try:
            return http.server.ThreadingHTTPServer(("127.0.0.1", p), Handler), p
        except OSError:
            continue
    sys.exit(f"no free port in {port}-{port + 19}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="pilot/out", help="a pilot output folder (its runs/eval holds the game logs)")
    p.add_argument("--kinds", default=",".join(TOUR_DEFAULT),
                   help=f"comma-separated moments to show: {', '.join(replay.MOMENT_KINDS)}, or all")
    p.add_argument("--list", action="store_true", help="print the moments with links and exit")
    p.add_argument("--live", action="store_true", help="rebuild as games finish; the open page offers them")
    p.add_argument("--interval", type=float, default=20, help="seconds between checks for new games (--live)")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="only print the address")
    p.add_argument("--table", help="scripture table for verse texts (default: the one the logs name)")
    args = p.parse_args(argv)
    root = os.path.abspath(args.root)
    kinds = kinds_of(args.kinds)
    if not os.path.isdir(os.path.join(root, "runs", "eval")):
        sys.exit(f"{root}/runs/eval not found: no evaluation games yet (they come after training)")
    try:
        data = build(root, args.table)
    except SystemExit as e:  # no finished game yet
        if not args.live:
            raise
        print(f"{e}; waiting for the first game to finish ...", flush=True)
        while True:
            time.sleep(args.interval)
            try:
                data = build(root, args.table)
                break
            except SystemExit:
                continue
    found = moments(data, kinds)
    counts = {k: sum(1 for x in found if x[0] == k) for k in kinds}
    print(f"{len(data['games'])} games, replayed and checked; moments: "
          + ", ".join(f"{n} {k}" for k, n in counts.items()), flush=True)

    if args.list:
        base = "file://" + os.path.join(root, "viewer.html")
        for kind, g, m in found:
            print(f"\n{kind:8} {g['group']} · {g['key']} · round {g['frames'][m[0] - 1]['r']}\n         {m[2]}\n"
                  f"         {link(base, g, m)}")
        return

    server, port = serve(root, args.port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{port}/viewer.html?tour={','.join(kinds)}" + ("&live=1" if args.live else "")
    print(f"serving {root}/viewer.html\nopen {url}", flush=True)
    if not found:
        print(f"no {'/'.join(kinds)} moments yet: the page opens on the first game", flush=True)
    if not args.no_browser and not webbrowser.open(url):
        print("(no browser found here: open the address above, forwarding the port if this is a remote machine)")
    try:
        last = signature(root)
        while True:
            time.sleep(args.interval if args.live else 3600)
            if not args.live:
                continue
            now = signature(root)
            if now != last:
                last = now
                try:
                    data = build(root, args.table)
                    print(f"{time.strftime('%H:%M:%S')} rebuilt: {len(data['games'])} games", flush=True)
                except (replay.ReplayError, SystemExit) as e:
                    print(f"{time.strftime('%H:%M:%S')} not rebuilt: {e}", flush=True)
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
