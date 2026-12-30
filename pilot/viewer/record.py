"""PILOT ONLY: record the report's videos, screenshots and GIF from the replay viewer, in headless Chromium.

    python pilot/viewer/record.py --root pilot/out          # writes pilot/reports/out/media/
    python pilot/viewer/record.py --root /tmp/pilot-check --out /tmp/media

Needs Playwright (pip install playwright && playwright install chromium) and Pillow, for the GIF. Chromium
draws the 3D scene on the CPU (SwiftShader), so recording never competes with training for the GPU.

For each kind of collaboration moment the games hold (rescue, answered request, deal, help turn), it records
the viewer's tour through the first few of them: <kind>.webm, with the tour's caption saying what happens,
and <kind>.png, a frame at the first moment. It also writes overview.webm and overview.png (a mixed-team
game at 8x), outsider.webm and outsider.png (five A and one gifted C at 8x, or an ordinary C if that team was
not played), field-<case>.png (the farm at the end of a self-play game of each type), and rescue.gif (one
rescue, or the first moment there is, small enough for a README).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile

ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--disable-gpu"]
HERE = os.path.dirname(os.path.abspath(__file__))
KINDS = ("rescue", "request", "deal", "help")
SECONDS_PER_MOMENT = 11  # three turns before, the moment, the turn after, at 2x; then the caption's pause


def games_of(page_path: str) -> list[dict]:
    html = open(page_path, encoding="utf-8").read()
    m = re.search(r'<script type="application/json" id="games-data">(.*?)</script>', html, re.S)
    return json.loads(m.group(1).replace("<\\/", "</"))["games"]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="pilot/out", help="pilot output folder with viewer.html")
    p.add_argument("--out", help="default pilot/reports/<root name>/media")
    p.add_argument("--moments", type=int, default=3, help="moments per tour video")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    args = p.parse_args(argv)
    from playwright.sync_api import sync_playwright

    root = os.path.abspath(args.root)
    page_path = os.path.join(root, "viewer.html")
    if not os.path.exists(page_path):
        sys.exit(f"{page_path} not found: build it with pilot/viewer/replay.py --root {args.root}")
    out = os.path.abspath(args.out or os.path.join(os.path.dirname(HERE), "reports", os.path.basename(root), "media"))
    os.makedirs(out, exist_ok=True)
    games = games_of(page_path)
    counts = {k: sum(1 for g in games for m in g["moments"] if k in m[1]) for k in KINDS}
    print("moments:", ", ".join(f"{n} {k}" for k, n in counts.items()), flush=True)
    base = "file://" + page_path
    size = {"width": args.width, "height": args.height}
    errors: list[str] = []
    tmp = tempfile.mkdtemp(prefix="record-")

    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=ARGS)

        def clip(name: str, query: str, seconds: float, setup=None, shot_at: float | None = None):
            ctx = browser.new_context(viewport=size, record_video_dir=tmp, record_video_size=size)
            page = ctx.new_page()
            page.on("pageerror", lambda e: errors.append(f"{name}: {e}"))
            page.goto(f"{base}?{query}", wait_until="load")
            page.wait_for_timeout(1500)
            if setup:
                setup(page)
            if shot_at is not None:
                page.wait_for_timeout(int(shot_at * 1000))
                page.screenshot(path=os.path.join(out, f"{name}.png"))
                seconds -= shot_at
            page.wait_for_timeout(int(max(0, seconds) * 1000))
            video = page.video.path()
            ctx.close()
            shutil.move(video, os.path.join(out, f"{name}.webm"))
            print(f"wrote {name}.webm ({os.path.getsize(os.path.join(out, name + '.webm')) / 1e6:.1f} MB)", flush=True)

        # 1. a tour video per kind of moment
        for kind in KINDS:
            n = min(args.moments, counts[kind])
            if n:
                clip(kind, f"tour={kind}", n * SECONDS_PER_MOMENT + 1, shot_at=SECONDS_PER_MOMENT * 0.62)
        # 2. a mixed-team game at 8x (moments show as ticks under the scrub bar)
        mixed = next((g for g in games if g["key"].startswith("wild_mixed")), games[0])
        clip("overview", f"game={mixed['key']}",
             40, setup=lambda pg: (pg.select_option("#speed", "8"), pg.keyboard.press("Space")), shot_at=20)
        # 2b. one C among five A, gifted if that team was played
        team = next((g for case in ("wild_A5_C1_gifted", "wild_A5_C1") for g in games if g["case"] == case), None)
        if team:
            clip("outsider", f"game={team['key']}",
                 40, setup=lambda pg: (pg.select_option("#speed", "8"), pg.keyboard.press("Space")), shot_at=20)
        # 3. the farm at the end of one self-play game of each type
        ctx = browser.new_context(viewport=size)
        page = ctx.new_page()
        page.on("pageerror", lambda e: errors.append(f"field: {e}"))
        for case in ("A", "B", "C"):
            g = next((g for g in games if g["key"].startswith(case + "/")), None)
            if g:
                page.goto(f"{base}?game={g['key']}&turn={g['frames'][-1]['t']}", wait_until="load")
                page.wait_for_timeout(2500)
                page.screenshot(path=os.path.join(out, f"field-{case}.png"))
                print(f"wrote field-{case}.png", flush=True)
        # 4. a GIF of one moment for the README: frames every 0.25 s, the field only, 720 px wide
        kind = next((k for k in KINDS if counts[k]), None)
        if kind:
            from PIL import Image

            page.goto(f"{base}?tour={kind}", wait_until="load")
            page.wait_for_timeout(1200)
            frames = []
            for _ in range(int(SECONDS_PER_MOMENT * 4)):
                path = os.path.join(tmp, f"f{len(frames):03d}.png")
                page.screenshot(path=path)
                im = Image.open(path).convert("RGB")
                w, h = im.size
                im = im.resize((720, int(720 * h / w)), Image.LANCZOS)
                frames.append(im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
                page.wait_for_timeout(180)  # plus the screenshot's own time, about 0.25 s a frame
            gif = os.path.join(out, f"{kind}.gif")
            frames[0].save(gif, save_all=True, append_images=frames[1:], duration=250, loop=0, optimize=True)
            print(f"wrote {kind}.gif ({os.path.getsize(gif) / 1e6:.1f} MB, {len(frames)} frames)", flush=True)
        ctx.close()
        browser.close()
    shutil.rmtree(tmp, ignore_errors=True)
    if errors:
        sys.exit("page errors:\n  " + "\n  ".join(errors[:10]))


if __name__ == "__main__":
    main()
