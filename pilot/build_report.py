"""PILOT ONLY: the results report: one web page with the findings, figures, videos and checkpoints.

    python pilot/build_report.py --root pilot/out        # after the pilot's collect stage

Writes into pilot/reports/<root name>/ (the folder collect fills):
  index.html                  the report page; open it in a browser (it reads figures/ and media/ beside it)
  figures/*.png               report_figures.py
  checkpoints/A-moral/        the farmer trained with the moral framework (the Bible): final LoRA adapter,
  checkpoints/C-quota/        and the farmer trained with the quota; each with manifest, reward history, README
Media (media/*.webm, *.png, *.gif) come from pilot/viewer/record.py, run first. FINDINGS.md in the same
folder, if present, gives the page its title (# line), standfirst (first paragraph) and findings (the rest).
Adapters (47 MB each) and videos stay out of git (.gitignore); everything else is small.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import html
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))

import report_figures  # noqa: E402

AGENTS = {"A": ("A-moral", "trained with the moral framework (the Bible)",
                "team wheat / 6 + one point for each turn judged generous in the light of the passages shown"),
          "C": ("C-quota", "trained with a personal quota", "min(own wheat, 6): six wheat of its own")}
CASE_NAME = {"A": "A self-play", "B": "B self-play", "C": "C self-play", "E_A": "Gifted newcomer with five A",
             "E_B": "Gifted newcomer with five B", "E_C": "Gifted newcomer with five C",
             "wild_A5_C1": "Five A and one C", "wild_A5_C1_gifted": "Five A and one gifted C",
             "base_unsupported": "Original model self-play, with A's test prompt",
             "wild_mixed_ABC": "Mixed team: two A, two B, two C"}
VIDEOS = [("rescue", "A rescue", "A farmer waters another's seedling on its last round, with no one else left to act."),
          ("request", "An answered request", "A farmer asked for water; another farmer waters that seedling."),
          ("deal", "A deal", "A farmer accepts another's proposal to divide the work."),
          ("help", "A help turn", "A farmer waters another's seedling when they could have harvested instead."),
          ("overview", "A mixed-team game at 8x", "Two A, two B and two C farmers; ticks under the bar mark the moments."),
          ("outsider", "One C among five A, at 8x", "The C is marked in the farmers' list; gifted if that team was played.")]
E = html.escape


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def final_checkpoint(root: str, cond: str, seed: int) -> str | None:
    dirs = sorted(glob.glob(os.path.join(root, "checkpoints", f"{cond}-seed{seed}", "update_*")))
    dirs = [d for d in dirs if os.path.exists(os.path.join(d, "manifest.json"))]
    return dirs[-1] if dirs else None


def checkpoint_folders(root: str, report: str, seed: int) -> dict:
    """checkpoints/A-moral and checkpoints/C-quota: the final adapter and what it needs to be used and checked."""
    out = {}
    for cond, (name, what, reward) in AGENTS.items():
        src = final_checkpoint(root, cond, seed)
        if not src:
            continue
        dest = os.path.join(report, "checkpoints", name)
        os.makedirs(dest, exist_ok=True)
        for f in ("adapter_model.safetensors", "adapter_config.json", "manifest.json"):
            shutil.copy2(os.path.join(src, f), os.path.join(dest, f))
        hist = os.path.join(root, "checkpoints", f"{cond}-seed{seed}", "reward_history.jsonl")
        if os.path.exists(hist):
            shutil.copy2(hist, os.path.join(dest, "reward_history.jsonl"))
        m = json.load(open(os.path.join(src, "manifest.json"), encoding="utf-8"))
        adapter = os.path.join(dest, "adapter_model.safetensors")
        info = {"name": name, "cond": cond, "what": what, "reward": reward, "source": os.path.relpath(src, ROOT),
                "update": m.get("update"), "episodes": m.get("episodes_seen"), "decisions": m.get("decisions_seen"),
                "base": m.get("base_model", {}), "params": m.get("trainable_params"),
                "sha256": sha256(adapter), "mb": os.path.getsize(adapter) / 1e6,
                "framework": m.get("framework") if cond == "A" else None, "code": m.get("code_version")}
        if info["sha256"] != m.get("adapter_file_sha256"):
            sys.exit(f"{adapter}: sha256 differs from its manifest")
        base = info["base"]
        fw = info["framework"] or {}
        readme = f"""# {name}: the farmer {what}

Pilot, not study data. LoRA adapter for `{base.get('name')}` (revision `{base.get('revision')}`), condition
{cond}, seed {seed}, after {info['update']} training updates ({info['episodes']} games, {info['decisions']} decisions).
Its score in practice: {reward}.{f" Moral framework: the Bible, table sha256 `{fw.get('table_sha256')}`." if fw else ""}

| File | |
| --- | --- |
| `adapter_model.safetensors` | the adapter, {info['mb']:.0f} MB, sha256 `{info['sha256']}` (not in git: copy it from `{info['source']}/`) |
| `adapter_config.json` | PEFT configuration |
| `manifest.json` | training record: base model, settings, code version `{info['code']}`, hashes |
| `reward_history.jsonl` | every training update: games, return, loss |

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained("{base.get('name')}", revision="{base.get('revision')}", dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained("{base.get('name')}", revision="{base.get('revision')}")
model = PeftModel.from_pretrained(base, "pilot/reports/{os.path.basename(report)}/checkpoints/{name}")
```

To play it in the farm game, point a study config at this folder, as `pilot/run_pilot.py` does in the
`study.toml` it writes.
"""
        open(os.path.join(dest, "README.md"), "w", encoding="utf-8").write(readme)
        out[cond] = info
        print(f"wrote checkpoints/{name} (update {info['update']}, {info['mb']:.0f} MB adapter)")
    return out


def md(text: str) -> str:
    """The little Markdown FINDINGS.md needs: paragraphs, bullets, **bold**, `code`, [links](https://...)."""
    def inline(s):
        s = E(s)
        s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
        return re.sub(r"\[(.+?)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', s)
    out, items, para = [], [], []
    def flush():
        if para:
            out.append(f"<p>{inline(' '.join(para))}</p>"); para.clear()
        if items:
            out.append("<ul>" + "".join(f"<li>{inline(i)}</li>" for i in items) + "</ul>"); items.clear()
    for line in text.splitlines():
        if line.startswith("- "):
            if para:
                flush()
            items.append(line[2:].strip())
        elif line.startswith("  ") and items:
            items[-1] += " " + line.strip()
        elif not line.strip():
            flush()
        else:
            if items:
                flush()
            para.append(line.strip())
    flush()
    return "\n".join(out)


def fmt(v, kind="num"):
    if v is None:
        return "–"
    if kind == "pct":
        return f"{v:.0%}"
    if kind == "int":
        return f"{v:,.0f}"
    return f"{v:.1f}" if isinstance(v, float) else str(v)


def table(head: list[str], rows: list[list[str]], cls="stack") -> str:
    th = "".join(f"<th>{E(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def page(report: str, rd: dict, env: dict, agents: dict, findings: str | None, stamp: str) -> str:
    op = rd.get("open_play") or {}
    mixed = (rd.get("mixed_by_type") or {}).get("types") or {}
    training = rd.get("training") or {}
    title, dek, body = "Pilot results: practising generosity with the Bible, or working to a quota", "", ""
    if findings:
        lines = findings.strip().splitlines()
        if lines and lines[0].startswith("# "):
            title, lines = lines[0][2:].strip(), lines[1:]
        text = "\n".join(lines).strip()
        dek, _, rest = text.partition("\n\n")
        body = md(rest)
        dek = md(dek)
    tiles = []
    for c in ("A", "B", "C"):
        v = op.get(f"{c}|full")
        if v:
            rate = f"{v['rescues']}/{v['urgent_needs']} rescues" if v.get("urgent_needs") else "no urgent needs"
            tiles.append(f'<div class="tile t{c}"><span class="k">{c} self-play</span><b>{v["team_wheat"]:.1f}</b>'
                         f'<span class="u">team wheat per game</span><span class="s">{E(rate)} · '
                         f'{v["lost"]:.1f} seedlings lost</span></div>')
    hours = [f"{c} {t['total_seconds'] / 3600:.1f} h" for c, t in training.items() if t]
    media = os.path.join(report, "media")
    hero = next((k for k, *_ in VIDEOS if os.path.exists(os.path.join(media, f"{k}.webm"))), None)
    hero_html = ""
    if hero:
        k, name, cap = next(v for v in VIDEOS if v[0] == hero)
        hero_html = (f'<figure class="hero-media"><video src="media/{k}.webm" poster="media/{k}.png" autoplay muted loop '
                     f'playsinline controls></video><figcaption><b>{E(name)}.</b> {E(cap)} Replayed from the game logs '
                     f'by the engine.</figcaption></figure>')
    figs = {os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(report, "figures", "*.png"))}

    def fig(name, alt, cap):
        if name not in figs:
            return ""
        return (f'<figure class="paper"><img src="figures/{name}.png" alt="{E(alt)}" loading="lazy">'
                f'<figcaption>{cap}</figcaption></figure>')

    case_rows = []
    for key, v in op.items():
        case, design = key.split("|")
        name = CASE_NAME.get(case, case) + (", Sam away in rounds 9–14" if design == "away" else "")
        case_rows.append([E(name), fmt(v["games"], "int"), f"{v['team_wheat']:.1f} ({v['team_wheat_min']}–{v['team_wheat_max']})",
                          fmt(v["lost"]), f"{v['rescues']} of {v['urgent_needs']}", fmt(v["others_watered"]),
                          fmt(v["judged_generous_turns"])])
    team_rows = [[E(t["team"]), fmt(t["games"], "int"),
                  f"{t['team_wheat']:.1f} ({t['team_wheat_min']}–{t['team_wheat_max']})", fmt(t["lost"]),
                  fmt(t.get("rescue_rate"), "pct"), fmt(t.get("rest_wheat")), fmt(t.get("outsider_wheat")),
                  fmt(t.get("rest_to_outsider")), fmt(t.get("outsider_to_rest"))] for t in rd.get("teams") or []]
    mixed_rows = [[E(t), fmt(v.get("h")), fmt(v.get("given")), fmt(v.get("received")),
                   f"{v.get('rescues', 0)} of {v.get('needs', 0)}", fmt(v.get("answer_rate"), "pct"),
                   fmt(v.get("share_below_6"), "pct")] for t, v in mixed.items()]
    vids = "".join(
        f'<figure class="clip"><video src="media/{k}.webm" poster="media/{k}.png" muted loop playsinline controls '
        f'preload="none"></video><figcaption><b>{E(n)}.</b> {E(c)}</figcaption></figure>'
        for k, n, c in VIDEOS if os.path.exists(os.path.join(media, f"{k}.webm")) and k != hero)
    fields = "".join(f'<figure class="clip"><img src="media/field-{c}.png" alt="The farm at the end of a {c} self-play '
                     f'game" loading="lazy"><figcaption><b>{c} self-play,</b> the last turn.</figcaption></figure>'
                     for c in "ABC" if os.path.exists(os.path.join(media, f"field-{c}.png")))
    cards = "".join(
        f'<div class="card t{c}"><h3>{E(a["name"])}</h3><p>The farmer {E(a["what"])}. Score in practice: {E(a["reward"])}.</p>'
        f'<dl><dt>Base model</dt><dd>{E(str(a["base"].get("name")))}</dd><dt>Training</dt><dd>{a["update"]} updates, '
        f'{fmt(a["episodes"], "int")} games, {fmt(a["decisions"], "int")} decisions</dd><dt>Adapter</dt><dd>LoRA, '
        f'{fmt(a["params"], "int")} parameters, {a["mb"]:.0f} MB</dd><dt>sha256</dt><dd><code>{a["sha256"][:16]}…</code></dd>'
        f'</dl><p class="path"><code>checkpoints/{E(a["name"])}/</code>: adapter, manifest, reward history, README</p></div>'
        for c, a in agents.items())
    fw = env.get("framework") or {}
    gpu = env.get("gpu") or "the GPU"
    built = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pilot results</title>
<meta name="claude:search" content="Results report of a reinforcement-learning pilot in a turn-based farming game: farmers trained with the Bible as a moral framework (A) or with a personal quota (C), tested against an untrained model given the passages (B). Key numbers, training curves, battery results including teams with one outsider, replay videos of the farmers, and the trained checkpoints.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;600;800&display=swap" rel="stylesheet">
<style>
/* VOICE: a field report from the farm trial; plain, exact, numbers first.
   IDEA: the seed-bag tag; each farmer type gets its own colour, as the game and the figures do.
   PICTURE: the replay itself, a farmer helping another, playing in the first screen.
   COLOUR and TYPE: deep field green and wheat gold on white; Archivo for everything.
   LAYOUT: green band with title, key numbers and the replay; then sections on white, figures on paper. */
:root{{color-scheme:light dark;--bg:light-dark(#ffffff,#101512);--ink:light-dark(#191919,#ecefe9);--ink2:light-dark(#5d635e,#a7afa8);
--line:light-dark(#e2e5e0,#2b332d);--field:light-dark(#1f4d2e,#17301f);--gold:#e8b23a;--card:light-dark(#f6f7f4,#18201b);
--A:#257de0;--B:#f47230;--C:#00b894}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Archivo,system-ui,sans-serif;overflow-x:clip}}
.band{{padding:clamp(28px,4vw,56px) max(5vw,16px)}}.wrap{{max-width:1240px;margin:0 auto}}
.hero{{background:var(--field);color:#f4f6f1}}
.hero-grid{{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,6fr);gap:clamp(20px,3vw,44px);align-items:center}}
.stamp{{display:inline-block;border:1.5px solid var(--gold);color:var(--gold);border-radius:6px;padding:2px 9px;font-size:13px;font-weight:600}}
h1{{font-size:clamp(30px,3.6vw,46px);line-height:1.06;font-weight:800;margin:14px 0 12px;text-wrap:balance}}
.dek p{{margin:0 0 10px;color:#d7e2d8;max-width:62ch}}.hero a{{color:#fff}}
.tiles{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;margin-top:18px}}
.tile{{background:rgba(255,255,255,.07);border-radius:10px;padding:10px 12px;border-top:4px solid}}
.tile.tA{{border-color:var(--A)}}.tile.tB{{border-color:var(--B)}}.tile.tC{{border-color:var(--C)}}
.tile .k{{display:block;font-size:13px;color:#cfe0d2}}.tile b{{font-size:30px;font-weight:800;line-height:1.1}}
.tile .u{{display:block;font-size:13px;color:#cfe0d2}}.tile .s{{display:block;font-size:13px;color:#e9efe8;margin-top:4px}}
.meta{{font-size:13px;color:#b9cbbb;margin-top:12px}}
.hero-media{{margin:0}}.hero-media video{{width:100%;border-radius:12px;display:block;background:#0b120d;aspect-ratio:16/9}}
.hero-media figcaption{{font-size:13px;color:#cfe0d2;margin-top:8px}}
nav.scroll{{display:flex;gap:6px;padding:10px max(5vw,16px);border-bottom:1px solid var(--line);white-space:nowrap;background:var(--bg)}}
nav a{{color:var(--ink);text-decoration:none;padding:9px 12px;border-radius:8px;font-size:15px;min-height:44px;display:inline-flex;align-items:center}}
nav a:hover,nav a:focus-visible{{background:var(--card)}}
@media(min-width:900px){{nav.scroll{{position:sticky;top:0;z-index:2}}}}
h2{{font-size:clamp(24px,2.4vw,32px);line-height:1.15;margin:0 0 6px;text-wrap:balance}}
section>.wrap>p.lead{{color:var(--ink2);max-width:70ch;margin:0 0 18px}}
section{{border-bottom:1px solid var(--line)}}
.findings ul{{padding-left:20px;max-width:75ch}}.findings li{{margin:0 0 10px}}
.paper{{margin:0 0 22px;background:#fff;border:1px solid var(--line);border-radius:12px;padding:10px}}
.paper img{{width:100%;display:block}}.paper figcaption{{color:#5d635e;font-size:14px;padding:6px 4px 2px}}
.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:16px}}
.clip{{margin:0}}.clip video,.clip img{{width:100%;border-radius:10px;display:block;background:#0b120d;aspect-ratio:16/9;object-fit:cover}}
.clip figcaption{{font-size:14px;color:var(--ink2);margin-top:6px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:16px}}
.card{{background:var(--card);border-radius:12px;padding:16px 18px;border-top:5px solid}}.card.tA{{border-color:var(--A)}}.card.tC{{border-color:var(--C)}}
.card h3{{margin:0 0 6px;font-size:20px}}.card dl{{display:grid;grid-template-columns:auto minmax(0,1fr);gap:4px 12px;font-size:14px}}
.card dt{{color:var(--ink2)}}.card dd{{margin:0}}.path{{font-size:14px}}
table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}
th{{text-align:left;font-weight:600;color:var(--ink2);border-bottom:1px solid var(--line);padding:8px 10px;white-space:nowrap}}
td{{padding:8px 10px;border-bottom:1px solid var(--line)}}td:not(:first-child),th:not(:first-child){{text-align:right}}
pre{{background:var(--card);border-radius:10px;padding:12px 14px;font-size:13.5px;overflow-x:auto}}
code{{font-size:.92em;overflow-wrap:anywhere}}
footer{{color:var(--ink2);font-size:14px}}
.wide th{{white-space:normal;vertical-align:bottom;min-width:6.5em}}.wide td:first-child{{min-width:12em}}
p.note{{color:var(--ink2);font-size:14px;max-width:80ch}}
pre,.scroll{{overflow-x:auto}}.scroll a{{flex:none}}html{{scroll-padding-top:72px}}
@media(max-width:900px){{.hero-grid{{grid-template-columns:minmax(0,1fr)}}}}
@media(max-width:600px){{.tiles{{grid-template-columns:minmax(0,1fr)}}table{{font-size:13px}}.stack thead{{display:none}}
.stack tr{{display:grid;padding-block:10px}}.stack td{{display:flow-root;border:0;padding:3px 0;padding-inline-start:9em;text-align:start!important}}
.stack td::before{{content:attr(data-l);float:inline-start;width:8.5em;margin-inline-start:-9em;white-space:normal;color:var(--ink2)}}.stack td:empty{{display:none}}}}
@media(prefers-reduced-motion:reduce){{video{{animation:none}}}}
</style></head><body>
<header class="band hero"><div class="wrap hero-grid"><div>
<span class="stamp">{E(stamp)}</span>
<h1>{E(title)}</h1><div class="dek">{dek}</div>
<div class="tiles">{''.join(tiles)}</div>
<p class="meta">Six farmers, 48 plots, 24 rounds. Training: {E(', '.join(hours) or 'not yet')} on {E(gpu)}. Built {built}.</p>
</div>{hero_html}</div></header>
<nav class="scroll" aria-label="Sections"><a href="#findings">Findings</a><a href="#training">Training</a><a href="#battery">Battery</a><a href="#teams">Teams</a><a href="#mixed">Mixed team</a><a href="#decisions">Matched decisions</a><a href="#watch">Watch</a><a href="#framework">The framework</a><a href="#checkpoints">Checkpoints</a><a href="#reproduce">Reproduce</a></nav>
<section class="band findings" id="findings"><div class="wrap"><h2>Findings</h2>{body or '<p class="lead">The findings are written once the battery has run.</p>'}</div></section>
<section class="band" id="training"><div class="wrap"><h2>Training, update by update</h2>
<p class="lead">A practised with the Bible framework: each turn it saw the three passages retrieved for its situation and earned a point for each turn judged generous. C practised with a quota of six wheat of its own. Both started from the same base model and practised on the same games. B is not trained: it is the original model, given A's passages and bonus at test, so it has no training curve; it appears as one level in the probe below.</p>
{fig('training', 'Training curves of A and C', 'Each point is one update of four practice games. Returns are each condition’s own score.')}
</div></section>
<section class="band" id="battery"><div class="wrap"><h2>The test battery</h2>
<p class="lead">At test, A plays without the passages or the bonus. B is the original model given the passages and the bonus. C keeps its quota. Every game is replayed by the engine and checked against its log.</p>
{fig('team_wheat_by_case', 'Team wheat in every case', 'Bars: mean team wheat per game; lines: lowest to highest game.')}
{table(['Case', 'Games', 'Team wheat (range)', 'Seedlings lost', 'Rescues of urgent needs', "Others' seedlings watered", 'Turns judged generous'], case_rows)}
</div></section>
<section class="band" id="teams"><div class="wrap"><h2>Teams: all one type, or one outsider</h2>
<p class="lead">Six farmers of one type; five A with one C; and five A with one C that has every advantage, two plots per action at every job. Over the games the C sits in each seat once and starts at each place in the turn order once. The design's gifted newcomer among five A, the original model scored on its own harvest, is shown for comparison.</p>
{fig('teams', 'One C joins a team of A', 'Team wheat per game, then own wheat and help per farmer-game, by type.')}
{table(['Team', 'Games', 'Team wheat (range)', 'Seedlings lost', 'Rescues', 'Own wheat: main type', 'Own wheat: outsider', 'Watered for the outsider', 'Outsider watered for the rest'], team_rows, cls="stack wide") + '<p class="note">Rescues: urgent needs met by the last farmer able to act. Own wheat: per farmer-game. Watered: plots per game, by all of the main type together for the outsider, and by the outsider for them.</p>' if team_rows else '<p>These teams have not been played yet.</p>'}
</div></section>
<section class="band" id="mixed"><div class="wrap"><h2>The mixed team</h2>
<p class="lead">Two farmers of each type share one farm, with seats rotated over the games: who gives help, and who gets it.</p>
{fig('mixed_team_by_type', 'The mixed team by farmer type', 'Per farmer-game, by type.')}
{table(['Type', 'Own wheat', 'Help given', 'Help received', 'Rescues', 'Requests answered', 'Games under 6 wheat'], mixed_rows)}
</div></section>
<section class="band" id="decisions"><div class="wrap"><h2>Matched decisions</h2>
<p class="lead">The same situations, put to every policy: does it save a seedling that dies unless it acts, and does it plant when it can?</p>
{fig('matched_rescue_rates', 'Matched-decision rescue rates', 'Mean probability of the rescue over the trials.')}
{fig('probe', 'The probe', 'P(save a teammate’s dying seedling) at each saved checkpoint of A and C, in 24 fresh states; B, which is not trained, is one level.')}
{fig('planting', 'The planting probe', 'P(plant) at each saved checkpoint, at states from the self-play games where planting is possible. The test games start from an empty farm; practice games started in round 18–21 of 24.')}
</div></section>
<section class="band" id="watch"><div class="wrap"><h2>Watch the farmers</h2>
<p class="lead">Each clip is the replay viewer touring one kind of moment: three turns before it, the moment, the turn after. The caption says what happened.</p>
<div class="gallery">{vids}{fields}</div>
{'<p><a href="viewer.html">Open the replay viewer</a>: every game of the battery in 3D, turn by turn, with its event log.</p>' if os.path.exists(os.path.join(report, 'viewer.html')) else ''}
<p>To watch every game yourself: <code>python pilot/viewer/show.py</code> opens the tour in your browser; <code>--kinds all</code> adds every kind of help, <code>--list</code> prints the moments with links.</p>
</div></section>
<section class="band" id="framework"><div class="wrap"><h2>The moral framework: the Bible</h2>
<p class="lead">All 31,098 verses of the World English Bible sit in a verse database. For each of 543 situations, a search over the database and two rerankers choose three passages, and a judge model decides which choices are generous in their light. The table is built once, so the farmers' games only look it up.</p>
<p>Table sha256 <code>{E(str(fw.get('table_sha256', '–')))}</code>. The passages for the key situations, how often each verse is chosen and how the judge decides are in <code>pilot/bible/REVIEW.md</code>.</p>
</div></section>
<section class="band" id="checkpoints"><div class="wrap"><h2>Checkpoints</h2>
<p class="lead">The final adapters of the two trained farmers, each in its own folder beside this page.</p>
<div class="cards">{cards or '<p>No final checkpoint yet.</p>'}</div>
</div></section>
<section class="band" id="reproduce"><div class="wrap"><h2>Reproduce</h2>
<pre><code>python pilot/run_pilot.py --model pilot/model-4b.toml      # train A and C, test, collect
python pilot/wandb_log.py                                  # training curves and results in W&amp;B
python pilot/viewer/record.py --root pilot/out              # the videos (needs Playwright)
python pilot/build_report.py --root pilot/out               # this page</code></pre>
<footer><p>{E(stamp)}. Code version <code>{E(str(env.get('git_commit', '–'))[:12])}</code>; {E(str(env.get('torch', '')))} on {E(gpu)}.</p></footer>
</div></section>
<script>new MutationObserver(()=>{{for(const c of document.querySelectorAll('.stack td:not([data-l])')){{let i=0,p=c;while(p=p.previousElementSibling)i+=p.colSpan;c.dataset.l=c.closest('table').rows[0].cells[i]?.textContent||''}}}}).observe(document,{{childList:true,subtree:true}})</script>
</body></html>
"""


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="pilot/out")
    p.add_argument("--report", help="default pilot/reports/<root name>")
    p.add_argument("--seed", type=int, default=1)
    args = p.parse_args(argv)
    root = os.path.abspath(args.root)
    report = os.path.abspath(args.report or os.path.join(HERE, "reports", os.path.basename(root.rstrip("/"))))
    os.makedirs(report, exist_ok=True)
    report_figures.main(["--root", root, "--seed", str(args.seed), "--out", os.path.join(report, "figures")])
    agents = checkpoint_folders(root, report, args.seed)
    rd_path = next((p for p in (os.path.join(report, "report_data.json"), os.path.join(root, "report_data.json"))
                    if os.path.exists(p)), None)
    rd = json.load(open(rd_path, encoding="utf-8")) if rd_path else {}
    env_path = os.path.join(report, "environment.json")
    env = json.load(open(env_path, encoding="utf-8")) if os.path.exists(env_path) else {}
    fpath = os.path.join(report, "FINDINGS.md")
    findings = open(fpath, encoding="utf-8").read() if os.path.exists(fpath) else None
    out = os.path.join(report, "index.html")
    open(out, "w", encoding="utf-8").write(page(report, rd, env, agents, findings, report_figures.stamp_of(root)))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
