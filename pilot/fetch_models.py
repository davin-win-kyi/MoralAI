"""PILOT ONLY: download every pinned model the pilot needs, before any GPU work, resuming partial downloads.

    python pilot/fetch_models.py                                          # the 4B farmer and the Bible framework's models
    python pilot/fetch_models.py --model pilot/model.toml --framework ""  # the 0.5B farmer only

A download stopped by a crash or Ctrl-C leaves its partial file in the Hugging Face cache, but huggingface_hub
(2.x) starts every file afresh in a new process. This script continues each partial file from where it stopped,
less its last 64 MB (a crash can leave the end of a file unwritten), checks the whole file against the sha256 the
Hub lists for it, and only then moves it into the cache. snapshot_download then fetches the rest and links the
snapshot. A model that is already complete takes a second. It uses plain HTTP (HF_HUB_DISABLE_XET=1) unless you
set that variable yourself, because on the 4080 PC the Xet transfer stalled.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import hashlib
import os
import sys
import time
import tomllib

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")  # timestamped lines instead: readable in a log file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAIL_DISCARD = 64 << 20   # bytes dropped from the end of a partial file before continuing it
ACTIVE_SECONDS = 120      # a partial file written to this recently may belong to a running download: leave it
REPORT_SECONDS = 30


def stamp(msg: str) -> None:
    print(f"[{dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def pinned(model_toml: str | None, framework_toml: str | None) -> list[tuple[str, str]]:
    """(repo id, revision) of every model the configs name, in order, without repeats."""
    out = []
    if model_toml:
        with open(os.path.join(ROOT, model_toml), "rb") as fh:
            b = tomllib.load(fh)["base"]
        out.append((b["name"], b["revision"]))
    if framework_toml:
        with open(os.path.join(ROOT, framework_toml), "rb") as fh:
            b = tomllib.load(fh)["build"]
        out.append((b["embedder"], b["embedder_revision"]))
        out += [(r["name"], r["revision"]) for r in b["rerankers"]]
        out.append((b["judge"], b["judge_revision"]))
    return list(dict.fromkeys(out))


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def continue_partial(repo: str, rev: str, filename: str, sha: str, size: int, blobs: str) -> bool:
    """Finish the largest partial file of this blob, if there is one; True when the blob is now in the cache."""
    import httpx
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    parts = [p for p in glob.glob(os.path.join(blobs, sha + ".*incomplete")) if os.path.getsize(p) > TAIL_DISCARD]
    parts = [p for p in parts if time.time() - os.path.getmtime(p) > ACTIVE_SECONDS]
    if not parts:
        return False
    part = max(parts, key=os.path.getsize)
    have = min(os.path.getsize(part), size) - TAIL_DISCARD
    with open(part, "r+b") as fh:
        fh.truncate(have)
    stamp(f"{repo} {filename}: continuing a partial download at {have / 1e9:.2f} of {size / 1e9:.2f} GB")
    headers = build_hf_headers()
    headers["Range"] = f"bytes={have}-"
    t0 = last = time.time()
    done = have
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(60, connect=30)) as client:
        with client.stream("GET", hf_hub_url(repo, filename, revision=rev), headers=headers) as r:
            if r.status_code == 200:      # the server ignored the range: start the file again
                done = 0
            elif r.status_code != 206:
                r.raise_for_status()
            with open(part, "r+b") as fh:
                fh.seek(done)
                fh.truncate(done)
                for chunk in r.iter_bytes(4 << 20):
                    fh.write(chunk)
                    done += len(chunk)
                    if time.time() - last >= REPORT_SECONDS:
                        rate = (done - have) / max(time.time() - t0, 1e-9)
                        stamp(f"{repo} {filename}: {done / 1e9:.2f}/{size / 1e9:.2f} GB, {rate / 1e6:.1f} MB/s, "
                              f"about {(size - done) / max(rate, 1) / 60:.0f} min left")
                        last = time.time()
                fh.flush()
                os.fsync(fh.fileno())
    if done != size:
        stamp(f"{repo} {filename}: got {done} of {size} bytes; it will be downloaded whole")
        os.remove(part)
        return False
    got = sha256_of(part)
    if got != sha:
        stamp(f"{repo} {filename}: sha256 {got[:12]} is not the Hub's {sha[:12]}; it will be downloaded whole")
        os.remove(part)
        return False
    os.replace(part, os.path.join(blobs, sha))
    stamp(f"{repo} {filename}: complete, sha256 checked")
    return True


def fetch(repo: str, rev: str) -> None:
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.constants import HF_HUB_CACHE

    folder = os.path.join(HF_HUB_CACHE, "models--" + repo.replace("/", "--"))
    blobs = os.path.join(folder, "blobs")
    info = HfApi().model_info(repo, revision=rev, files_metadata=True)
    lfs = [(s.rfilename, s.lfs.sha256, s.lfs.size) for s in info.siblings if s.lfs]
    os.makedirs(blobs, exist_ok=True)
    # Blobs may sit in this model's folder or in the hub's shared store; snapshot_download knows where.
    for filename, sha, size in lfs:
        if not os.path.exists(os.path.join(blobs, sha)):
            continue_partial(repo, rev, filename, sha, size, blobs)
    t0 = time.time()
    path = snapshot_download(repo, revision=rev, max_workers=8)
    missing = [f for f, _, _ in lfs if not os.path.exists(os.path.join(path, f))]
    if missing:
        sys.exit(f"{repo}: still missing after the download: {missing}")
    for f, sha, _ in lfs:  # partial files left by earlier processes, now that the blob is whole
        for p in glob.glob(os.path.join(blobs, sha + ".*incomplete")):
            if time.time() - os.path.getmtime(p) > ACTIVE_SECONDS:
                os.remove(p)
    gb = sum(size for _, _, size in lfs) / 1e9
    stamp(f"{repo} @ {rev[:12]}: complete, {len(lfs)} large files, {gb:.1f} GB ({time.time() - t0:.0f} s)")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="pilot/model-4b.toml", help='farmer model TOML; "" for none')
    p.add_argument("--framework", default="pilot/framework.toml", help='framework TOML (its build models); "" for none')
    args = p.parse_args(argv)
    models = pinned(args.model or None, args.framework or None)
    stamp(f"{len(models)} models: " + ", ".join(r for r, _ in models))
    for repo, rev in models:
        fetch(repo, rev)
    stamp("all models are in the cache")


if __name__ == "__main__":
    main()
