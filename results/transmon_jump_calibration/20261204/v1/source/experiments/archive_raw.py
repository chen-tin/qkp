"""Archive raw E9-E15 evidence (gitignored caches, logs, checkpoints) with a hash manifest.

The 2026-11-28 audit found that no raw cache from the 2026-11-15/16 E9-E15 runs
survived: results/cache/ and results/**/*.log are gitignored and were never
archived from the GPU host. This copies them to a durable destination as an
immutable snapshot and verifies every copied file against its SHA-256.

    python -m experiments.archive_raw --dest /path/to/archive [--label E12]

Writes <dest>/<UTC timestamp>[_<label>]/ containing the copied trees and
MANIFEST.json (git commit, host, per-file size and sha256). Existing snapshots
are never modified. Exit status is non-zero if any copied file fails verification.
"""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("results/cache", "results/logs", "checkpoints")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True,
                               text=True, check=True).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def archive(dest, label=None, sources=SOURCES, root=ROOT):
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    snap = Path(dest) / (stamp + (f"_{label}" if label else ""))
    if snap.exists():
        raise FileExistsError(f"{snap} already exists; snapshots are immutable")
    files = []
    for rel in sources:
        src = Path(root) / rel
        if not src.exists():
            continue
        for p in sorted(src.rglob("*")):
            if not p.is_file() or p.name.endswith((".lock", ".tmp")) or "__pycache__" in p.parts:
                continue
            r = p.relative_to(root)
            out = snap / r
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out)
            digest = sha256(p)
            files.append(dict(path=str(r), bytes=p.stat().st_size, sha256=digest,
                              verified=sha256(out) == digest))
    manifest = dict(created_utc=stamp, label=label, git=git_commit(), host=platform.node(),
                    sources=list(sources), n_files=len(files),
                    total_bytes=sum(f["bytes"] for f in files),
                    all_verified=all(f["verified"] for f in files), files=files)
    snap.mkdir(parents=True, exist_ok=True)
    (snap / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    return snap, manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dest", required=True, help="durable archive directory (mounted disk or synced dir)")
    ap.add_argument("--label", default=None)
    args = ap.parse_args(argv)
    snap, m = archive(args.dest, args.label)
    print(f"archived {m['n_files']} files, {m['total_bytes']} bytes -> {snap} "
          f"(verified: {m['all_verified']})")
    return 0 if m["all_verified"] else 1


if __name__ == "__main__":
    sys.exit(main())
