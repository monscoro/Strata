#!/usr/bin/env python3
"""Run the replication fixed in README.md: the same four arms on a second dataset.

Usage:
  REPL_SET=v1  python docs/bench-results/2026-11-29-q4u32w-replication/run-repl.py
  REPL_SET=t2  python docs/bench-results/2026-11-29-q4u32w-replication/run-repl.py
  REPL_ONLY=q4u32w-c REPL_SET=v1 python .../run-repl.py    # resume one arm
  REPL_FORCE=1 python .../run-repl.py                       # overwrite existing TSVs
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
QQ = ROOT / "terminal" / "tools" / "quant_quality.py"
CFG = HERE / "config.json"
DATA = Path(r"C:\Users\krone\git\Strata-data\bench\2026-11-29-q4u32w-replication")
CENTER = ROOT / "docs" / "bench-results" / "2026-11-28-q4u32w-centering-tail" / "center-table.bin"
CENTER_V1 = ROOT / "docs" / "bench-results" / "2026-11-29-q4u32w-replication" / "center-table-v1.bin"

SETS = {
    "v1": (ROOT / "terminal" / "data" / "quant_quality" / "v1" / "set.ids.json", "v1"),
    "t2": (ROOT / "terminal" / "data" / "quant_quality" / "cwe-128k" / "t2.ids.json", "t2"),
}
SET = os.environ.get("REPL_SET", "v1")
if SET not in SETS:
    print(f"REPL_SET must be one of {sorted(SETS)}")
    raise SystemExit(2)
IDS, PREFIX = SETS[SET]

# Common to all arms.  The window arms add STRATA_KV_WINDOW=1; the centered arm adds the table.
BASE_ENV = ["STRATA_KV_WINDOW_S=256", "STRATA_KV_WINDOW_R=64", "STRATA_KV_WINDOW_BATCH=6144",
            "STRATA_VERIFY_ASYNC_LAUNCH=1"]
ARMS = [
    ("fp16", "fp16", []),
    ("q4u32", "q4u32", []),
    ("q4u32w", "q4u32", ["STRATA_KV_WINDOW=1"]),
    ("q4u32w-c", "q4u32", ["STRATA_KV_WINDOW=1", f"STRATA_KV_CENTER={CENTER}"]),
    # H5 (README section 6): the same arm with the table rebuilt from this set's own cells
    ("q4u32w-cv1", "q4u32", ["STRATA_KV_WINDOW=1", f"STRATA_KV_CENTER={CENTER_V1}"]),
]
ONLY = [x for x in os.environ.get("REPL_ONLY", "").split(",") if x]
FORCE = os.environ.get("REPL_FORCE", "") == "1"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strata_running() -> bool:
    raw = subprocess.run(["tasklist", "/FI", "IMAGENAME eq strata.exe"], capture_output=True).stdout
    return any(line.lower().lstrip().startswith("strata.exe")
               for line in raw.decode("utf-8", errors="replace").splitlines())


def run_arm(tag: str, kv: str, extra: list[str]) -> dict:
    out = DATA / f"{PREFIX}-{tag}.tsv"
    if out.exists() and (DATA / f"{PREFIX}-{tag}.tsv.seg.json").exists() and not FORCE:
        print(f"=== arm {tag}: exists, skipping ({sha(out)}) ===", flush=True)
        return {"tag": tag, "skipped": True, "sha256": sha(out),
                "lines": sum(1 for _ in open(out, encoding="utf-8", errors="replace"))}
    cmd = [sys.executable, str(QQ), "run", "--config", str(CFG), "--ids", str(IDS),
           "--out", str(out), "--kv", kv, "--prefill", "6144", "--topk", "64"]
    for e in BASE_ENV + extra:
        cmd += ["--env", e]
    print(f"=== arm {tag}: --kv {kv} {' '.join(extra)} ===", flush=True)
    print("cmd:", " ".join(cmd), flush=True)
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
    if rc:
        raise SystemExit(f"arm {tag}: quant_quality.py exited with {rc}")
    lines = sum(1 for _ in open(out, encoding="utf-8", errors="replace"))
    print(f"arm {tag}: {lines} lines, {time.time() - t0:.1f} s, sha256 {sha(out)}", flush=True)
    return {"tag": tag, "kv": kv, "env": extra, "seconds": round(time.time() - t0, 1),
            "lines": lines, "sha256": sha(out)}


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    if not CENTER.exists():
        print(f"the center table is missing: {CENTER}")
        return 1
    if strata_running():
        print("a strata.exe is running; refusing to start (one GPU job at a time)")
        return 1
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    manifest = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "set": SET,
                "ids": str(IDS), "ids_sha256": sha(IDS),
                "engine": cfg["exe"], "engine_sha256": sha(Path(cfg["exe"])),
                "config": str(CFG), "config_sha256": sha(CFG),
                "center_table": str(CENTER), "center_table_sha256": sha(CENTER),
                "common_env": BASE_ENV, "arms": []}
    (DATA / f"manifest-{PREFIX}.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    for i, (tag, kv, extra) in enumerate(ARMS):
        if ONLY and tag not in ONLY:
            continue
        manifest["arms"].append(run_arm(tag, kv, extra))
        (DATA / f"manifest-{PREFIX}.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        if i < len(ARMS) - 1 and not (ONLY and ONLY[-1] == tag):
            time.sleep(30)   # the campaign rule between engine starts
    print("done:", DATA, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
