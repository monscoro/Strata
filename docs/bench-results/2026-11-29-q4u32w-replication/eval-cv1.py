#!/usr/bin/env python3
"""Describe the in-corpus table arm (H5) for one replication set.

No gate: H5 in README.md section 6 is fixed for v1 only.  This script reports the
same numbers for the other set so the table-mismatch question can be read there
without pretending a pre-registered rule existed for it.

Usage:
  REPL_SET=t2 python docs/bench-results/2026-11-29-q4u32w-replication/eval-cv1.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "terminal" / "tools"))
import quant_quality as QQ  # noqa: E402

DATA = Path(r"C:\Users\krone\git\Strata-data\bench\2026-11-29-q4u32w-replication")
SET = os.environ.get("REPL_SET", "v1")


def main() -> int:
    ref = QQ.read_run(str(DATA / f"{SET}-fp16.tsv"))
    arms = {t: QQ.kl_series(ref, QQ.read_run(str(DATA / f"{SET}-{t}.tsv")))
            for t in ("q4u32w", "q4u32w-cv1")}
    keys = sorted(set(arms["q4u32w"]) & set(arms["q4u32w-cv1"]))
    kl = {t: np.array([arms[t][k] for k in keys]) for t in arms}
    n = len(keys)
    d = kl["q4u32w-cv1"] - kl["q4u32w"]
    order = np.argsort(kl["q4u32w"])
    cut = int(n * 0.02)

    pa = {(k[0], i): v for i, (k, v) in enumerate(zip(keys, kl["q4u32w-cv1"]))}
    pb = {(k[0], i): v for i, (k, v) in enumerate(zip(keys, kl["q4u32w"]))}
    p = QQ.paired_positions(pa, pb)

    print(f"set {SET}: {n} positions (descriptive, no gate)")
    print(f"mean KL  q4u32w {kl['q4u32w'].mean():.6f}  cv1 {kl['q4u32w-cv1'].mean():.6f}")
    print(f"KL p99   q4u32w {np.quantile(kl['q4u32w'], 0.99):.4f}  "
          f"cv1 {np.quantile(kl['q4u32w-cv1'], 0.99):.4f}")
    print(f"d tail (worst 2 %, n={cut}) = {d[order[-cut:]].mean():+.6f} "
          f"(no-C KL there {kl['q4u32w'][order[-cut:]].mean():.4f})")
    print(f"d mass (other 98 %) = {d[order[:-cut]].mean():+.6f}")
    print(f"d mean = {d.mean():+.6f}  95 % [{p['ci95_low']:+.6f}, {p['ci95_high']:+.6f}]  "
          f"t = {p['t']:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
