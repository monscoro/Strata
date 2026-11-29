#!/usr/bin/env python3
"""Apply the rules fixed in README.md section 2 (H1-H4) to one replication set.

Usage:
  REPL_SET=v1 python docs/bench-results/2026-11-29-q4u32w-replication/eval-repl.py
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
    arms = {t: QQ.read_run(str(DATA / f"{SET}-{t}.tsv")) for t in ("fp16", "q4u32", "q4u32w", "q4u32w-c")}
    ref = arms["fp16"]
    ser = {t: QQ.kl_series(ref, arms[t]) for t in ("q4u32", "q4u32w", "q4u32w-c")}
    keys = sorted(set(ser["q4u32"]) & set(ser["q4u32w"]) & set(ser["q4u32w-c"]))
    n = len(keys)
    kl = {t: np.array([ser[t][k] for k in keys]) for t in ser}
    print(f"set {SET}: {n} positions")

    def paired(a: str, b: str) -> dict:
        pa = {(k[0], i): v for i, (k, v) in enumerate(zip(keys, kl[a]))}
        pb = {(k[0], i): v for i, (k, v) in enumerate(zip(keys, kl[b]))}
        return QQ.paired_positions(pa, pb)

    print(f"{'arm':12s} {'mean KL':>10s} {'KL p99':>10s} {'Top-1':>8s}")
    for t in ("q4u32", "q4u32w", "q4u32w-c"):
        print(f"{t:12s} {kl[t].mean():10.6f} {np.quantile(kl[t], 0.99):10.4f} {'':>8s}")

    p1 = paired("q4u32w", "q4u32")
    d1_mean, d1_hi = p1["mean"], p1["ci95_high"]
    h1 = (d1_mean < 0) and (d1_hi < 0)
    print()
    print(f"H1  window: mean(KL(q4u32w) - KL(q4u32)) = {d1_mean:+.6f}  95 % [{p1['ci95_low']:+.6f}, "
          f"{d1_hi:+.6f}]  t = {p1['t']:+.2f}  -> {'PASS' if h1 else 'FAIL'}")

    d = kl["q4u32w-c"] - kl["q4u32w"]          # C minus noC: negative = C better
    order = np.argsort(kl["q4u32w"])
    cut = int(n * 0.02)
    worst, rest = order[-cut:], order[:-cut]
    h2 = d[worst].mean() < 0
    h3 = d[rest].mean() > 0
    print(f"H2  tail: mean d on the worst 2 % (n={cut}) of the no-C arm = {d[worst].mean():+.6f} "
          f"(no-C KL there {kl['q4u32w'][worst].mean():.4f})  -> {'PASS' if h2 else 'FAIL'}")
    print(f"H3  mass: mean d on the other 98 % (n={len(rest)}) = {d[rest].mean():+.6f} "
          f"(no-C KL there {kl['q4u32w'][rest].mean():.6f})  -> {'PASS' if h3 else 'FAIL'}")
    print(f"    overall mean d = {d.mean():+.6f}, C better in {100*(d < 0).mean():.1f}% of the positions")
    print(f"H4  p99 per arm: q4u32 {np.quantile(kl['q4u32'], 0.99):.4f}  q4u32w {np.quantile(kl['q4u32w'], 0.99):.4f}  "
          f"q4u32w-c {np.quantile(kl['q4u32w-c'], 0.99):.4f}  (reported, no gate)")
    print()
    print(f"decision on this set: H1 {'PASS' if h1 else 'FAIL'}, H2 {'PASS' if h2 else 'FAIL'}, H3 {'PASS' if h3 else 'FAIL'}"
          f"  -> {'confirmed' if h1 and h2 and h3 else 'not confirmed (or contradicted)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
