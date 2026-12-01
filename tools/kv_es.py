#!/usr/bin/env python3
"""ES99 / ES99.9 for the KV codecs: the pre-registered check in docs/bench-results/2026-12-01-kv-es/.

Expected Shortfall (CVaR) is proposed as the primary steering quantity for codec experiments: ES99 is
the mean KL of the worst 1 % of positions, ES99.9 the mean of the worst 0.1 %.  Both use each arm's
*own* tail (marginal), which - unlike a tail selected by the other arm - carries no selection bias.
This tool works only from TSVs already on disk (no GPU, no new measurement) and prints, per inventory:

  1. per arm: mean KL, p99, ES99, ES99.9 with the tail counts (exact empirical ES, fractional weight
     at the quantile boundary),
  2. per pair A - B: the difference of the two marginal ES values with a paired *non-overlapping*
     block bootstrap percentile CI (fixed, disjoint blocks of N consecutive positions, resampled
     with replacement; 2,000 resamples, seed 20261201),
  3. the same pair's conditioned tail (tail selected by B's KL) for the regression-to-mean check,
  4. the arms' ranking by mean / p99 / ES99 / ES99.9 and Kendall's tau between the rankings.

    python tools/kv_es.py [--inventory docs/bench-results/2026-12-01-kv-es/inventories.json] [--json OUT]

The rules this tool answers are fixed in that README before the tool ran; it makes no decision itself.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys

import numpy as np

_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "tools"))
sys.path.insert(0, str(_ROOT / "terminal" / "tools"))
import quant_quality as qq  # noqa: E402

DEFAULT_INV = _ROOT / "docs" / "bench-results" / "2026-12-01-kv-es" / "inventories.json"
BENCH_ROOT = _ROOT.parent / "Strata-data" / "bench"


def es_np(vals, alpha: float) -> float:
    """Exact empirical ES with fractional weight at the boundary; `vals` are losses (higher = worse)."""
    s = np.sort(np.asarray(vals, dtype=np.float64))[::-1]
    n = s.size
    if n == 0:
        return float("nan")
    m = (1.0 - alpha) * n
    k = int(math.floor(m))
    total = float(s[:k].sum())
    frac = m - k
    if frac > 0.0 and k < n:
        total += frac * float(s[k])
    return total / m


def kendall_tau(xs: list[float], ys: list[float]) -> float:
    """Kendall's tau between two rankings given as value vectors (ties score 0)."""
    n = len(xs)
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            d = (xs[i] - xs[j]) * (ys[i] - ys[j])
            if d > 0:
                conc += 1
            elif d < 0:
                disc += 1
    tot = conc + disc
    return (conc - disc) / tot if tot else float("nan")


def blocks_of(pairs: dict, width: int) -> list:
    """Consecutive (kl_a, kl_b) rows within a segment, `width` at a time, in position order.

    Fixed, *non-overlapping* blocks (the block bootstrap of the 2026-11-25 A/B: disjoint slices of
    the position series, not a moving window).  Blocks are float64 arrays of shape (len, 2) so the
    bootstrap concatenates arrays instead of building Python lists per resample.
    """
    out = []
    for seg in sorted({s for s, _ in pairs}):
        vals = [pairs[(seg, p)] for p in sorted(p for s2, p in pairs if s2 == seg)]
        out.extend(np.asarray(vals[i:i + width], dtype=np.float64) for i in range(0, len(vals), width))
    return out


def es_diff_bootstrap(blocks: list, alpha: float, resamples: int, seed: int) -> dict:
    """Paired non-overlapping block bootstrap for ES(A) - ES(B): each arm keeps its own tail per resample."""
    rng = random.Random(seed)
    n = len(blocks)
    diffs = []
    for _ in range(resamples):
        flat = np.concatenate([blocks[rng.randrange(n)] for _ in range(n)])
        diffs.append(es_np(flat[:, 0], alpha) - es_np(flat[:, 1], alpha))
    diffs.sort()
    return {"blocks": n, "resamples": resamples, "seed": seed,
            "ci95_low": diffs[int(0.025 * resamples)],
            "ci95_high": diffs[min(len(diffs) - 1, int(0.975 * resamples))]}


def conditioned_tail(pair: dict, frac: float = 0.01) -> dict:
    """The tail selected by B (worst `frac` by kl_b), and the mean of (kl_a - kl_b) on it.

    This is the paired tail of the earlier protocols.  It selects positions *by the other arm's*
    value and is therefore exposed to regression to the mean; the marginal ES above is not.
    """
    order = sorted(pair.values(), key=lambda x: x[1])
    n = len(order)
    k = max(1, int(round(frac * n)))
    tail = order[-k:]
    d = [x[0] - x[1] for x in tail]
    return {"n_tail": k, "mean_kl_b": sum(x[1] for x in tail) / k,
            "mean_kl_a": sum(x[0] for x in tail) / k,
            "delta_tail": sum(d) / k}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", default=str(DEFAULT_INV))
    ap.add_argument("--bench-root", default=str(BENCH_ROOT))
    ap.add_argument("--json", help="write the full result as JSON here")
    ap.add_argument("--skip-bootstrap", action="store_true", help="point estimates only (fast look)")
    a = ap.parse_args()

    cfg = json.load(open(a.inventory, encoding="utf-8"))
    root = pathlib.Path(a.bench_root)
    kl_topk = cfg["kl_topk"]
    resamples = cfg["resamples"]
    seed = cfg["seed"]

    # one fast path / slow path consistency check: es_np against the harness function
    probe = [0.1, 2.0, 0.3, 7.0, 0.0, 1.5]
    assert all(abs(es_np(probe, al) - qq.expected_shortfall(probe, al)) < 1e-12
               for al in (0.99, 0.999, 0.9)), "es_np and quant_quality.expected_shortfall disagree"
    print("es_np == quant_quality.expected_shortfall (checked on a 6-value probe)")

    out = {"kl_topk": kl_topk, "resamples": resamples, "seed": seed, "inventories": {}}
    for inv in cfg["inventories"]:
        name = inv["name"]
        block = inv.get("block", cfg["block"])
        anchor = root / inv["folder"] / inv["anchor"]
        ref = qq.read_run(str(anchor))
        arms = {}
        for arm in inv["arms"]:
            arms[arm] = qq.kl_series(ref, qq.read_run(str(root / inv["folder"] / arm)), kl_topk)
        keys = [sorted(arms[arm]) for arm in inv["arms"]]
        common = sorted(set(keys[0]).intersection(*keys[1:])) if len(keys) > 1 else keys[0]
        print(f"\n=== {name}: {len(common)} positions, anchor {inv['anchor']}, "
              f"KL top-{kl_topk}, block {block}, {resamples} resamples, seed {seed}")

        rows = {}
        for arm in inv["arms"]:
            v = np.array([arms[arm][k] for k in common])
            n = v.size
            s = np.sort(v)
            row = {"n": int(n), "mean": float(v.mean()),
                   "p99": float(s[int(0.99 * (n - 1))]),
                   "ES99": es_np(v, 0.99), "ES99_tailn": int(math.floor(0.01 * n)),
                   "ES99.9": es_np(v, 0.999), "ES99.9_tailn": int(math.floor(0.001 * n))}
            rows[arm] = row
        print(f"  {'arm':22s} {'mean':>10s} {'p99':>9s} {'ES99':>10s} {'n':>5s} "
              f"{'ES99.9':>10s} {'n':>5s}")
        for arm in inv["arms"]:
            r = rows[arm]
            print(f"  {arm:22s} {r['mean']:10.6f} {r['p99']:9.4f} {r['ES99']:10.4f} {r['ES99_tailn']:5d} "
                  f"{r['ES99.9']:10.4f} {r['ES99.9_tailn']:5d}")

        # rankings and Kendall tau against the mean ranking
        names = inv["arms"]
        rank = {m: sorted(names, key=lambda n: rows[n][m]) for m in ("mean", "p99", "ES99", "ES99.9")}
        print("  rank (best first): " + " | ".join(
            f"{m}: {' < '.join(n.rsplit('.', 1)[0] for n in rank[m])}" for m in rank))
        taus = {m: kendall_tau([rows[n]["mean"] for n in names], [rows[n][m] for n in names])
                for m in ("p99", "ES99", "ES99.9")}
        print("  kendall tau vs mean ranking: " + "  ".join(f"{m} {t:+.3f}" for m, t in taus.items()))
        print(f"  kendall tau ES99 vs ES99.9 ranking: "
              f"{kendall_tau([rows[n]['ES99'] for n in names], [rows[n]['ES99.9'] for n in names]):+.3f}")

        pairs_out = {}
        for pa, pb in inv["pairs"]:
            pair = {k: (arms[pa][k], arms[pb][k]) for k in common}
            rec = {"marginal": {}, "conditioned_tail": conditioned_tail(pair)}
            print(f"  pair {pa} - {pb}:")
            for label, al in (("ES99", 0.99), ("ES99.9", 0.999)):
                diff = rows[pa][label] - rows[pb][label]
                if a.skip_bootstrap:
                    rec["marginal"][label] = {"delta": diff, "ci95_low": None, "ci95_high": None}
                    print(f"    marginal d{label:6s} = {diff:+10.4f}  (bootstrap skipped)")
                    continue
                bs = es_diff_bootstrap(blocks_of(pair, block), al, resamples, seed)
                bs["delta"] = diff
                rec["marginal"][label] = bs
                print(f"    marginal d{label:6s} = {diff:+10.4f}  95 % [{bs['ci95_low']:+10.4f}, "
                      f"{bs['ci95_high']:+10.4f}]  ({bs['blocks']} blocks)")
            ct = rec["conditioned_tail"]
            print(f"    conditioned tail ({ct['n_tail']} pos by {pb}): d = {ct['delta_tail']:+10.4f}  "
                  f"(kl_a {ct['mean_kl_a']:.4f} vs kl_b {ct['mean_kl_b']:.4f})")
            pairs_out[f"{pa} - {pb}"] = rec
        out["inventories"][name] = {"block": block, "arms": rows,
                                    "rank": rank, "tau_vs_mean": taus, "pairs": pairs_out}

    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(out, indent=1, default=str))
        print(f"\nwrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
