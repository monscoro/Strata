#!/usr/bin/env python3
"""Criterion S: does a KV lever win in the tail without charging the mass?

The rule is frozen in `docs/bench-results/2026-11-29-kv-criterion/README.md` before this script ran.
It rescores existing teacher-forced runs - no GPU, no new measurements.  Anchored at fp16, paired
over the same positions, with the uncertainty carried by the eight segments of the fixture.

    python tools/kv_criterion.py [--fixture ...] [--bench-root DIR] [--kl-topk 256] [--json OUT.json]
    python tools/kv_criterion.py --pairs-config docs/bench-results/2026-11-29-kv-criterion/pairs.json

The frozen four-pair fixture cannot be rerun (its raw TSVs are gone).  --pairs-config scores pairs
whose runs still exist; that path prints a caveat and never claims calibration.  This script
implements rule S, which the six live pairs rejected.  The post-hoc revision S2 is described in the
README and is deliberately NOT implemented here as a gate.

For a pair (A, B):

    mean  mean(KL_A - KL_B) over all positions
    tail  mean(KL_A - KL_B) over the worst 1 % of positions by KL_B
    mass  mean(KL_A - KL_B) over the remaining 99 %
    p99   the 99th percentile of each arm (descriptive, never a gate)
    flip  top-1 disagreement with the anchor; exact McNemar between A and B

A advances when tail < 0 with a one-sided 95 % upper bound below 0 AND the one-sided upper bound
of mass is at most +0.0010 nats.  The four calibration pairs and the ladder in the fixture must
agree before the rule is used as a decision criterion.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "tools"))
sys.path.insert(0, str(_ROOT / "terminal" / "tools"))
import quant_quality as qq  # noqa: E402

T8_975, T8_95 = 2.365, 1.895  # df = 7; for other segment counts use the normal approximation and say so


def arm_data(path: str, ref: dict, topk: int) -> dict:
    """{segment: {position: (kl_topk, kl64, top_token)}} against the anchor."""
    run = qq.read_run(path)
    out = {}
    for seg, rr in run.items():
        ra = ref.get(seg, {})
        pos = sorted(set(rr) & set(ra))
        row = {}
        for q in pos:
            target, _lp, top, _hit, kla = rr[q]
            rtarget, _rlp, rtop, _rhit, klr = ra[q]
            if target != rtarget:
                raise SystemExit(f"{seg} pos {q}: target {target} != {rtarget} (not the same text)")
            row[q] = (qq.kl_between(klr, kla, topk), qq.kl_between(klr, kla, 64), top, rtop)
        out[seg] = row
    return out


def stats(d: list[float], nseg: int) -> dict:
    """Paired mean over the unit (segments, or positions for one segment), 95 % intervals."""
    n = len(d)
    if not n:
        return {"mean": None, "lo95": None, "hi95": None, "upper95": None, "segments": 0}
    m = sum(d) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1)) if n > 1 else 0.0
    t2, t1 = (T8_975, T8_95) if n == 8 else (1.960, 1.645)
    se = sd / math.sqrt(n)
    return {"mean": m, "lo95": m - t2 * se, "hi95": m + t2 * se,
            "upper95": m + t1 * se, "lower95": m - t1 * se, "segments": n,
            "approx_t": n != 8}


def mcnemar_two_sided(b: int, c: int) -> float:
    """Exact binomial two-sided p for the discordant pairs; 1.0 when there are none."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * p)


def score(a: dict, b: dict) -> dict:
    """Criterion S for candidate A against baseline B, from two arm_data() results."""
    per = {k: [] for k in ("mean", "tail", "mass", "flip_a", "flip_b")}
    per_pos = {"mean": [], "tail": [], "mass": []}
    all_ka, all_kb = [], []
    disc = [0, 0]
    for seg in sorted(set(a) & set(b)):
        pos = sorted(set(a[seg]) & set(b[seg]))
        if not pos:
            continue
        n = len(pos)
        ka = [a[seg][q][0] for q in pos]
        kb = [b[seg][q][0] for q in pos]
        diff = [x - y for x, y in zip(ka, kb)]
        order = sorted(range(n), key=lambda i: kb[i], reverse=True)
        kc = max(1, int(round(0.01 * n)))
        tail_idx = set(order[:kc])
        per["mean"].append(sum(diff) / n)
        per["tail"].append(sum(diff[i] for i in tail_idx) / kc)
        per["mass"].append(sum(diff[i] for i in range(n) if i not in tail_idx) / (n - kc))
        per_pos["mean"].extend(diff)
        per_pos["tail"].extend(diff[i] for i in tail_idx)
        per_pos["mass"].extend(diff[i] for i in range(n) if i not in tail_idx)
        all_ka.extend(ka)   # p99 is global over the run, as in quant_quality.compare - not per segment
        all_kb.extend(kb)
        fa = [a[seg][q][2] != a[seg][q][3] for q in pos]
        fb = [b[seg][q][2] != b[seg][q][3] for q in pos]
        per["flip_a"].append(sum(fa) / n)
        per["flip_b"].append(sum(fb) / n)
        disc[0] += sum(1 for x, y in zip(fa, fb) if x and not y)
        disc[1] += sum(1 for x, y in zip(fa, fb) if y and not x)
    # A single long segment has no between-segment variance: fall back to paired positions, as the
    # centering protocol did (t over 131.060 positions).  Otherwise the unit stays the segment (G1).
    unit = "position" if len(per["mean"]) == 1 else "segment"
    out = {k: stats(v, len(v)) for k, v in per.items()}
    if unit == "position":
        for k in ("mean", "tail", "mass"):
            out[k] = stats(per_pos[k], len(per_pos[k]))
    out["unit"] = unit
    for label, vals in (("p99_a", all_ka), ("p99_b", all_kb)):
        s = sorted(vals)
        out[label] = {"mean": s[int(0.99 * (len(s) - 1))] if s else None}
    out["mcnemar_p"] = mcnemar_two_sided(*disc)
    out["discordant"] = tuple(disc)
    out["c1"] = out["tail"]["mean"] is not None and out["tail"]["mean"] < 0 and out["tail"]["upper95"] < 0
    out["c2"] = out["mass"]["upper95"] is not None and out["mass"]["upper95"] <= 0.0010
    out["advance"] = out["c1"] and out["c2"]
    out["sign_inversion"] = (out["c1"] and out["p99_a"]["mean"] is not None
                             and out["p99_a"]["mean"] > out["p99_b"]["mean"])
    out["positions"] = sum(len(v) for v in a.values())
    return out


def ladder_check(data: dict, ladder: dict) -> tuple[bool, list]:
    """The mean-KL ordering of the fixture must survive the same paired interval."""
    order, steps = ladder["order"], ladder["steps"]
    ok, rows = True, []
    for i, step in enumerate(steps):
        if order[i + 1] not in data or order[i] not in data:
            continue
        ds = score({s: {q: (v[1], 0, v[2], v[3]) for q, v in data[order[i + 1]][s].items()}
                    for s in data[order[i + 1]]},
                   {s: {q: (v[1], 0, v[2], v[3]) for q, v in data[order[i]][s].items()}
                    for s in data[order[i]]})["mean"]
        m, lo, hi = ds["mean"], ds["lo95"], ds["hi95"]
        good = (lo > 0) if step == ">" else (lo <= 0 <= hi)
        ok = ok and good
        rows.append({"from": order[i], "to": order[i + 1], "step": step,
                     "delta": m, "lo95": lo, "hi95": hi, "ok": good})
    return ok, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixture", default="tools/bench/fixtures/beyond-kl-calibration.json")
    ap.add_argument("--bench-root", help="default: <repo>/../Strata-data/bench")
    ap.add_argument("--kl-topk", type=int, default=256)
    ap.add_argument("--json")
    ap.add_argument("--pairs-config", help="JSON with anchor + a/b TSV pairs; skips the old fixture ladder")
    a = ap.parse_args()

    if a.pairs_config:
        cfg = json.load(open(a.pairs_config, encoding="utf-8"))
        root = pathlib.Path(a.bench_root) if a.bench_root else \
            pathlib.Path(__file__).resolve().parent.parent.parent / "Strata-data" / "bench"
        topk = cfg.get("kl_topk", a.kl_topk)
        default_anchor = cfg.get("anchor", cfg["default_anchor"])
        anchor = pathlib.Path(default_anchor)
        if not anchor.is_absolute():
            anchor = root / anchor
        print(f"default anchor {anchor.name}, KL support top-{topk}, paired over positions/segments")
        print(f"{'pair':26s} {'mean':>10s} {'tail':>10s} {'mass':>10s} {'U_mass':>10s} "
              f"{'p99 A/B':>16s} {'C1':>3s} {'C2':>3s} {'adv':>4s} {'inv':>4s}")
        out = {}
        refs, data = {}, {}
        for pair in cfg["pairs"]:
            apath = pathlib.Path(pair.get("anchor", default_anchor))
            if not apath.is_absolute():
                apath = root / apath
            if apath not in refs:
                refs[apath] = qq.read_run(str(apath))
            key = (str(apath), pair["a"], pair["b"])
            if key not in data:
                data[key] = [arm_data(str(root / pair[k]) if not pathlib.Path(pair[k]).is_absolute()
                                      else pair[k], refs[apath], topk) for k in ("a", "b")]
                for k in ("a", "b"):
                    print(f"  read {pathlib.Path(pair[k]).name:40s} "
                          f"{sum(len(v) for v in data[key][0 if k == 'a' else 1].values()):6d} positions",
                          flush=True)
            arms = data[key]
            s = score(arms[0], arms[1])
            out[pair["id"]] = s
            print(f"{pair['id']:<26s} {s['mean']['mean']:+10.5f} {s['tail']['mean']:+10.5f} "
                  f"{s['mass']['mean']:+10.5f} {s['mass']['upper95']:+10.5f} "
                  f"{s['p99_a']['mean']:7.4f}/{s['p99_b']['mean']:<7.4f} "
                  f"{str(s['c1']):>3s} {str(s['c2']):>3s} {str(s['advance']):>4s} "
                  f"{str(s['sign_inversion']):>4s}")
        print("\nThese are live pair checks, not the frozen four-pair calibration: the old G1 raw runs "
              "are no longer on disk, so criterion S is NOT adopted as a gate here.")
        if a.json:
            json.dump({"anchor": str(anchor), "kl_topk": topk, "pairs": out},
                      open(a.json, "w", encoding="utf-8"), indent=2, default=str)
            print(f"wrote {a.json}")
        return 0

    fx = json.load(open(a.fixture, encoding="utf-8"))
    root = pathlib.Path(a.bench_root) if a.bench_root else \
        pathlib.Path(__file__).resolve().parent.parent.parent / "Strata-data" / "bench"
    if not root.is_dir():
        raise SystemExit(f"bench root not found: {root} (pass --bench-root)")
    ref = qq.read_run(str(root / fx["runs"][fx["anchor"]]))
    names = sorted({n for p in fx["pairs"] for n in (p["a"], p["b"])} | set(fx["ladder"]["order"]))
    data = {}
    for name in names:
        path = root / fx["runs"][name]
        if not path.exists():
            raise SystemExit(f"missing run {name}: {path}")
        data[name] = arm_data(str(path), ref, a.kl_topk)
        print(f"  read {name:12s} {sum(len(v) for v in data[name].values()):6d} positions", flush=True)

    print(f"\nanchor {fx['anchor']}, KL support top-{a.kl_topk}, paired over segments")
    print(f"{'pair':22s} {'mean':>10s} {'tail':>10s} {'mass':>10s} {'U_mass':>10s} "
          f"{'p99 A/B':>16s} {'flip A/B':>14s} {'McNemar':>9s} {'C1':>3s} {'C2':>3s} {'adv':>4s}")
    results = {}
    for p in fx["pairs"]:
        s = score(data[p["a"]], data[p["b"]])
        results[p["id"]] = s
        print(f"{p['a']} - {p['b']:<10s} {s['mean']['mean']:+10.5f} {s['tail']['mean']:+10.5f} "
              f"{s['mass']['mean']:+10.5f} {s['mass']['upper95']:+10.5f} "
              f"{s['p99_a']['mean']:7.4f}/{s['p99_b']['mean']:<7.4f} "
              f"{100*s['flip_a']['mean']:5.2f}%/{100*s['flip_b']['mean']:<5.2f}% "
              f"{s['mcnemar_p']:9.3g} {str(s['c1']):>3s} {str(s['c2']):>3s} {str(s['advance']):>4s}")

    ok, rows = ladder_check(data, fx["ladder"])
    print("\nladder (mean KL):")
    for r in rows:
        print(f"  {r['from']:10s} -> {r['to']:<10s} {r['step']:1s}  Δ {r['delta']:+.5f} "
              f"[{r['lo95']:+.5f}, {r['hi95']:+.5f}] {'ok' if r['ok'] else 'FAIL'}")
    print(f"\nladder: {'pass' if ok else 'FAIL'}")

    # The pre-registered requirement: no advance on parity/no-difference, no advance on the loss,
    # and the loss must have positive mean and tail.
    expect = {"parity": False, "certified-loss": False, "no-difference": False}
    calibration = True
    for pid, want_advance in expect.items():
        if pid not in results:
            continue
        got = bool(results[pid]["advance"])
        if got != want_advance:
            calibration = False
        print(f"  {pid:14s}: advance={got} (expected {want_advance})")
    loss = results.get("certified-loss")
    if loss and not (loss["mean"]["mean"] > 0 and loss["tail"]["mean"] > 0):
        calibration = False
        print("  certified-loss: mean/tail direction FAIL")
    calibration = calibration and ok
    print(f"\ncriterion S calibration: {'PASS - usable as a decision rule' if calibration else 'FAIL - descriptive only'}")

    if a.json:
        blob = {"fixture": a.fixture, "kl_topk": a.kl_topk, "pairs": results,
                "ladder": {"ok": ok, "rows": rows}, "calibration": calibration}
        json.dump(blob, open(a.json, "w", encoding="utf-8"), indent=2, default=str)
        print(f"wrote {a.json}")
    return 0 if calibration else 1


if __name__ == "__main__":
    raise SystemExit(main())
