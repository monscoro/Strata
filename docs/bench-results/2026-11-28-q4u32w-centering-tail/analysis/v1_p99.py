import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "terminal" / "tools"))
import quant_quality as QQ

D = r"C:\Users\krone\git\Strata-data\bench\2026-11-29-q4u32w-replication"
ref = QQ.read_run(D + r"\v1-fp16.tsv")
runs = {"q4u32 (grid)": D + r"\v1-q4u32.tsv",
        "q4u32w (window)": D + r"\v1-q4u32w.tsv",
        "q4u32w-c (cwe-4k table)": D + r"\v1-q4u32w-c.tsv",
        "q4u32w-cv1 (v1 table)": D + r"\v1-q4u32w-cv1.tsv"}
ser = {}
for name, p in runs.items():
    ser[name] = QQ.kl_series(ref, QQ.read_run(p))
keys = sorted(ser["q4u32w (window)"])
kl = {k: np.array([ser[k][key] for key in keys]) for k in ser}
base = kl["q4u32w (window)"]
order = np.argsort(base)
cut = int(len(base) * 0.02)
worst, rest = order[-cut:], order[:-cut]
print(f"{'arm':28s} {'mean KL':>9s} {'p99':>8s} {'>1.0':>6s} {'tail d':>10s} {'mass d':>10s} {'mean d':>10s}")
for name in runs:
    d = kl[name] - base
    print(f"{name:28s} {kl[name].mean():9.6f} {np.quantile(kl[name], 0.99):8.4f} "
          f"{int((kl[name] > 1.0).sum()):6d} {d[worst].mean():+10.6f} {d[rest].mean():+10.6f} {d.mean():+10.6f}")
