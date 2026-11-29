import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "terminal" / "tools"))
import quant_quality as QQ

D = r"C:\Users\krone\git\Strata-data\bench\2026-11-28-q4u32w-centering-tail"
ref = QQ.read_run(D + r"\t1-fp16.tsv")
runs = {"q4u32w (no C)": D + r"\t1-q4u32w-noc.tsv",
        "q4u32w-c (cwe-4k table)": D + r"\t1-q4u32w-c.tsv",
        "q4u32w-c (t1-matched table)": D + r"\t1-q4u32w-tslice.tsv"}
ser = {k: QQ.kl_series(ref, QQ.read_run(v)) for k, v in runs.items()}
keys = sorted(ser["q4u32w (no C)"])
kl = {k: np.array([ser[k][key] for key in keys]) for k in ser}
base = kl["q4u32w (no C)"]
n = len(base)
order = np.argsort(base)
for frac, label in ((0.01, "worst 1%"), (0.02, "worst 2%")):
    cut = int(n * frac)
    worst, rest = order[-cut:], order[:-cut]
    print(f"--- against the no-C arm, {label} (n={cut}) and the rest (n={n-cut})")
    for k in runs:
        d = kl[k] - base
        print(f"   {k:32s} mean KL {kl[k].mean():.6f}  p99 {np.quantile(kl[k], 0.99):.4f}  "
              f">1.0: {int((kl[k] > 1.0).sum()):5d}   d_tail {d[worst].mean():+.6f}  d_mass {d[rest].mean():+.6f}  "
              f"d_all {d.mean():+.6f}")
    print()
