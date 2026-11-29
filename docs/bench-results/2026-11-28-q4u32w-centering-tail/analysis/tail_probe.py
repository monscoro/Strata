import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "terminal" / "tools"))
import quant_quality as QQ

D = r"C:\Users\krone\git\Strata-data\bench\2026-11-28-q4u32w-centering-tail"
fp16 = QQ.read_run(D + r"\t1-fp16.tsv")
noc = QQ.read_run(D + r"\t1-q4u32w-noc.tsv")
c = QQ.read_run(D + r"\t1-q4u32w-c.tsv")
sn = QQ.kl_series(fp16, noc)
sc = QQ.kl_series(fp16, c)
keys = [k for k in sn if k in sc]
kn = np.array([sn[k] for k in keys])
kc = np.array([sc[k] for k in keys])
d = kc - kn                       # C minus noC: negative = C better
print(f"positions {len(d)}  mean d {d.mean():+.6f}  noc KL mean {kn.mean():.6f}")
for q in (0.5, 0.9, 0.99, 0.999):
    print(f"noc KL q{q*100:5.1f}% = {np.quantile(kn, q):8.4f}")
order = np.argsort(kn)
for frac, label in ((0.01, "worst 1%"), (0.05, "worst 5%"), (0.10, "worst 10%")):
    idx = order[-int(len(d) * frac):]
    print(f"{label:9s} n={len(idx):6d}  noc KL mean {kn[idx].mean():8.4f}  d {d[idx].mean():+.6f}  "
          f"C better {100*(d[idx] < 0).mean():5.1f}%")
idx = order[:int(len(d) * 0.95)]
print(f"{'best 95%':9s} n={len(idx):6d}  noc KL mean {kn[idx].mean():8.4f}  d {d[idx].mean():+.6f}  "
      f"C better {100*(d[idx] < 0).mean():5.1f}%")
print(f"overall: C better {100*(d < 0).mean():.1f}% of positions, |d| median {np.median(np.abs(d)):.6f}")
