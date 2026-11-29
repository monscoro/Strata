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
print(f"mean noc {kn.mean():.6f}  c {kc.mean():.6f}")
for q in (0.9, 0.99, 0.999, 0.9999):
    print(f"q{q*100:7.2f}%  noc {np.quantile(kn,q):9.4f}  c {np.quantile(kc,q):9.4f}")
for thr in (1.0, 1.98, 5.0, 10.0):
    print(f"positions > {thr:5.2f}:  noc {int((kn>thr).sum()):6d}  c {int((kc>thr).sum()):6d}")
n = len(kn)
for frac in (0.01, 0.05):
    k = int(n * frac)
    print(f"own top {frac*100:.0f}%:  noc mean {np.sort(kn)[-k:].mean():8.4f}  c mean {np.sort(kc)[-k:].mean():8.4f}")
w = np.argsort(kn)[-int(n * 0.01):]
print(f"noc-worst 1%: noc {kn[w].mean():.4f}  c {kc[w].mean():.4f}  median d {np.median(kc[w]-kn[w]):+.4f}")
hi = np.argsort(kn)[:-int(n * 0.01)]
print(f"the rest:     noc {kn[hi].mean():.6f}  c {kc[hi].mean():.6f}  mean d {(kc[hi]-kn[hi]).mean():+.6f}")
print(f"corr(d, noc KL) {np.corrcoef(kc-kn, kn)[0,1]:+.3f}")
