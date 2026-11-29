"""How much could a better rotation win?  The bound for (f).

Inputs:
  * the query second moment per layer (STRATA_KV_QSEC): Q = E[(Hq)(Hq)^T] in the frame the KV cache lives in
  * the 4k cell dump: the quantization error per channel in the same frame -> D = diag(var of the error)

Values:
  current   tr(Q D)            - what the plain Hadamard rotation costs
  perm      sum sorted(Q_jj) * sorted_desc(var_j)   - the best a channel permutation can do (cheap to implement)
  vonNeumann sum lam(Q)_desc * lam(D)_asc           - the best any orthogonal rotation can do (the hard bound)
"""
import struct
import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
import kv_center_table as KCT

DUMP = r"C:\Users\krone\git\Strata-data\bench\2026-11-28-q4u32w-centering-tail\dump-128k-slice.bin"
QSEC = r"C:\Users\krone\git\Strata-data\bench\2026-11-28-q4u32w-centering-tail\qsec-t1slice.bin"
HDR = struct.Struct("<iiqiiii")
QSA_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]


def read_qsec(path):
    d = open(path, "rb").read()
    magic, version, layers, dim = struct.unpack_from("<4siii", d, 0)
    assert magic == b"STQS", magic
    off = 16
    out = {}
    for l in range(layers):
        m = np.frombuffer(d, dtype=np.float32, count=dim * dim, offset=off).reshape(dim, dim).copy()
        off += dim * dim * 4
        out[l] = m
    return out


def q4u_ls_block(x):
    """the writer's quantization, per 32-value block: returns the codes and the step."""
    idx = np.argmax(np.abs(x), axis=-1)
    mval = np.take_along_axis(x, idx[..., None], axis=-1)[..., 0]
    d = mval / -8.0
    id_ = np.where(d != 0.0, 1.0 / np.where(d != 0.0, d, 1.0), 0.0)
    q = np.clip(np.trunc(x * id_[..., None] + 8.5).astype(np.int32), 0, 15)
    l = (q - 8).astype(np.float32)
    num = (l * x).sum(axis=-1)
    den = (l * l).sum(axis=-1)
    d_ls = np.where(den > 0.0, num / np.where(den > 0.0, den, 1.0), 0.0)
    use = (den > 0.0) & (d_ls != 0.0) & (np.sign(d_ls) == np.sign(d))
    d = np.where(use, d_ls, d)
    id2 = np.where(d != 0.0, 1.0 / np.where(d != 0.0, d, 1.0), 0.0)
    q2 = np.clip(np.trunc(x * id2[..., None] + 8.5).astype(np.int32), 0, 15)
    q = np.where(use[..., None], q2, q)
    d16 = d.astype(np.float16).astype(np.float32)
    return (q - 8).astype(np.float32) * d16[..., None]


def main():
    qsec = read_qsec(QSEC)
    layers = []
    with open(DUMP, "rb") as f:
        while True:
            h = f.read(HDR.size)
            if len(h) < HDR.size:
                break
            magic, layer, p0, T, nkv, hd, _ = HDR.unpack(h)
            n = T * nkv * hd
            k = np.frombuffer(f.read(n * 4), dtype=np.float32).reshape(T, nkv, hd).copy()
            v = np.frombuffer(f.read(n * 4), dtype=np.float32).reshape(T, nkv, hd).copy()
            layers.append((layer, k, v))

    print(f"{'layer':>5} {'':<2} {'cur':>10} {'perm':>10} {'vN':>10} {'perm/cur':>9} {'vN/cur':>8} "
          f"{'Q diag max/mean':>15} {'noise max/mean':>15}")
    rows = []
    for layer, k, v in layers:
        for name, y in (("K", k), ("V", v)):
            blocks = y.reshape(y.shape[0], y.shape[1], y.shape[2] // 32, 32)
            rec = q4u_ls_block(blocks)
            err = (blocks - rec).reshape(y.shape[0], y.shape[1], -1)      # [T, nkv, dim]
            var = err.var(axis=0).mean(axis=0)                          # per channel
            Q = qsec[layer]
            qd = np.diag(Q).copy()
            cur = float(np.sum(qd * var))
            # the minimum of the pairing: the largest query energy onto the smallest error
            perm = float(np.sum(np.sort(qd)[::-1] * np.sort(var)))
            lq = np.linalg.eigvalsh(Q)[::-1]
            ld = np.sort(var)
            vn = float(np.sum(lq * ld))
            rows.append((name, cur, perm, vn))
            print(f"{layer:5d} {name:<2} {cur:10.4f} {perm:10.4f} {vn:10.4f} {perm/cur:9.3f} {vn/cur:8.3f} "
                  f"{qd.max()/qd.mean():15.3f} {var.max()/var.mean():15.3f}")
    print()
    for name in ("K", "V"):
        cur = np.array([r[1] for r in rows if r[0] == name])
        perm = np.array([r[2] for r in rows if r[0] == name])
        vn = np.array([r[3] for r in rows if r[0] == name])
        print(f"{name}: the best a permutation can do {100*perm.mean()/cur.mean():.1f}% of the current value, "
              f"the best any rotation {100*vn.mean()/cur.mean():.1f}%  (below 100 % = less error)")
    print()
    print("Reading: cur = tr(Q D) with the plain Hadamard; perm = the best channel permutation (a cheap rotation);")
    print("vN = the von-Neumann bound, the best any orthogonal rotation can reach.")


if __name__ == "__main__":
    main()
