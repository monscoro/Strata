"""How corpus-dependent is the centering table?  cwe-4k table vs the v1 (natural text) table.

* per layer: cosine between the two tables' offsets (K, V)
* block MSE on the 128K slice (the evaluation text) with each table, and with the slice's own
"""
import struct
import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
import kv_center_table as KCT

D4K = r"C:\Users\krone\git\q4u32-stabilize\docs\bench-results\2026-11-28-q4u32w-centering-tail\center-table.bin"
V1 = r"C:\Users\krone\git\q4u32-stabilize\docs\bench-results\2026-11-29-q4u32w-replication\center-table-v1.bin"
SLICE = r"C:\Users\krone\git\Strata-data\bench\2026-11-28-q4u32w-centering-tail\dump-128k-slice.bin"
HDR = struct.Struct("<iiqiiii")


def read_table(path):
    d = open(path, "rb").read()
    magic, ver, n, heads, dim = struct.unpack_from("<4siiii", d, 0)
    off, out = 20, {}
    for _ in range(n):
        (layer,) = struct.unpack_from("<i", d, off)
        off += 4
        k = np.frombuffer(d, dtype=np.float32, count=heads * dim, offset=off).reshape(heads, dim).copy()
        off += heads * dim * 4
        v = np.frombuffer(d, dtype=np.float32, count=heads * dim, offset=off).reshape(heads, dim).copy()
        off += heads * dim * 4
        out[layer] = (k, v)
    return out


def q4u_ls_block_mse(x):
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
    rec = (q - 8).astype(np.float32) * d16[..., None]
    return ((x - rec) ** 2).mean(axis=-1)


def main():
    t4k, tv1 = read_table(D4K), read_table(V1)
    layers = []
    with open(SLICE, "rb") as f:
        while True:
            h = f.read(HDR.size)
            if len(h) < HDR.size:
                break
            magic, layer, p0, T, nkv, hd, _ = HDR.unpack(h)
            n = T * nkv * hd
            k = np.frombuffer(f.read(n * 4), dtype=np.float32).reshape(T, nkv, hd).copy()
            v = np.frombuffer(f.read(n * 4), dtype=np.float32).reshape(T, nkv, hd).copy()
            layers.append((layer, k, v))

    print(f"{'layer':>5} {'cos K':>7} {'cos V':>7} {'|m| K 4k':>9} {'|m| K v1':>9} {'|m| V 4k':>9} {'|m| V v1':>9} "
          f"{'MSE K 4k%':>10} {'MSE K v1%':>10} {'MSE V 4k%':>10} {'MSE V v1%':>10}")
    for layer, k, v in layers:
        row = {}
        for name, y in (("K", k), ("V", v)):
            blocks = y.reshape(y.shape[0], y.shape[1], y.shape[2] // 32, 32)
            nb = y.shape[2] // 32
            a = t4k[layer][0 if name == "K" else 1].ravel()
            b = tv1[layer][0 if name == "K" else 1].ravel()
            cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
            none = float(q4u_ls_block_mse(blocks).mean())
            for key, tab in (("4k", t4k), ("v1", tv1)):
                src = KCT.fwht(tab[layer][0 if name == "K" else 1]).reshape(y.shape[1], nb, 32)
                row[f"{name}_{key}"] = 100 * (float(q4u_ls_block_mse(blocks - src[None]).mean()) / none - 1)
            row[f"cos_{name}"] = cos
            row[f"n4k_{name}"] = float(np.linalg.norm(a))
            row[f"nv1_{name}"] = float(np.linalg.norm(b))
        print(f"{layer:5d} {row['cos_K']:7.3f} {row['cos_V']:7.3f} {row['n4k_K']:9.2f} {row['nv1_K']:9.2f} "
              f"{row['n4k_V']:9.2f} {row['nv1_V']:9.2f} {row['K_4k']:+10.2f} {row['K_v1']:+10.2f} "
              f"{row['V_4k']:+10.2f} {row['V_v1']:+10.2f}")
    print()
    for name in ("K", "V"):
        c = np.array([float(t4k[l][0 if name == "K" else 1].ravel() @ tv1[l][0 if name == "K" else 1].ravel()
                           / (np.linalg.norm(t4k[l][0 if name == "K" else 1].ravel())
                              * np.linalg.norm(tv1[l][0 if name == "K" else 1].ravel()))) for l, _, _ in layers])
        print(f"{name}: cosine between the cwe-4k and the v1 table, per layer: mean {c.mean():.3f} "
              f"(min {c.min():.3f}, max {c.max():.3f})")


if __name__ == "__main__":
    main()
