"""Must the calibration differ per layer?  The per-layer table against a layer-mean table.

Splits the dump's positions into halves, builds the per-(layer, head, channel) offsets from half A and
evaluates the kUniformLs writer on half B (out-of-sample on positions) with:
  none    no centering
  layer   the per-layer offsets from A
  shared  the mean of those offsets over the layers, applied to every layer
  oracle  the offsets from B (in-sample, an upper bound)
"""
from pathlib import Path

import struct
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
import kv_center_table as KCT

DUMP = r"C:\Users\krone\git\Strata-data\bench\2026-11-28-q4u32w-centering-tail\dump-4k.bin"
HDR = struct.Struct("<iiqiiii")


def read_dump(path):
    layers = []
    with open(path, "rb") as f:
        while True:
            h = f.read(HDR.size)
            if len(h) < HDR.size:
                break
            magic, layer, p0, T, nkv, hd, _ = HDR.unpack(h)
            assert magic == 0x51345042, hex(magic)
            n = T * nkv * hd
            k = np.frombuffer(f.read(n * 4), dtype=np.float32).reshape(T, nkv, hd).copy()
            v = np.frombuffer(f.read(n * 4), dtype=np.float32).reshape(T, nkv, hd).copy()
            layers.append((layer, k, v))
    return layers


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
    layers = read_dump(DUMP)
    half = layers[0][1].shape[0] // 2
    off = {}
    for name, i in (("K", 1), ("V", 2)):
        for layer, k, v in layers:
            y = k if name == "K" else v
            x = KCT.fwht(y)                              # the dump is H(x); H is its own inverse
            off[(name, layer)] = (KCT.fwht(x[:half].mean(axis=0)), KCT.fwht(x[half:].mean(axis=0)))
        off[("shared", name)] = np.mean([off[(name, l)][0] for l, _, _ in layers], axis=0)

    print(f"{'layer':>5} {'K none':>9} {'K layer':>9} {'K shared':>9} {'K d%':>7} {'K sh%':>7} "
          f"{'V none':>9} {'V layer':>9} {'V shared':>9} {'V d%':>7} {'V sh%':>7}")
    agg = {k: [] for k in ("K_d", "V_d", "K_sh", "V_sh")}
    for layer, k, v in layers:
        row = {}
        for name, y in (("K", k), ("V", v)):
            yb = y[half:]
            blocks = yb.reshape(yb.shape[0], yb.shape[1], yb.shape[2] // 32, 32)
            nb = y.shape[2] // 32
            hA, hB = off[(name, layer)]
            sh = off[("shared", name)]
            row[f"{name}_none"] = float(q4u_ls_block_mse(blocks).mean())
            row[f"{name}_layer"] = float(q4u_ls_block_mse(blocks - hA.reshape(y.shape[1], nb, 32)[None]).mean())
            row[f"{name}_shared"] = float(q4u_ls_block_mse(blocks - sh.reshape(y.shape[1], nb, 32)[None]).mean())
        kd = 100 * (row["K_layer"] / row["K_none"] - 1)
        vd = 100 * (row["V_layer"] / row["V_none"] - 1)
        ksh = 100 * (row["K_shared"] / row["K_layer"] - 1)
        vsh = 100 * (row["V_shared"] / row["V_layer"] - 1)
        agg["K_d"].append(kd); agg["V_d"].append(vd); agg["K_sh"].append(ksh); agg["V_sh"].append(vsh)
        print(f"{layer:5d} {row['K_none']:9.6f} {row['K_layer']:9.6f} {row['K_shared']:9.6f} {kd:+7.2f} {ksh:+7.2f} "
              f"{row['V_none']:9.6f} {row['V_layer']:9.6f} {row['V_shared']:9.6f} {vd:+7.2f} {vsh:+7.2f}")
    print()
    for key, label in (("K_d", "per-layer C vs none, K"), ("V_d", "per-layer C vs none, V"),
                       ("K_sh", "shared vs per-layer, K"), ("V_sh", "shared vs per-layer, V")):
        a = np.array(agg[key])
        print(f"{label:28s} mean {a.mean():+.2f}%  min {a.min():+.2f}%  max {a.max():+.2f}%  "
              f"improving {int((a < 0).sum())}/{len(a)}")
    ks = np.array([off[("K", l)][0].ravel() for l, _, _ in layers])
    vs = np.array([off[("V", l)][0].ravel() for l, _, _ in layers])
    for name, arr in (("K", ks), ("V", vs)):
        mean = arr.mean(axis=0)
        res = np.linalg.norm(arr - mean, axis=1) / np.linalg.norm(arr, axis=1)
        cos = [float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
               for i, a in enumerate(arr) for b in arr[i + 1:]]
        print(f"table {name}: layer-vs-mean residual {res.mean()*100:.1f}%, pairwise cosine "
              f"min {min(cos):.3f} mean {sum(cos)/len(cos):.3f}")


if __name__ == "__main__":
    main()
