"""Is the per-channel mean spike-driven or a real constant?  (decides what (c) should be)

Per (layer, head, channel): the mean over tokens, the median over tokens, the 10-90 % trimmed mean,
and the excess mean - median.  Then the block MSE with each variant's table, on the table's own text and
on the 128K slice.
"""
import struct
import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
import kv_center_table as KCT

DUMPS = {
    "cwe-4k (the table's own text)": r"C:\Users\krone\git\Strata-data\bench\2026-11-28-q4u32w-centering-tail\dump-4k.bin",
    "cwe-128k t1 (first 4095 tokens)": r"C:\Users\krone\git\Strata-data\bench\2026-11-28-q4u32w-centering-tail\dump-128k-slice.bin",
}
HDR = struct.Struct("<iiqiiii")


def read_dump(path):
    layers = []
    with open(path, "rb") as f:
        while True:
            h = f.read(HDR.size)
            if len(h) < HDR.size:
                break
            magic, layer, p0, T, nkv, hd, _ = HDR.unpack(h)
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


def stats(x):
    """x: [T, nkv, hd] -> per (head, channel) mean / median / trimmed mean / excess."""
    T = x.shape[0]
    mean = x.mean(axis=0)
    med = np.median(x, axis=0)
    srt = np.sort(x, axis=0)
    lo, hi = T // 10, T - T // 10
    trim = srt[lo:hi].mean(axis=0)
    return mean, med, trim, mean - trim


def main():
    for label, path in DUMPS.items():
        layers = read_dump(path)
        print(f"=== {label}   (T = {layers[0][1].shape[0]})")
        print(f"{'layer':>5} {'':<2} {'|mean| med':>11} {'|median| med':>13} {'ratio':>6} {'|excess| med':>13} "
              f"{'MSE none':>9} {'MSE mean':>9} {'MSE median':>11} {'MSE trim':>9} {'MSE excess':>11}")
        agg = {k: [] for k in ("mean", "median", "trim", "excess")}
        for layer, k, v in layers:
            row = {}
            for name, y in (("K", k), ("V", v)):
                x = KCT.fwht(y)                       # channel space
                mean, med, trim, exc = stats(x)
                blocks = y.reshape(y.shape[0], y.shape[1], y.shape[2] // 32, 32)
                nb = y.shape[2] // 32
                base = float(q4u_ls_block_mse(blocks).mean())
                for key, off in (("mean", mean), ("median", med), ("trim", trim), ("excess", exc)):
                    h = KCT.fwht(off).reshape(y.shape[1], nb, 32)
                    e = float(q4u_ls_block_mse(blocks - h[None]).mean())
                    row[f"{name}_{key}"] = 100 * (e / base - 1)
                row[f"{name}_none"] = base
                row[f"{name}_ratio"] = float(np.median(np.abs(mean)) / max(np.median(np.abs(med)), 1e-9))
                row[f"{name}_exmed"] = float(np.median(np.abs(exc)))
            for key in agg:
                agg[key].append(row[f"K_{key}"] if key != "excess" else row["K_excess"])
            print(f"{layer:5d} {'K':<2} {'':>11} {'':>13} {row['K_ratio']:6.2f} {row['K_exmed']:13.3f} "
                  f"{row['K_none']:9.6f} {row['K_mean']:+9.2f} {row['K_median']:+11.2f} {row['K_trim']:+9.2f} "
                  f"{row['K_excess']:+11.2f}")
            print(f"{'':5} {'V':<2} {'':>11} {'':>13} {row['V_ratio']:6.2f} {row['V_exmed']:13.3f} "
                  f"{row['V_none']:9.6f} {row['V_mean']:+9.2f} {row['V_median']:+11.2f} {row['V_trim']:+9.2f} "
                  f"{row['V_excess']:+11.2f}")
        for key, label in (("mean", "K: mean"), ("median", "K: median"), ("trim", "K: trimmed 10-90"),
                            ("excess", "K: excess mean-median")):
            a = np.array(agg[key])
            print(f"  {label:26s} mean {a.mean():+.2f}%  min {a.min():+.2f}%  max {a.max():+.2f}%")
        print()


if __name__ == "__main__":
    main()
