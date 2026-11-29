"""How big is the centering offset C?

Table (channel space) against the cells it is meant to remove:
  * |m| per channel (RMS and median) and the cells' own RMS per channel -> how much of the signal C is
  * in the rotated domain (what the writer sees): the offset's share of the block's range (max |x| over
    32 channels), i.e. how much of the quantizer's step the bias used to eat
Two texts: the table's own (cwe-4k) and the 128K evaluation text's first slice.
"""
import struct
import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
import kv_center_table as KCT

TABLE = r"C:\Users\krone\git\q4u32-stabilize\docs\bench-results\2026-11-28-q4u32w-centering-tail\center-table.bin"
DUMPS = {
    "cwe-4k (the table's own text)": r"C:\Users\krone\git\Strata-data\bench\2026-11-28-q4u32w-centering-tail\dump-4k.bin",
    "cwe-128k t1 (first 4095 tokens)": r"C:\Users\krone\git\Strata-data\bench\2026-11-28-q4u32w-centering-tail\dump-128k-slice.bin",
}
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


def main():
    table = read_table(TABLE)
    for label, path in DUMPS.items():
        layers = read_dump(path)
        print(f"=== {label}")
        print(f"{'layer':>5} {'':<2} {'|m| med':>9} {'|m| rms':>9} {'cell rms':>9} {'C/signal':>9} "
              f"{'block range':>12} {'C/range':>9}")
        rows = []
        for layer, k, v in layers:
            for name, y in (("K", k), ("V", v)):
                m = table[layer][0 if name == "K" else 1]          # channel space [nkv, hd]
                x = KCT.fwht(y)                                   # channel space cells
                sig_head = np.sqrt((x ** 2).mean(axis=(0, 2)))      # per KV head: the cells' own RMS
                mrms = np.sqrt((m ** 2).mean(axis=1))             # per head RMS of the offset
                ratio = float(np.mean(mrms / np.maximum(sig_head, 1e-9)))
                med = float(np.median(np.abs(m)))
                # the rotated domain: the block's range (max |x| over 32 channels) and the offset's share
                h = KCT.fwht(m)                                    # [nkv, hd] rotated offset
                blocks = y.reshape(y.shape[0], y.shape[1], y.shape[2] // 32, 32)
                blk_max = np.abs(blocks).max(axis=-1).mean()       # mean block max over the cells
                hb = h.reshape(y.shape[1], y.shape[2] // 32, 32)
                share = float(np.mean(np.abs(hb).max(axis=-1) / np.maximum(blk_max, 1e-9)))
                rows.append((name, ratio, share))
                print(f"{layer:5d} {name:<2} {med:9.3f} {float(mrms.mean()):9.3f} "
                      f"{float(sig_head.mean()):9.3f} {100*ratio:8.1f}% {float(blk_max):12.3f} {100*share:8.1f}%")
        for name in ("K", "V"):
            r = np.array([x[1] for x in rows if x[0] == name])
            s = np.array([x[2] for x in rows if x[0] == name])
            print(f"  {name}: C/signal {100*r.mean():.1f}% (min {100*r.min():.1f}%, max {100*r.max():.1f}%), "
                  f"C/block range {100*s.mean():.1f}% (max {100*s.max():.1f}%)")
        print()


if __name__ == "__main__":
    main()
