"""Point 6: does the error profile (D) and the bound drift along the context?

Four slices of the 128K text (offsets 0 / 32768 / 65536 / 126976), each with its own KV dump and query
second moment.  Per slice: the per-channel error variance (D) of the kUniformLs writer, the query
second moment (Q), and the two bounds from the survey's section 11.  Then the drift across slices and
across texts (cwe-4k, v1) of D.
"""
import struct
import sys

from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tools"))
import kv_center_table as KCT

D = r"C:\Users\krone\git\Strata-data\bench\2026-11-28-q4u32w-centering-tail"
HDR = struct.Struct("<iiqiiii")
SLICES = [0, 32768, 65536, 126976]
QSA = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]


def read_qsec(path):
    d = open(path, "rb").read()
    magic, version, layers, dim = struct.unpack_from("<4siii", d, 0)
    assert magic == b"STQS", magic
    off, out = 16, {}
    for l in range(layers):
        out[l] = np.frombuffer(d, dtype=np.float32, count=dim * dim, offset=off).reshape(dim, dim).copy()
        off += dim * dim * 4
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


def q4u_ls_block(x):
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


def profile(path):
    """-> {layer: {K: (var[256], Q), V: ...}} with the error variance per channel and the query matrix."""
    out = {}
    for layer, k, v in read_dump(path):
        row = {}
        for name, y in (("K", k), ("V", v)):
            blocks = y.reshape(y.shape[0], y.shape[1], y.shape[2] // 32, 32)
            err = (blocks - q4u_ls_block(blocks)).reshape(y.shape[0], y.shape[1], -1)
            row[name] = err.var(axis=0).mean(axis=0)
        out[layer] = row
    return out


def main():
    prof, qsec = {}, {}
    for off in SLICES:
        prof[off] = profile(D + rf"\dump-slice-{off}.bin")
        qsec[off] = read_qsec(D + rf"\qsec-slice-{off}.bin")
    print(f"{'layer':>5} {'':<2} {'D cos':>7} {'Q diag cos':>11} {'perm/cur':>9} {'vN/cur':>8} "
          f"{'perm/cur (slices spread)':>26}")
    agg = {k: [] for k in ("perm", "vn", "dcos", "qcos")}
    for layer in QSA:
        for name in ("K", "V"):
            ds = [prof[off][layer][name] for off in SLICES]
            cos_d = [float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
                     for i, a in enumerate(ds) for b in ds[i + 1:]]
            qd = [np.diag(qsec[off][layer]) for off in SLICES]
            cos_q = [float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
                     for i, a in enumerate(qd) for b in qd[i + 1:]]
            ratios_perm, ratios_vn = [], []
            for off in SLICES:
                Q = qsec[off][layer]
                var = prof[off][layer][name]
                qdd = np.diag(Q).copy()
                cur = float(np.sum(qdd * var))
                ratios_perm.append(float(np.sum(np.sort(qdd)[::-1] * np.sort(var))) / cur)
                lq = np.linalg.eigvalsh(Q)[::-1]
                ratios_vn.append(float(np.sum(lq * np.sort(var))) / cur)
            agg["perm"].extend(ratios_perm)
            agg["vn"].extend(ratios_vn)
            agg["dcos"].append(min(cos_d))
            agg["qcos"].append(min(cos_q))
            print(f"{layer:5d} {name:<2} {min(cos_d):7.3f} {min(cos_q):11.3f} "
                  f"{np.mean(ratios_perm):9.3f} {np.mean(ratios_vn):8.3f} "
                  f"{min(ratios_perm):13.3f}-{max(ratios_perm):.3f}")
    print()
    print(f"D (error profile) cosine between the four slices, per layer and tensor: min {min(agg['dcos']):.3f}")
    print(f"Q (query energy) diagonal cosine between the slices: min {min(agg['qcos']):.3f}")
    print(f"permutation bound: {100*np.mean(agg['perm']):.1f}% of the current value "
          f"(spread over slices {100*min(agg['perm']):.1f}-{100*max(agg['perm']):.1f}%)")
    print(f"von-Neumann bound: {100*np.mean(agg['vn']):.1f}% (spread {100*min(agg['vn']):.1f}-{100*max(agg['vn']):.1f}%)")
    print()
    # the cross-text drift of D: the 128K slice against cwe-4k and v1
    others = {"cwe-4k": D + r"\dump-4k.bin", "v1": r"C:\Users\krone\git\Strata-data\bench\2026-11-29-q4u32w-replication\dump-v1-all.bin"}
    for label, path in others.items():
        cos = []
        for layer, k, v in read_dump(path):
            if layer not in QSA:
                continue
            for name, y in (("K", k), ("V", v)):
                blocks = y.reshape(y.shape[0], y.shape[1], y.shape[2] // 32, 32)
                err = (blocks - q4u_ls_block(blocks)).reshape(y.shape[0], y.shape[1], -1)
                var = err.var(axis=0).mean(axis=0)
                a = prof[0][layer][name]
                cos.append(float(a @ var / (np.linalg.norm(a) * np.linalg.norm(var))))
        print(f"D cosine, 128K slice vs {label:8s}: mean {np.mean(cos):.3f} min {min(cos):.3f}")


if __name__ == "__main__":
    main()
