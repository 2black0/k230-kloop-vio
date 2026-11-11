#!/usr/bin/env python3
"""Recall@1 and mAP of K230 VPR descriptors (numpy only).

    python3 scripts/vpr_metrics.py <out dir with <set>/desc.npy> [data/vpr/gt.npz]

Each query ranks its candidates by cosine similarity; R@1 = top-1 is a positive, AP over all positives of the query.
Reported as in the paper: in-domain (22 EuRoC/TUM-VI sequences pooled), KITTI (mean of 00/05/06/07), LoopDB.
Writes <out dir>/metrics.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

KITTI = ["kitti00", "kitti05", "kitti06", "kitti07"]


def r1_map(desc: np.ndarray, gt, name: str) -> tuple[float, float]:
    d = desc / np.linalg.norm(desc, axis=1, keepdims=True)
    q, cp, ci, pp, pi = (gt[f"{name}_{k}"] for k in ("q", "cptr", "cidx", "pptr", "pidx"))
    r1 = ap = 0.0
    for n, qi in enumerate(q):
        cands, pos = ci[cp[n]:cp[n + 1]], pi[pp[n]:pp[n + 1]]
        hit = np.isin(cands[np.argsort(-(d[cands] @ d[qi]))], pos)
        r1 += hit[0]
        ap += np.sum(np.cumsum(hit) / np.arange(1, len(hit) + 1) * hit) / len(pos)
    return 100 * r1 / len(q), 100 * ap / len(q)


def main() -> None:
    out = Path(sys.argv[1])
    gt = np.load(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "data/vpr/gt.npz")
    m = {s: r1_map(np.load(out / s / "desc.npy").astype(np.float32), gt, s) for s in ["indomain", *KITTI, "loopdb"]}
    res = {"indomain_r1": m["indomain"][0], "indomain_map": m["indomain"][1],
           "kitti_r1": float(np.mean([m[k][0] for k in KITTI])), "kitti_map": float(np.mean([m[k][1] for k in KITTI])),
           "loopdb_r1": m["loopdb"][0], "loopdb_map": m["loopdb"][1]}
    for s in m:
        lat = out / s / "lat.csv"
        if lat.exists():
            res[f"{s}_kpu_ms"] = float(np.loadtxt(lat, delimiter=",", skiprows=1, usecols=2).mean())
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: round(v, 2) for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
