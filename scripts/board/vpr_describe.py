#!/usr/bin/env python3
"""On-board descriptor extraction for the VPR campaign (runs on the K230, nncaseruntime 2.11).

    python3 vpr_describe.py --kmodel m.kmodel --set-dir <dir with 000000.png ...> --out <dir>

Preprocessing is identical to scripts/vpr_campaign.py: the staged PNG is already at deployment resolution
(KITTI half, LoopDB quarter, INTER_AREA on the host), then BGR->RGB, 224x224 INTER_LINEAR, ImageNet normalization.
Writes desc.npy (raw KPU output, float32), lat.csv (per image: read+preprocess ms, KPU ms, total ms) and meta.json.
Metrics are computed on the host with the same code as the host campaign.
"""

import argparse
import hashlib
import json
import os
import time

import cv2
import numpy as np
import nncaseruntime as nn

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def rss_mb():
    """Peak resident set size of this process (VmHWM)."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmodel", required=True)
    ap.add_argument("--set-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    kb = open(a.kmodel, "rb").read()
    interp = nn.Interpreter()
    interp.load_model(kb)
    files = sorted(f for f in os.listdir(a.set_dir) if f.endswith(".png"))

    def prep(p):
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        return np.ascontiguousarray(np.transpose((img - MEAN) / STD, (2, 0, 1))[None])

    def infer(x):
        interp.set_input_tensor(0, nn.RuntimeTensor.from_numpy(x))
        interp.run()
        return interp.get_output_tensor(0).to_numpy()[0].astype(np.float32)

    x0 = prep(os.path.join(a.set_dir, files[0]))
    for _ in range(a.warmup):
        infer(x0)
    desc, rows = [], []
    t_start = time.perf_counter()
    for f in files:
        t0 = time.perf_counter()
        x = prep(os.path.join(a.set_dir, f))
        t1 = time.perf_counter()
        desc.append(infer(x))
        t2 = time.perf_counter()
        rows.append(f"{f},{(t1 - t0) * 1e3:.3f},{(t2 - t1) * 1e3:.3f},{(t2 - t0) * 1e3:.3f}")
    wall = time.perf_counter() - t_start
    np.save(os.path.join(a.out, "desc.npy"), np.stack(desc))
    with open(os.path.join(a.out, "lat.csv"), "w") as fh:
        fh.write("file,prep_ms,kpu_ms,total_ms\n" + "\n".join(rows) + "\n")
    meta = dict(kmodel=a.kmodel, kmodel_md5=hashlib.md5(kb).hexdigest(), set_dir=a.set_dir, n=len(files),
                wall_s=wall, peak_rss_mb=rss_mb(), date=time.strftime("%Y-%m-%dT%H:%M:%S"), host=os.uname().nodename)
    with open(os.path.join(a.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
