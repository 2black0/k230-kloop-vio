#!/usr/bin/env python3
"""Rebuild models/kloop-vio.kmodel: BoQ distillation of the ShuffleNetV2-0.5x student, ONNX export, INT8 quantization.

    python3 models/make_kmodel.py train [--data ~/dataset]          # PyTorch + CUDA: caches, teacher, distillation, ONNX
    DOTNET_ROOT=~/.dotnet <nncase-2.11 python> models/make_kmodel.py quantize [--data ~/dataset]   # -> INT8 kmodel

Recipe (paper Sec. 4): teacher BoQ-DINOv2 (12288-D, 322x322); student ShuffleNetV2-0.5x (ImageNet init, seed-0 random
256-D projection, GAP); loss = KL between teacher and student in-batch similarity distributions (tau 0.05), 32 anchors
with 3 teacher nearest neighbours each; AdamW (head 1e-3, backbone 1e-4), OneCycle, 8 epochs, seed 2, bf16; checkpoint
with the best Recall@1 on KITTI 02 (held out). PTQ: nncase 2.11, uint8 weights and activations, KLD, 80 pool images.
Every step writes into models/work/ and is skipped when its output exists. On an RTX 4060 Ti with PyTorch 2.13 + CUDA 13
the outputs are byte-identical to the paper's: student.pth 69f71dfa, kloop-vio.onnx a3c69126, kloop-vio.kmodel a12e02c8.

--data layout: TUM-VI-256/magistrale{1..6}_256x256/mav0/cam0/data/*.png, kitti/{sequences,poses}/ (00-10),
ADVIO/.cache_225x400_fullrate/advio-02/images/*.png, uma-vi/<group>/<seq>/cam2/data/*.png, megadepth/**/*.jpg.
"""
import argparse
import glob
import hashlib
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
BOQ_URL, BOQ_COMMIT = "https://github.com/amaralibey/Bag-of-Queries", "1a4965ea7dfd9bd0dd846adf7a0e430f68101d12"
SEED, EPOCHS, BATCH, NEIGH, MIN_SEP, TAU = 2, 8, 32, 3, 30, 0.05
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
EXPECTED = {"student.pth": "69f71dfaf0ab419fd891644ca6d05482", "kloop-vio.onnx": "a3c69126decc1828dc19d0faaa557c1a",
            "kloop-vio.kmodel": "a12e02c8583c2f02867fb47eb7c74c1d"}


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def report(p: Path) -> None:
    print(f"{p.name}: md5 {md5(p)} (paper {EXPECTED[p.name]})", flush=True)


# ----------------------------------------------------------------------------- data
def pool_frames(D: Path) -> list:
    """Training pool, in a fixed order: (path, downscale, sequence, frame index). No evaluation sequence is used."""
    items = []
    for i in range(1, 7):
        fs = sorted(glob.glob(f"{D}/TUM-VI-256/magistrale{i}_256x256/mav0/cam0/data/*.png"))[::10]
        items += [(f, 1, f"mag{i}", k) for k, f in enumerate(fs)]
    for s in ["01", "03", "04", "09", "10"]:
        fs = sorted(glob.glob(f"{D}/kitti/sequences/{s}/image_0/*.png"))[::2]
        items += [(f, 2, f"kitti{s}", k) for k, f in enumerate(fs)]
    fs = sorted(glob.glob(f"{D}/ADVIO/.cache_225x400_fullrate/advio-02/images/*.png"))[::4]
    items += [(f, 1, "advio02", k) for k, f in enumerate(fs)]
    for d in sorted(glob.glob(f"{D}/uma-vi/*/*/cam2/data")):
        fs = sorted(glob.glob(f"{d}/*.png"))[::15]
        items += [(f, 1, "uma-" + d.split("/")[-3], k) for k, f in enumerate(fs)]
    fs = sorted(glob.glob(f"{D}/megadepth/**/*.jpg", recursive=True))
    items += [(f, 1, f"md{k}", 0) for k, f in enumerate(fs)]
    return items


def kitti02(D: Path) -> dict:
    """Validation set: queries with a revisit <= 5 m away, candidates more than 30 s apart."""
    d = D / "kitti/sequences/02"
    pos = np.loadtxt(D / "kitti/poses/02.txt").reshape(-1, 3, 4)[:, :, 3]
    t = np.loadtxt(d / "times.txt")
    rows = []
    for q in range(len(pos)):
        cand = np.abs(t - t[q]) > 30.0
        pm = (np.linalg.norm(pos - pos[q], axis=1) <= 5.0) & cand
        if pm.any():
            rows.append((q, np.where(cand)[0], np.where(pm)[0]))
    return dict(frames=[str(d / "image_0" / f"{i:06d}.png") for i in range(len(pos))], rows=rows)


def _load(args):
    path, scale, size = args
    img = cv2.imread(path)
    h, w = img.shape[:2]
    img = cv2.resize(img, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), (size, size), interpolation=cv2.INTER_LINEAR)


def images(name: str, frames: list, scales: list, size: int) -> np.ndarray:
    """uint8 RGB cache, decoded once on all cores."""
    p = WORK / f"{name}_{size}.npy"
    if not p.exists():
        with Pool(os.cpu_count()) as pool:
            np.save(p, np.stack(pool.map(_load, [(f, s, size) for f, s in zip(frames, scales)], chunksize=32)))
    return np.load(p, mmap_mode="r")


# ----------------------------------------------------------------------------- model
def student():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models

    class ShuffleNetV2_05x_256(nn.Module):
        def __init__(self):
            super().__init__()
            base = models.shufflenet_v2_x0_5(weights=models.ShuffleNet_V2_X0_5_Weights.DEFAULT)
            self.conv1, self.maxpool = base.conv1, base.maxpool
            self.stage2, self.stage3, self.stage4, self.conv5 = base.stage2, base.stage3, base.stage4, base.conv5
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(1024, 256, bias=False)

        def forward(self, x):
            x = self.conv5(self.stage4(self.stage3(self.stage2(self.maxpool(self.conv1(x))))))
            return F.normalize(self.fc(self.pool(x).flatten(1)), p=2, dim=-1)

    set_seed(0)   # the 256-D projection is the seed-0 random init of the undistilled baseline
    return ShuffleNetV2_05x_256()


def set_seed(seed: int) -> None:
    import random
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


def to_input(u8):
    """uint8 NHWC -> ImageNet-normalized float NCHW."""
    import torch
    x = u8.permute(0, 3, 1, 2).float() / 255.0
    m, s = torch.tensor(MEAN).view(1, 3, 1, 1).to(x.device), torch.tensor(STD).view(1, 3, 1, 1).to(x.device)
    return ((x - m) / s).contiguous(memory_format=torch.channels_last)


def augment(u8, g):
    """Brightness and contrast in [0.7, 1.3] per image."""
    import torch
    x = u8.permute(0, 3, 1, 2).float() / 255.0
    n = x.shape[0]
    b = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.7, 1.3, generator=g)
    c = torch.empty(n, 1, 1, 1, device=x.device).uniform_(0.7, 1.3, generator=g)
    mu = x.mean(dim=(1, 2, 3), keepdim=True)
    x = ((x * b - mu * b) * c + mu * b).clamp(0, 1)
    m, s = torch.tensor(MEAN).view(1, 3, 1, 1).to(x.device), torch.tensor(STD).view(1, 3, 1, 1).to(x.device)
    return ((x - m) / s).contiguous(memory_format=torch.channels_last)


# ----------------------------------------------------------------------------- train
def train(D: Path) -> None:
    import torch
    import torch.nn.functional as F
    dev = torch.device("cuda")
    items, val = pool_frames(D), kitti02(D)
    print(f"pool {len(items)} images (paper 15458), val {len(val['frames'])} frames / {len(val['rows'])} queries", flush=True)

    # 1. teacher descriptors (BoQ-DINOv2, 322x322)
    tpath = WORK / "teacher.npy"
    if not tpath.exists():
        repo = WORK / "Bag-of-Queries"
        if not repo.exists():
            subprocess.run(["git", "clone", "-q", BOQ_URL, str(repo)], check=True)
            subprocess.run(["git", "-C", str(repo), "checkout", "-q", BOQ_COMMIT], check=True)
        t = torch.hub.load(str(repo), "get_trained_boq", source="local", backbone_name="dinov2", output_dim=12288)
        t = t.to(dev).eval()
        arr = images("pool", [i[0] for i in items], [i[1] for i in items], 322)
        out = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(arr), 64):
                y = t(to_input(torch.from_numpy(np.asarray(arr[i:i + 64])).to(dev)))
                y = y[0] if isinstance(y, (tuple, list)) else y
                out.append(F.normalize(y.float(), dim=-1).half().cpu())
        np.save(tpath, torch.cat(out).numpy())
        del t

    # 2. distillation
    spath = WORK / "student.pth"
    if not spath.exists():
        torch.backends.cudnn.benchmark = True
        m = student().to(dev).to(memory_format=torch.channels_last)
        set_seed(SEED)
        val_arr = images("val", val["frames"], [2] * len(val["frames"]), 224)

        @torch.no_grad()
        def val_r1() -> float:
            m.eval()
            d = []
            for i in range(0, len(val_arr), 256):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    y = m(to_input(torch.from_numpy(np.asarray(val_arr[i:i + 256])).to(dev)))
                d.append(F.normalize(y.float(), dim=-1).cpu().numpy())
            d = np.vstack(d)
            return 100 * np.mean([np.isin(c[np.argsort(-(d[c] @ d[q]))][0], p) for q, c, p in val["rows"]])

        pool_u8 = torch.from_numpy(np.asarray(images("pool", [i[0] for i in items], [i[1] for i in items], 224))).pin_memory()
        tdesc = F.normalize(torch.from_numpy(np.load(tpath)).to(dev).float(), dim=-1)
        # teacher neighbours, excluding frames of the same sequence closer than MIN_SEP
        seq = torch.tensor(np.unique([it[2] for it in items], return_inverse=True)[1], device=dev)
        fi = torch.tensor([it[3] for it in items], device=dev)
        knn = []
        for i in range(0, len(tdesc), 2048):
            s = tdesc[i:i + 2048] @ tdesc.T
            s[(seq[i:i + 2048, None] == seq[None]) & ((fi[i:i + 2048, None] - fi[None]).abs() < MIN_SEP)] = -2
            knn.append(s.topk(10, dim=1).indices)
        knn = torch.cat(knn)

        def rkd(zs, zt):   # KL(teacher || student) over in-batch similarity rows, self-similarity excluded
            eye = torch.eye(zs.shape[0], dtype=torch.bool, device=zs.device)
            ss, st = (zs @ zs.T / TAU).masked_fill(eye, -1e4), (zt @ zt.T / TAU).masked_fill(eye, -1e4)
            return F.kl_div(F.log_softmax(ss, 1), F.log_softmax(st, 1), log_target=True, reduction="batchmean")

        opt = torch.optim.AdamW([{"params": m.fc.parameters(), "lr": 1e-3},
                                 {"params": [p for n, p in m.named_parameters() if not n.startswith("fc.")], "lr": 1e-4}],
                                weight_decay=1e-4)
        spe = len(items) // BATCH
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-3, 1e-4], total_steps=EPOCHS * spe, pct_start=0.05)
        g = torch.Generator(device=dev).manual_seed(SEED)
        best = (val_r1(), 0)
        torch.save(m.state_dict(), spath)
        print(f"epoch 0: val R@1 {best[0]:.2f}", flush=True)
        for ep in range(1, EPOCHS + 1):
            m.train()
            order, tot = torch.randperm(len(items), device=dev, generator=g), 0.0
            for b in range(spe):
                anc = order[b * BATCH:(b + 1) * BATCH]
                nb = knn[anc].gather(1, torch.randint(0, knn.shape[1], (BATCH, NEIGH), device=dev, generator=g))
                idx = torch.cat([anc[:, None], nb], 1).flatten()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zs = m(augment(pool_u8[idx.cpu()].to(dev, non_blocking=True), g))
                loss = rkd(zs.float(), tdesc[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sch.step()
                tot += loss.item()
            r1 = val_r1()
            print(f"epoch {ep}: loss {tot / spe:.4f}, val R@1 {r1:.2f}", flush=True)
            if r1 > best[0]:
                best = (r1, ep)
                torch.save(m.state_dict(), spath)
        print(f"best epoch {best[1]} (paper 6), val R@1 {best[0]:.2f} (paper 75.65)", flush=True)
    report(spath)

    # 3. ONNX (1x3x224x224, opset 12)
    opath = WORK / "kloop-vio.onnx"
    if not opath.exists():
        m = student().eval()
        m.load_state_dict(torch.load(spath, map_location="cpu", weights_only=True))
        torch.onnx.export(m, torch.randn(1, 3, 224, 224), str(opath), opset_version=12, dynamo=False,
                          do_constant_folding=True, input_names=["input"], output_names=["output"])
    report(opath)


# ----------------------------------------------------------------------------- quantize
def quantize(D: Path) -> None:
    import nncase

    def prep(p):
        img = cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_LINEAR)
        return np.transpose((img.astype(np.float32) / 255.0 - MEAN) / STD, (2, 0, 1))[None].astype(np.float32)

    def pick(pat, n):
        fs = sorted(glob.glob(pat))
        return fs[:: max(1, len(fs) // n)][:n]

    calib = (pick(f"{D}/TUM-VI-256/magistrale1_256x256/mav0/cam0/data/*.png", 30)
             + pick(f"{D}/uma-vi/indoor-outdoor/long-walk-eng/cam2/data/*.png", 25)
             + pick(f"{D}/ADVIO/.cache_225x400_fullrate/advio-02/images/*.png", 25))
    assert len(calib) == 80, f"{len(calib)} calibration images, expected 80"
    onnx, out = WORK / "kloop-vio.onnx", WORK / "kloop-vio.kmodel"
    co = nncase.CompileOptions()
    co.target, co.dump_dir, co.input_file = "k230", str(WORK / "nncase_dump"), str(onnx)
    c = nncase.Compiler(co)
    c.import_onnx(onnx.read_bytes(), nncase.ImportOptions())
    ptq = nncase.PTQTensorOptions()
    data = [[prep(p)] for p in calib]
    ptq.samples_count = len(data)
    ptq.set_tensor_data(data)
    ptq.quant_type, ptq.w_quant_type = "uint8", "uint8"
    ptq.calibrate_method, ptq.finetune_weights_method = "Kld", "NoFineTuneWeights"
    c.use_ptq(ptq)
    c.compile()
    out.write_bytes(c.gencode_tobytes())
    report(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train", "quantize"])
    ap.add_argument("--data", type=Path, default=Path.home() / "dataset")
    a = ap.parse_args()
    WORK.mkdir(exist_ok=True)
    {"train": train, "quantize": quantize}[a.step](a.data.expanduser())
