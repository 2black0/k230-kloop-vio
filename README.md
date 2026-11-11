# KLoop-VIO
## Learned Loop Closure for Filter-Based Visual–Inertial Odometry on an Embedded Neural Processing Unit

**Authors:** Ardy Seto Priambodo, Djoko Purwanto, and Ronny Mardiyanto from *Institut Teknologi Sepuluh Nopember (ITS)*; Kai-Yi Wong from *National Sun Yat-sen University (NSYSU)*.

<p align="center">
  <img src="figures/k230-hardware.png" width="38%" alt="Kendryte K230 setup" />
  <img src="figures/KLoop-VIO-architecture-online.png" width="17%" alt="KLoop-VIO online architecture" />
  <img src="figures/video-snapshot.png" width="36%" alt="Live loop closure on the K230 (EuRoC V1_02)" />
</p>

KLoop-VIO is a loop-closure pipeline for the equivariant filter [EqVIO](https://github.com/pvangoor/eqvio). It runs on one 1.6 GHz XuanTie C908 RISC-V core and the KPU (neural processing unit) of the Canaan Kendryte K230.

**Features:**
- **Distilled VPR descriptor on the KPU:** a 0.6 M-parameter ShuffleNetV2, distilled from BoQ by matching in-batch similarity distributions and quantized to INT8. Inference takes 8.6 ms on the KPU, versus 2.8 s on the CPU.
- **Geometric verification on the CPU:** each candidate is checked by PnP against triangulated points and the filter's active landmarks.
- **Robust pose graph:** loop constraints are weighted by covariances derived from the verification geometry.
- **Online on the same core as EqVIO:** loop closure runs live alongside the 20 Hz VIO, with no persistent map.

On 22 EuRoC and TUM-VI sequences, the loop closer:
- reduces final-trajectory error on all 17 fully ground-truthed sequences, by **59.7% in the median**;
- reduces the error of the pose published at each instant by **27.5%**;
- cuts the median corridor closure error from **3.61 m to 0.72 m**.

The INT8 descriptor reaches **84.9% mean Recall@1** on four KITTI sequences. Corrections arrive with a median latency of 0.6 s, EqVIO keeps P95 frame times below 39 ms, and the summed memory peaks stay below 111 MB.

**Video Demonstration:**

<div align="center">
  <a href="figures/k230-video.mp4">
    <img src="figures/k230-video.gif" alt="KLoop-VIO running live on the Kendryte K230" width="85%" />
  </a>
  <p><em>Live board runs replayed in Rerun: EuRoC V1_02 and MH_05, TUM-VI room2 and corridor2. Click the animation to play the full video.</em></p>
</div>

**Related Manuscript:**
* **Learned loop closure for filter-based visual–inertial odometry on an embedded neural processing unit**, Ardy Seto Priambodo, Kai-Yi Wong, Djoko Purwanto, Ronny Mardiyanto.

---

## 1. Structure

```text
k230-kloop-vio/
├── vio/                      # EqVIO as built for the board (k230-vio@45d0b33 + per-write flush patch)
│   ├── src/  include/  libs/  external/
│   └── CMakeLists.txt
├── loop_closer/              # loop closer: VPR on the KPU, PnP verification, robust pose graph
│   ├── k230_loop_closer_main.cpp
│   └── k230_viz_dump.h
├── third_party/eigen3/       # Eigen 3.4.0 headers used for the paper binary
├── models/
│   ├── kloop-vio.kmodel           # INT8 VPR student (nncase 2.11)
│   └── make_kmodel.py             # distillation + INT8 quantization that produce it
├── configs/
│   ├── euroc.yaml  tumvi.yaml     # EqVIO configs
│   └── seq/<seq>.env              # exact VIO + loop-closer flags of the 22 paper runs
├── scripts/
│   ├── build.sh                   # cross-build eqvio_opt + k230_loop_closer
│   ├── run-vio-lc.sh              # VIO + live loop closure on the board (host-driven, adb)
│   ├── run-vpr.sh                 # VPR descriptors on the KPU + R@1 / mAP
│   ├── vpr_metrics.py
│   └── board/                     # pushed to the board by the run scripts
└── figures/                       # hardware, architecture, snapshot, GIF, video
```

---

## 2. Prerequisites

### 2.1 Host Environment
- Ubuntu 22.04 LTS (x86_64), CMake 4.x, curl, adb, python3 + numpy.
  - Ubuntu's CMake 3.22 adds `-latomic`, which changes the EqVIO binary.
- Only to rebuild the VPR model (Section 3):
  - a CUDA GPU with PyTorch + torchvision and OpenCV for Python;
  - nncase 2.11 with `nncase_kpu`, in its own Python environment.

### 2.2 Canaan Kendryte K230
- Xuantie GCC 14.1.1 toolchain (`/opt/toolchain/Xuantie-900-gcc-linux-6.6.0-glibc-x86_64-V3.0.2`, or set `K230_TC`).
- A `k230_linux_sdk` built once (`K230_SDK`); its sysroot provides OpenCV 4.10, yaml-cpp and Eigen.
- Board: K230 CanMV Linux image with Python 3.13, `nncaseruntime` 2.11, numpy and OpenCV 4.10. About 1 GB must be free in `/root`.

---

## 3. VPR Model (Distillation and Quantization)

`models/kloop-vio.kmodel` is included. To rebuild it:

```bash
python3 models/make_kmodel.py train                      # PyTorch + CUDA: BoQ teacher, distillation, ONNX
DOTNET_ROOT=~/.dotnet <nncase-2.11-python> models/make_kmodel.py quantize    # INT8 kmodel
```

- **Distillation:** a ShuffleNetV2-0.5x student (256-D) learns the in-batch similarity distribution of BoQ-DINOv2 on a pool of 15,458 images (TUM-VI magistrale, KITTI 01/03/04/09/10, ADVIO-02, UMA-VI, MegaDepth). Training runs 8 epochs with seed 2, and the checkpoint is chosen by Recall@1 on KITTI 02.
- **Quantization:** nncase 2.11 PTQ to INT8 (uint8, KLD calibration on 80 pool images).
- **Outputs:** everything goes to `models/work/`. The datasets are read from `--data` (default `~/dataset`).

---

## 4. Build

```bash
K230_SDK=/path/to/k230_linux_sdk bash scripts/build.sh
```

This writes `build/eqvio_opt` and `build/k230_loop_closer`.

---

## 5. Run Experiments

The run scripts run on the host and drive the board over adb. Use `-s <serial>` to select a board. Finished items are skipped, so a run can be restarted.

### 5.1 VIO + Loop Closure (22 Sequences, Live)
```bash
bash scripts/run-vio-lc.sh all                       # or: bash scripts/run-vio-lc.sh MH_01_easy room1 corridor3
```
Each sequence is pushed, run live with EqVIO and the loop closer on the same core, and pulled to `results/vio-lc/<seq>/`.

### 5.2 VPR on the KPU (6 Eval Sets)
```bash
bash scripts/run-vpr.sh
```
The descriptors are pulled to `results/vpr/<set>/`, and `scripts/vpr_metrics.py` writes `results/vpr/metrics.json`.

---

Thanks to [EqVIO](https://github.com/pvangoor/eqvio), [BoQ](https://github.com/amaralibey/Bag-of-Queries) and [nncase](https://github.com/kendryte/nncase).
