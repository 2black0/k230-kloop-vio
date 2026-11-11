#!/usr/bin/env bash
# Cross-build the two K230 binaries of KLoop-VIO into build/:
#   build/eqvio_opt          EqVIO (vio/), single-threaded data server, per-write flush of the CSV outputs
#   build/k230_loop_closer   loop closer (loop_closer/), KPU VPR through the board's Python + nncase runtime
# and print their md5 next to the md5 of the binaries that produced the paper numbers.
#
# Needs: Xuantie GCC 14.1.1 toolchain, a built K230 Linux SDK (its sysroot provides OpenCV 4.10, yaml-cpp, Eigen),
#        CMake >= 3.16 (CMake 3.22 from Ubuntu adds -latomic and changes the EqVIO md5; CMake 4.x reproduces it), curl.
# Usage: [K230_SDK=...] [K230_TC=...] scripts/build.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SDK="${K230_SDK:-$HOME/Downloads/k230_linux_sdk}"
TC="${K230_TC:-/opt/toolchain/Xuantie-900-gcc-linux-6.6.0-glibc-x86_64-V3.0.2}"
CMAKE="${CMAKE:-$(command -v cmake)}"
B="$ROOT/build"; mkdir -p "$B"

[ -f "$SDK/.last_conf" ] || { echo "K230 SDK not built: $SDK/.last_conf missing (set K230_SDK)" >&2; exit 1; }
SYSROOT="$(realpath "$SDK/output/$(cut -d= -f2 < "$SDK/.last_conf")/staging")"
CXX="$TC/bin/riscv64-unknown-linux-gnu-g++"
[ -x "$CXX" ] || { echo "toolchain not found: $CXX (set K230_TC)" >&2; exit 1; }
export PATH="$TC/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"   # keep Homebrew ld etc. out of the link

# ---- EqVIO (same cmake options as the board build) ----
"$CMAKE" -S "$ROOT/vio" -B "$B/vio" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=riscv64 \
  -DCMAKE_C_COMPILER="$TC/bin/riscv64-unknown-linux-gnu-gcc" -DCMAKE_CXX_COMPILER="$CXX" \
  -DCMAKE_SYSROOT="$SYSROOT" -DCMAKE_FIND_ROOT_PATH="$SYSROOT;$SYSROOT/usr" \
  -DCMAKE_FIND_ROOT_PATH_MODE_PROGRAM=NEVER -DCMAKE_FIND_ROOT_PATH_MODE_LIBRARY=ONLY \
  -DCMAKE_FIND_ROOT_PATH_MODE_INCLUDE=ONLY -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY \
  -DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG -march=rv64gc -mabi=lp64d" \
  -DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG -march=rv64gc -mabi=lp64d" \
  -DCMAKE_EXE_LINKER_FLAGS="-pthread" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DEIGEN3_INCLUDE_DIR="$SYSROOT/usr/include/eigen3" \
  -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF -DUSE_MARCH_NATIVE=OFF -DEQVIO_USE_MARCH_NATIVE=OFF \
  -DEQVIO_BUILD_TESTS=OFF -DEQVIO_BUILD_VISUALISATION=OFF -DEQVIO_BUILD_ROSBAG=OFF \
  -DEQVIO_SINGLE_THREADED_DATASERVER=ON -DEQVIO_SUPPORT_CONCEPTS=OFF -DEQVIO_USE_LTO=OFF > "$B/vio_cmake.log"
"$CMAKE" --build "$B/vio" --parallel "$(nproc)" > "$B/vio_build.log"
cp "$B/vio/eqvio_opt" "$B/eqvio_opt"

# ---- loop closer: OpenCV 4.10.0 headers from the release tarball (pinned), libraries from the SDK sysroot ----
OCV="$B/opencv-4.10.0"
if [ ! -d "$OCV" ]; then
  curl -sL -o "$B/opencv.tar.gz" https://github.com/opencv/opencv/archive/refs/tags/4.10.0.tar.gz
  echo "b2171af5be6b26f7a06b1229948bbb2bdaa74fcf5cd097e0af6378fce50a6eb9  $B/opencv.tar.gz" | sha256sum -c --quiet
  mkdir -p "$OCV/gen/opencv2"
  for m in core imgproc imgcodecs features2d calib3d flann highgui videoio; do
    tar -xzf "$B/opencv.tar.gz" --strip-components=1 -C "$OCV" "opencv-4.10.0/modules/$m/include"
  done
  printf '#define HAVE_OPENCV_%s\n' CALIB3D CORE FEATURES2D FLANN HIGHGUI IMGCODECS IMGPROC VIDEOIO > "$OCV/gen/opencv2/opencv_modules.hpp"
  rm "$B/opencv.tar.gz"
fi
INC="-I$OCV/gen"; for m in core imgproc imgcodecs features2d calib3d flann highgui videoio; do INC="$INC -I$OCV/modules/$m/include"; done
# ponytail: assert()/eigen_assert/CV_Assert store source paths in the binary. The board binary was compiled from
# /home/ardyseto/Downloads/EqVIO-Mapping/src with Eigen in /usr/include/eigen3 and OpenCV headers in /tmp/k230build/ocv410;
# mapping our paths onto those makes the md5 independent of where this folder lives.
"$CXX" --sysroot="$SYSROOT" -std=c++17 -O2 -march=rv64gc_zbb -mabi=lp64d \
  -fmacro-prefix-map="$ROOT/loop_closer=/home/ardyseto/Downloads/EqVIO-Mapping/src" \
  -fmacro-prefix-map="$ROOT/third_party/eigen3=/usr/include/eigen3" -fmacro-prefix-map="$OCV=/tmp/k230build/ocv410" \
  $INC -I"$ROOT/third_party/eigen3" -I"$ROOT/loop_closer" "$ROOT/loop_closer/k230_loop_closer_main.cpp" \
  -o "$B/k230_loop_closer" -lopencv_features2d -lopencv_calib3d -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -ldl -lpthread

echo "md5 (expected = binaries used for the paper runs):"
echo "  eqvio_opt         $(md5sum < "$B/eqvio_opt" | cut -c1-32)  expected 482ff935812024fcd43a306a8c7a11c8"
echo "  k230_loop_closer  $(md5sum < "$B/k230_loop_closer" | cut -c1-32)  expected 11221ac742283910feef6a9dcb124bd0"
