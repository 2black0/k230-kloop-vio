#!/usr/bin/env bash
# VPR test on the K230 KPU, run from the host over adb (paper Sec. 4: INT8 student, in-domain / KITTI / LoopDB).
#   scripts/run-vpr.sh [-s adb-serial]
# Pushes models/kloop-vio.kmodel, scripts/board/vpr_describe.py and the 6 image sets of data/vpr, describes each
# set on the KPU (board Python 3.13 + nncaseruntime 2.11), pulls desc.npy + lat.csv to results/vpr/<set>/ and computes
# R@1 / mAP on the host with scripts/vpr_metrics.py (numpy). A set with desc.npy is skipped.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERIAL=(); [ "${1:-}" = -s ] && SERIAL=(-s "$2")
K=/root/kloop/vpr; OUT="$ROOT/results/vpr"; mkdir -p "$OUT"
adb_() { adb "${SERIAL[@]}" "$@"; }
sh_() { adb_ shell "$1" | tr -d '\r'; }

sh_ "mkdir -p $K"
adb_ push "$ROOT/models/kloop-vio.kmodel" "$ROOT/scripts/board/vpr_describe.py" "$K/" >/dev/null
[ "$(sh_ "md5sum $K/kloop-vio.kmodel" | cut -c1-32)" = a12e02c8583c2f02867fb47eb7c74c1d ] || { echo "kmodel md5 mismatch" >&2; exit 1; }
for set in indomain kitti00 kitti05 kitti06 kitti07 loopdb; do
  [ -f "$OUT/$set/desc.npy" ] && { echo "$set: done, skip"; continue; }
  tar -cf "/tmp/vpr_$set.tar" -C "$ROOT/data/vpr" "$set"
  adb_ push "/tmp/vpr_$set.tar" "$K/" >/dev/null; rm "/tmp/vpr_$set.tar"
  sh_ "cd $K && tar -xf $set.tar && rm $set.tar && sync"
  # one set at a time in the foreground (<= ~1 min each; the KPU is not shared)
  sh_ "cd $K && python3 vpr_describe.py --kmodel kloop-vio.kmodel --set-dir $set --out out/$set" | tail -1
  mkdir -p "$OUT/$set"
  adb_ pull "$K/out/$set/desc.npy" "$K/out/$set/lat.csv" "$K/out/$set/meta.json" "$OUT/$set/" >/dev/null
  sh_ "rm -rf $K/$set $K/out/$set"
done
python3 "$ROOT/scripts/vpr_metrics.py" "$OUT"
