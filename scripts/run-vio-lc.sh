#!/usr/bin/env bash
# KLoop-VIO on the K230, run from the host over adb: EqVIO + live loop closer, one sequence at a time (paper Sec. 6).
#   scripts/run-vio-lc.sh [-s adb-serial] all | <seq> [<seq> ...]      sequences: configs/seq/*.env
# Per sequence: push data/vio/<seq> + configs/seq/<seq>.env, run scripts/board/kloop_live.sh detached, wait for EXITCODE,
# pull the outputs to results/vio-lc/<seq>/ and delete them on the board. A sequence with lc/metrics.json is skipped.
# Needs build/ from scripts/build.sh. Nothing else may run on the board during a sequence (it changes the live timing).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SERIAL=(); [ "${1:-}" = -s ] && { SERIAL=(-s "$2"); shift 2; }
[ $# -gt 0 ] || { sed -n '2,7p' "$0"; exit 2; }
SEQS=("$@"); [ "$1" = all ] && SEQS=($(ls "$ROOT/configs/seq" | sed 's/\.env$//'))
K=/root/kloop; OUT="$ROOT/results/vio-lc"; mkdir -p "$OUT"
adb_() { adb "${SERIAL[@]}" "$@"; }
sh_() { adb_ shell "$1" | tr -d '\r'; }
push() { for _ in 1 2 3; do timeout 1800 adb_ push "$1" "$2" >/dev/null && return 0; echo "push retry: $1" >&2; sleep 10; done; return 1; }

# ---- binaries, model, configs (the md5 check catches a push lost by a reboot before sync) ----
sh_ "mkdir -p $K/bin $K/cfg $K/data $K/out"
for f in build/eqvio_opt build/k230_loop_closer models/kloop-vio.kmodel scripts/board/kloop_live.sh configs/euroc.yaml configs/tumvi.yaml; do
  d=$K/bin; case $f in configs/*) d=$K/cfg;; esac
  want=$(md5sum < "$ROOT/$f" | cut -c1-32)
  [ "$(sh_ "md5sum $d/$(basename $f) 2>/dev/null" | cut -c1-32)" = "$want" ] && continue
  push "$ROOT/$f" "$d/" && sh_ "chmod +x $d/$(basename $f); sync"
  [ "$(sh_ "md5sum $d/$(basename $f)" | cut -c1-32)" = "$want" ] || { echo "md5 mismatch on board: $f" >&2; exit 1; }
done

for seq in "${SEQS[@]}"; do
  [ -f "$ROOT/configs/seq/$seq.env" ] || { echo "unknown sequence: $seq" >&2; exit 1; }
  [ -f "$OUT/$seq/lc/metrics.json" ] && { echo "$seq: done, skip"; continue; }
  t0=$(date +%s)
  # stage: one tar (adb per-file push is ~0.3 MB/s, one tar ~3-7 MB/s)
  tar -cf "/tmp/kloop_$seq.tar" -C "$ROOT/data/vio/$seq" . --transform "s,^\./,," \
      -C "$ROOT/configs/seq" --transform "s,^$seq\.env$,run.env," "$seq.env"
  push "/tmp/kloop_$seq.tar" "$K/data/$seq.tar"; rm "/tmp/kloop_$seq.tar"
  sh_ "rm -rf $K/data/$seq && mkdir -p $K/data/$seq && tar -xf $K/data/$seq.tar -C $K/data/$seq && rm $K/data/$seq.tar && sync"
  # run detached: the adb session must stay open for a few seconds or the child is killed with it
  sh_ "(setsid nohup sh $K/bin/kloop_live.sh $seq </dev/null >/dev/null 2>&1 &); sleep 3"
  until sh_ "cat $K/out/$seq/EXITCODE 2>/dev/null" | grep -q end=; do
    [ $(( $(date +%s) - t0 )) -lt 7200 ] || { echo "$seq: no EXITCODE after 2 h" >&2; exit 1; }
    sleep 15
  done
  # pull the outputs the paper uses, then clean the board (it has ~4 GB free)
  sh_ "cd $K/out/$seq && tar -cf ../$seq.tar lc monitor.csv vio.log lc.log eqvio_raw/timing.csv eqvio_raw/IMUState.csv \
       eqvio_raw/memory.csv vio_times.txt lc_times.txt cmd.txt EXITCODE"
  adb_ pull "$K/out/$seq.tar" "/tmp/kloop_$seq.out.tar" >/dev/null
  rm -rf "$OUT/$seq"; mkdir -p "$OUT/$seq"; tar -xf "/tmp/kloop_$seq.out.tar" -C "$OUT/$seq"; rm "/tmp/kloop_$seq.out.tar"
  sh_ "rm -rf $K/out/$seq $K/out/$seq.tar $K/data/$seq"
  echo "$seq: $(grep -oE '"(ate_rmse_before_m|ate_rmse_after_m|verified_loops)": [0-9.]+' "$OUT/$seq/lc/metrics.json" | tr -d '"' | paste -sd' ') ($(( $(date +%s) - t0 )) s)"
done
