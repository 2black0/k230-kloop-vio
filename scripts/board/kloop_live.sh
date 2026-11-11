#!/bin/sh
# Runs ON THE K230 (started by scripts/run-vio-lc.sh). One sequence, live: EqVIO replays the sequence at the camera rate
# (--limitRate in VIO_ARGS) and the loop closer runs at the same time on the same core (nice 19). It follows the CSV
# files EqVIO writes in $O/eqvio_raw, processes each keyframe as it appears and stops once EqVIO is done ($O/VIO_DONE).
# monitor.csv logs every second: uptime, the /proc/stat cpu line, last VIO data time processed.
# usage: sh kloop_live.sh <seq>     (inputs in /root/kloop/data/<seq>, outputs in /root/kloop/out/<seq>)
SEQ="$1"; K=${KLOOP:-/root/kloop}   # KLOOP: only for testing off-board
S=$K/data/$SEQ; O=$K/out/$SEQ
. $S/run.env
rm -rf "$O"; mkdir -p "$O/eqvio_raw" "$O/lc"
VIO="$K/bin/eqvio_opt $S/ $K/cfg/$CFG.yaml --mode asl --output $O/eqvio_raw --camera $S/calib.yaml --timing $VIO_ARGS"
LC="$K/bin/k230_loop_closer --live --live-done $O/VIO_DONE --raw-dir $O/eqvio_raw --dataset-dir $S --calib $S/calib.yaml \
--kmodel $K/bin/kloop-vio.kmodel --gt $S/gt.csv --out-dir $O/lc $LC_ARGS"
printf 'VIO: %s\nLC (nice 19): %s\n' "$VIO" "$LC" > $O/cmd.txt
up() { cut -d' ' -f1 /proc/uptime; }
t0=$(up)
( $VIO > $O/vio.log 2>&1; echo "vio_rc=$? vio_end=$(up)" > $O/vio_times.txt; touch $O/VIO_DONE ) &
VP=$!
( l0=$(up); nice -n 19 $LC > $O/lc.log 2>&1; echo "lc_rc=$? lc_start=$l0 lc_end=$(up)" > $O/lc_times.txt ) &
LP=$!
( while kill -0 $VP 2>/dev/null || kill -0 $LP 2>/dev/null; do
    echo "$(up),$(head -1 /proc/stat),$(tail -1 $O/eqvio_raw/timing.csv 2>/dev/null | cut -d, -f1)"
    sleep 1
  done ) > $O/monitor.csv &
MP=$!
wait $VP; wait $LP; wait $MP
printf 'start=%s end=%s\n' "$t0" "$(up)" > $O/EXITCODE.tmp
mv $O/EXITCODE.tmp $O/EXITCODE
