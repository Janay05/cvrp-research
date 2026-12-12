#!/bin/bash
# Three-way Lazio comparison: ours (4 threads), FILO2 (1 thread, time limit),
# FILO2x (4 solvers, iteration budget calibrated to our wall clock).
# Runs one process at a time (FILO2x peaks at ~9.7 GB) and interleaves the
# solvers per seed so machine drift affects all three alike.
# Usage: filo2x_three_way.sh OUTDIR SEED...
#   OURS, FILO2, FILO2X: binaries; INST: instance; ITERS_FILE: a file holding
#   FILO2x's --coreopt-iterations, read before every seed.
set -u
OUT="$1"; shift
mkdir -p "$OUT"
OURS=${OURS:-$HOME/cvrphead/build/cvrp_parallel}
FILO2=${FILO2:-/mnt/c/internship/iitm/cvrp/baselines/filo2/build_wsl_tl/filo2}
FILO2X=${FILO2X:-$HOME/filo2x/build/filo2x}
INST=${INST:-$HOME/fx/Lazio.vrp}
ITERS_FILE=${ITERS_FILE:-$OUT/iters}
FILO2_SECONDS=${FILO2_SECONDS:-230}
wall() { grep "Elapsed (wall" "$1" | awk '{print $NF}'; }
for s in "$@"; do
    d="$OUT/seed$s"; mkdir -p "$d/filo2" "$d/filo2x"
    /usr/bin/time -v "$OURS" "$INST" --seed "$s" -p 4 \
        --routemin-k 500 --routemin-iters 12000 --stage2-ms 45000 --stage3-ms 12000 --stage5-ms 45000 \
        --out "$d/ours_sol.txt" --log "$d/ours_log.txt" > "$d/ours_stdout.txt" 2> "$d/ours_time.txt"
    echo "seed $s ours  cost=$(grep -m1 '^Final Cost:' "$d/ours_sol.txt" | awk '{print $3}') wall=$(wall "$d/ours_time.txt")"
    it=$(cat "$ITERS_FILE")
    /usr/bin/time -v "$FILO2X" "$INST" --solvers-num 4 --seed "$s" --coreopt-iterations "$it" \
        --outpath "$d/filo2x/" > "$d/filo2x_stdout.txt" 2> "$d/filo2x_time.txt"
    echo "seed $s filo2x iters=$it $(grep -a 'obj =' "$d/filo2x_stdout.txt" | tail -1) wall=$(wall "$d/filo2x_time.txt")"
    /usr/bin/time -v "$FILO2" "$INST" --seed "$s" --optimization-seconds "$FILO2_SECONDS" \
        --outpath "$d/filo2/" > "$d/filo2_stdout.txt" 2> "$d/filo2_time.txt"
    echo "seed $s filo2  $(grep -a 'obj =' "$d/filo2_stdout.txt" | tail -1) wall=$(wall "$d/filo2_time.txt")"
done
