#!/bin/bash
# Three-way comparison on all 20 Italian-region (I-set) instances: ours (4 threads),
# FILO2x (4 solvers) and FILO2 (1 thread), at equal wall clock per instance and seed.
#
# Protocol, fixed before any run:
#  - Ours uses one config everywhere: the Lazio config with its stage budgets scaled by
#    s = max(0.25, n / 1,000,000). No per-instance tuning.
#  - FILO2 gets --optimization-seconds = our wall clock for that instance and seed
#    (its limit covers the whole run, pre-processing included).
#  - FILO2x has no time limit, only --coreopt-iterations. A 10k-iteration pilot (seed 99)
#    measures its setup time and iteration rate; after every real run the count is
#    rescaled from the measured COREOPT time, so later seeds track our wall clock.
#  - One process at a time (FILO2x peaks near 10 GB at 1M customers); solvers are
#    interleaved per instance so machine drift hits all three alike.
#  - FILO2x is skipped above SKIP_FX_N customers (default 800,000): on a 10 GB machine it
#    pages heavily from 850K up (Lombardia: 9.7 GB RSS, 1.45M major faults, 5.5x our wall),
#    which makes its timing meaningless. Run those on a bigger machine.
# Usage: iset_three_way.sh OUTDIR SEED...
set -u
OUT="$1"; shift
mkdir -p "$OUT"
OURS=${OURS:-$HOME/cvrphead/build/cvrp_parallel}
FILO2=${FILO2:-/mnt/c/internship/iitm/cvrp/baselines/filo2/build_wsl_tl/filo2}
FILO2X=${FILO2X:-$HOME/filo2x/build/filo2x}
SKIP_FX_N=${SKIP_FX_N:-800000}
IDIR=${IDIR:-$HOME/fx/I}
LOG="$OUT/progress.log"

wall() { grep "Elapsed (wall" "$1" | awk '{print $NF}' | awk -F: '{s=0; for(i=1;i<=NF;i++) s=s*60+$i; print s}'; }
stamp() { while IFS= read -r l; do printf '%s %s\n' "$(date +%s.%N)" "$l"; done; }
# setup and coreopt seconds of a timestamped FILO2x stdout
fx_times() {
    awk 'NR==1{t0=$1} /Running COREOPT/{tc=$1} {tl=$1} END{printf "%.2f %.2f\n", tc-t0, tl-tc}' "$1"
}
run_fx() {  # inst iters seed dir
    mkdir -p "$4/filo2x"
    /usr/bin/time -v -o "$4/filo2x_time.txt" stdbuf -oL "$FILO2X" "$IDIR/$1.vrp" --solvers-num 4 --seed "$3" \
        --coreopt-iterations "$2" --outpath "$4/filo2x/" 2>&1 < /dev/null | stamp > "$4/filo2x_stdout.txt"
}

INSTS=$(for f in "$IDIR"/*.vrp; do
    echo "$(grep -m1 DIMENSION "$f" | tr -d '\r' | awk '{print $NF}') $(basename "$f" .vrp)"; done | sort -n)

for s in "$@"; do
  echo "$INSTS" | while read -r n inst; do
    d="$OUT/$inst/seed$s"; mkdir -p "$d/filo2"
    [ -s "$d/filo2_time.txt" ] && grep -q "Exit status: 0" "$d/filo2_time.txt" && continue
    sc=$(awk -v n="$n" 'BEGIN{s=n/1e6; if(s<0.25)s=0.25; print s}')
    b2=$(awk -v s="$sc" 'BEGIN{printf "%d", 45000*s}'); b3=$(awk -v s="$sc" 'BEGIN{printf "%d", 12000*s}')
    /usr/bin/time -v -o "$d/ours_time.txt" "$OURS" "$IDIR/$inst.vrp" --seed "$s" -p 4 \
        --routemin-k 500 --routemin-iters 12000 --stage2-ms "$b2" --stage3-ms "$b3" --stage5-ms "$b2" \
        --out "$d/ours_sol.txt" --log "$d/ours_log.txt" > "$d/ours_stdout.txt" 2>&1 < /dev/null
    W=$(wall "$d/ours_time.txt"); Wi=$(awk -v w="$W" 'BEGIN{printf "%d", w+0.5}')
    echo "$inst seed $s ours cost=$(grep -m1 '^Final Cost:' "$d/ours_sol.txt" | awk '{print $3}') wall=$W" >> "$LOG"

    IT="$OUT/$inst/iters"
    if [ "$n" -gt "$SKIP_FX_N" ]; then
        echo "$inst seed $s filo2x skipped (n=$n > $SKIP_FX_N)" >> "$LOG"
    else
    if [ ! -s "$IT" ]; then
        p="$OUT/$inst/pilot"; mkdir -p "$p"
        pi=10000  # lengthen the pilot until COREOPT runs >= 8 s, so the rate is measurable
        while :; do
            run_fx "$inst" "$pi" 99 "$p"
            read -r su co < <(fx_times "$p/filo2x_stdout.txt")
            echo "$inst pilot iters=$pi setup=$su coreopt=$co" >> "$LOG"
            awk -v co="$co" 'BEGIN{exit !(co >= 8)}' && break
            pi=$(awk -v pi="$pi" -v co="$co" 'BEGIN{f=10/(co>0.05?co:0.05); if(f>20)f=20; printf "%d", pi*f}')
        done
        awk -v w="$W" -v su="$su" -v co="$co" -v pi="$pi" 'BEGIN{r=pi/co; i=r*(w-su); if(i<1000)i=1000; printf "%d\n", i}' > "$IT"
        echo "$inst pilot setup=$su coreopt=$co -> iters $(cat "$IT")" >> "$LOG"
    fi
    it=$(cat "$IT")
    run_fx "$inst" "$it" "$s" "$d"
    read -r su co < <(fx_times "$d/filo2x_stdout.txt")
    echo "$inst seed $s filo2x iters=$it $(grep -a 'obj =' "$d/filo2x_stdout.txt" | tail -1 | cut -d' ' -f2-) wall=$(wall "$d/filo2x_time.txt") setup=$su coreopt=$co" >> "$LOG"
    awk -v w="$W" -v su="$su" -v co="$co" -v it="$it" 'BEGIN{i=it*(w-su)/co; if(i<1000)i=1000; printf "%d\n", i}' > "$IT"
    fi

    /usr/bin/time -v -o "$d/filo2_time.txt" "$FILO2" "$IDIR/$inst.vrp" --seed "$s" --optimization-seconds "$Wi" \
        --outpath "$d/filo2/" > "$d/filo2_stdout.txt" 2>&1 < /dev/null
    echo "$inst seed $s filo2 $(grep -a 'obj =' "$d/filo2_stdout.txt" | tail -1) wall=$(wall "$d/filo2_time.txt")" >> "$LOG"
  done
done
touch "$OUT/DONE"
