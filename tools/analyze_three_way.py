"""Summarise a filo2x_three_way.sh run: cost and wall clock per seed and solver,
paired gaps against our solver, and paired t-tests.

Usage: python3 analyze_three_way.py OUTDIR [--exclude-filo2x-seed N ...]
Costs come from each solver's own output; run the independent verifiers
separately (src/verifier.py, src/verify_filo2.py) before quoting them.
"""
import glob
import math
import os
import re
import statistics as st
import sys


def wall_seconds(path):
    for line in open(path, errors="replace"):
        if "Elapsed (wall" in line:
            t = line.split()[-1].split(":")
            return sum(float(x) * 60 ** i for i, x in enumerate(reversed(t)))
    return None


def last_obj(path):
    hits = re.findall(r"obj = (\d+)", open(path, errors="replace").read())
    return int(hits[-1]) if hits else None


def t_stat(diffs):
    m, s = st.mean(diffs), st.stdev(diffs)
    return m / (s / math.sqrt(len(diffs)))


def main():
    out = sys.argv[1]
    skip_fx = {int(x) for x in sys.argv[3::2]} if "--exclude-filo2x-seed" in sys.argv else set()
    rows = []
    for d in sorted(glob.glob(os.path.join(out, "seed*")), key=lambda p: int(p.split("seed")[-1])):
        s = int(d.split("seed")[-1])
        sol = os.path.join(d, "ours_sol.txt")
        if wall_seconds(os.path.join(d, "filo2_time.txt")) is None:
            continue  # seed not finished
        ours = int(re.search(r"^Final Cost:\s*(\d+)", open(sol).read(), re.M).group(1))
        rows.append(dict(seed=s, ours=ours, ours_wall=wall_seconds(os.path.join(d, "ours_time.txt")),
                         fx=None if s in skip_fx else last_obj(os.path.join(d, "filo2x_stdout.txt")),
                         fx_wall=wall_seconds(os.path.join(d, "filo2x_time.txt")),
                         f2=last_obj(os.path.join(d, "filo2_stdout.txt")),
                         f2_wall=wall_seconds(os.path.join(d, "filo2_time.txt"))))
    print("seed | ours (wall s) | FILO2x (wall s) | FILO2 (wall s) | ours vs FILO2x | ours vs FILO2")
    for r in rows:
        gx = f"{(r['ours'] / r['fx'] - 1) * 100:+.3f}%" if r["fx"] else "-"
        g2 = f"{(r['ours'] / r['f2'] - 1) * 100:+.3f}%"
        fx = f"{r['fx']:,} ({r['fx_wall']:.0f})" if r["fx"] else "excluded"
        print(f"{r['seed']} | {r['ours']:,} ({r['ours_wall']:.0f}) | {fx} | {r['f2']:,} ({r['f2_wall']:.0f}) | {gx} | {g2}")
    for name, key in (("FILO2x", "fx"), ("FILO2", "f2")):
        pairs = [(r["ours"], r[key]) for r in rows if r[key]]
        gaps = [(a / b - 1) * 100 for a, b in pairs]
        diffs = [a - b for a, b in pairs]
        walls = [r[key + "_wall"] for r in rows if r[key]]
        print(f"\nours vs {name}: n={len(pairs)}, mean gap {st.mean(gaps):+.3f}% "
              f"(range {min(gaps):+.3f} to {max(gaps):+.3f}), wins {sum(g < 0 for g in gaps)}/{len(gaps)}, "
              f"paired t = {t_stat(diffs):.2f}; mean wall ours {st.mean(r['ours_wall'] for r in rows if r[key]):.0f} s "
              f"vs {name} {st.mean(walls):.0f} s")


if __name__ == "__main__":
    main()
