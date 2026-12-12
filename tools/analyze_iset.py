"""Summarise an iset_three_way.sh run: per-instance costs and wall clock for ours,
FILO2x and FILO2, gaps against each, and win counts.

Usage: python3 analyze_iset.py OUTDIR [--verify]
--verify recomputes every solution's cost from its routes with the independent
checkers (src/verifier.py for ours, src/verify_filo2.py for FILO2/FILO2x) and
caches the verdicts in each seed directory as verify.txt.
Gaps are (ours / other - 1); negative means ours is cheaper.
"""
import glob
import os
import re
import statistics as st
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def wall(path):
    try:
        for line in open(path, errors="replace"):
            if "Elapsed (wall" in line:
                t = line.split()[-1].split(":")
                return sum(float(x) * 60 ** i for i, x in enumerate(reversed(t)))
    except FileNotFoundError:
        pass
    return None


def last_obj(path):
    try:
        hits = re.findall(r"obj = (\d+)", open(path, errors="replace").read())
    except FileNotFoundError:
        return None
    return int(hits[-1]) if hits else None


def ours_cost(d):
    try:
        m = re.search(r"^Final Cost:\s*(\d+)", open(os.path.join(d, "ours_sol.txt")).read(), re.M)
    except FileNotFoundError:
        return None
    return int(m.group(1)) if m else None


def verify(d, inst_path, r):
    cache = os.path.join(d, "verify.txt")
    if os.path.exists(cache):
        return open(cache).read().strip()
    out = []
    p = subprocess.run([sys.executable, os.path.join(REPO, "src", "verifier.py"), inst_path,
                        os.path.join(d, "ours_sol.txt")], capture_output=True, text=True)
    out.append("ours " + ("OK" if "Verification SUCCESS" in p.stdout else "FAIL"))
    for key, sub in (("fx", "filo2x"), ("f2", "filo2")):
        if r[key] is None:
            continue
        sol = glob.glob(os.path.join(d, sub, "*.vrp.sol"))
        if not sol:
            out.append(f"{sub} NOSOL")
            continue
        p = subprocess.run([sys.executable, os.path.join(REPO, "src", "verify_filo2.py"), inst_path,
                            sol[0], str(r[key])], capture_output=True, text=True)
        out.append(f"{sub} " + ("OK" if "MATCH: FILO2" in p.stdout and "SUCCESS" in p.stdout else "FAIL"))
    res = " ".join(out)
    open(cache, "w").write(res + "\n")
    return res


def main():
    out = sys.argv[1]
    do_verify = "--verify" in sys.argv
    idir = os.environ.get("IDIR", os.path.expanduser("~/fx/I"))
    rows = []
    for inst_dir in glob.glob(os.path.join(out, "*", "")):
        inst = os.path.basename(os.path.dirname(inst_dir))
        for d in glob.glob(os.path.join(inst_dir, "seed*")):
            r = dict(inst=inst, seed=int(d.split("seed")[-1]), ours=ours_cost(d),
                     ours_wall=wall(os.path.join(d, "ours_time.txt")),
                     fx=last_obj(os.path.join(d, "filo2x_stdout.txt")),
                     fx_wall=wall(os.path.join(d, "filo2x_time.txt")),
                     f2=last_obj(os.path.join(d, "filo2_stdout.txt")),
                     f2_wall=wall(os.path.join(d, "filo2_time.txt")))
            if None in (r["ours"], r["f2"], r["f2_wall"]):
                continue  # unfinished (FILO2x may be absent: skipped above SKIP_FX_N)
            if do_verify:
                r["verified"] = verify(d, os.path.join(idir, inst + ".vrp"), r)
            rows.append(r)
    n_of, cap_of = {}, {}
    for f in glob.glob(os.path.join(idir, "*.vrp")):
        name = os.path.basename(f)[:-4]
        for line in open(f):
            if line.startswith("DIMENSION"):
                n_of[name] = int(line.split()[-1])
            elif line.startswith("CAPACITY"):
                cap_of[name] = int(line.split()[-1])
            if name in n_of and name in cap_of:
                break
    gap = lambda a, b: (a / b - 1) * 100
    print("instance | n | Q | seeds | ours vs FILO2x | ours vs FILO2 | wall ours / FILO2x / FILO2 (s)")
    tot = {"fx": [], "f2": []}
    for inst in sorted({r["inst"] for r in rows}, key=lambda i: n_of.get(i, 0)):
        rs = sorted((r for r in rows if r["inst"] == inst), key=lambda r: r["seed"])
        gx = [gap(r["ours"], r["fx"]) for r in rs if r["fx"] is not None]
        g2 = [gap(r["ours"], r["f2"]) for r in rs]
        if gx:
            tot["fx"].append(st.mean(gx))
        tot["f2"].append(st.mean(g2))
        mw = lambda k: (lambda v: f"{st.mean(v):.0f}" if v else "-")([r[k] for r in rs if r[k] is not None])
        fxs = f"{st.mean(gx):+.3f}% ({sum(g < 0 for g in gx)}/{len(gx)})" if gx else "skipped"
        print(f"{inst} | {n_of.get(inst, '?')} | {cap_of.get(inst, '?')} | {len(rs)} | {fxs} | "
              f"{st.mean(g2):+.3f}% ({sum(g < 0 for g in g2)}/{len(g2)}) | {mw('ours_wall')} / {mw('fx_wall')} / {mw('f2_wall')}")
        if do_verify:
            for r in rs:
                if "FAIL" in r["verified"] or "NOSOL" in r["verified"]:
                    print(f"   !! seed {r['seed']}: {r['verified']}")
    for k, name in (("fx", "FILO2x"), ("f2", "FILO2")):
        g = tot[k]
        if g:
            print(f"\nours vs {name}: {len(g)} instances, cheaper on {sum(x < 0 for x in g)}, "
                  f"mean of per-instance gaps {st.mean(g):+.3f}%")
    fair = [r for r in rows if r["fx"] is not None and r["fx_wall"] <= 1.05 * r["ours_wall"]]
    if fair:
        g = [gap(r["ours"], r["fx"]) for r in fair]
        print(f"FILO2x runs with wall <= 1.05x ours: {len(fair)} of {sum(r['fx'] is not None for r in rows)}, "
              f"ours cheaper in {sum(x < 0 for x in g)}, mean gap {st.mean(g):+.3f}%")
    if do_verify:
        bad = [r for r in rows if "FAIL" in r["verified"] or "NOSOL" in r["verified"]]
        print(f"verified: {len(rows) - len(bad)} of {len(rows)} instance-seeds fully OK")


if __name__ == "__main__":
    main()
