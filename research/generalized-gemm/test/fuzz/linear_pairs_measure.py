#!/usr/bin/env python3
"""Measures the termination report on the linear-pair probes (test/lit/term_linear_pairs.mlir),
one run a function: verdict, Z3 queries, invariants kept, rank candidates, seconds, and the
number of invariant candidates made before Houdini, of relation 6 and of relation 7
(GG_TERM_CANDIDATE_COUNTS, where the driver has it; a driver without it prints "-").

  linear_pairs_measure.py [--driver <termination-report>] [--probes <file.mlir>]

Run from the repository's root, the defaults are the build tree there and the lit file.
"""
import argparse, json, os, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
parser = argparse.ArgumentParser()
parser.add_argument("--driver", default=os.path.join(ROOT, "build/research/generalized-gemm/generalized-gemm-termination-report"))
parser.add_argument("--probes", default=os.path.join(HERE, "..", "lit", "term_linear_pairs.mlir"))
args = parser.parse_args()
names = re.findall(r"^func\.func @(\w+)\(.*\{\s*$", open(args.probes).read(), re.M)
failed = False
for name in names:
    t = time.time()
    p = subprocess.run([args.driver, args.probes, f"--function={name}"], capture_output=True, text=True,
                       env=dict(os.environ, GG_TERM_CANDIDATE_COUNTS="1"))
    dt = time.time() - t
    made = re.search(r"invariant candidates made: (\d+) over (\d+) cuts, of them linear pairs \(relation 6\): (\d+)"
                     r"(?:, pair bounds \(relation 7\): (\d+))?", p.stderr)
    counts = (f"candidates={made.group(1):>4} linear={made.group(3):>3} bounds={made.group(4) or '-':>3}" if made
              else "candidates=   - linear=  - bounds=  -")
    try:
        r = json.loads(p.stdout)[0]
        print(f"{name:20} {r['verdict']:30} q={r['proposal']['queries']:4} kept={r['proposal']['invariants_kept']:4} "
              f"ranks={r['proposal']['rank_candidates']:3} {counts} {dt:5.2f}s  failure={r['proposal']['failure']!r}")
    except Exception:
        failed = True
        print(f"{name:20} ERROR exit={p.returncode} {p.stderr[:300]!r}")
sys.exit(1 if failed else 0)
