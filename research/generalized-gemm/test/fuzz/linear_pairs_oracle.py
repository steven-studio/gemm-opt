#!/usr/bin/env python3
"""Holds the termination report to the exhaustive oracle (termination_exhaustive.py) on the
linear-pair probes (test/lit/term_linear_pairs.mlir, its i8 rewritten to the width) and on the
nest probes of round 1 (test/lit/Inputs/nest_probes_round1.py at the width).

  linear_pairs_oracle.py [--driver <termination-report>] [--width 4]

The default width is 4: at 8 bits a function of two parameters has 65536 entries, and the
oracle, which is Python, did not finish the probes in ten minutes. Exit 1 on a disagreement.
"""
import argparse, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)
import termination_exhaustive as te
parser = argparse.ArgumentParser()
parser.add_argument("--driver", default=os.path.join(ROOT, "build/research/generalized-gemm/generalized-gemm-termination-report"))
parser.add_argument("--width", type=int, default=4)
args = parser.parse_args()
lit = os.path.join(HERE, "..", "lit")
pairs = re.sub(r"\bi8\b", f"i{args.width}", open(os.path.join(lit, "term_linear_pairs.mlir")).read())
round1 = subprocess.run([sys.executable, os.path.join(lit, "Inputs", "nest_probes_round1.py"), str(args.width)],
                        capture_output=True, text=True, check=True).stdout
total = 0
for label, text in (("term_linear_pairs.mlir", pairs), ("nest_probes_round1.py", round1)):
    tally, failed = te.run_batch((args.driver, text, args.width, None, te.INDEX_BITS))
    print(f"{label} at i{args.width}: {dict(sorted(tally.items()))}")
    for failure in failed[:5]:
        print("DISAGREEMENT", failure)
    total += len(failed)
print(f"{total} disagreements")
sys.exit(1 if total else 0)
