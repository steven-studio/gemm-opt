#!/usr/bin/env python3
"""sum3_stall of test/lit/term_linear_pairs.mlir, three runs under one setting of
GG_TERM_TRIPLES: verdict, Z3 queries, invariants kept, rank candidates, seconds, and the
candidate counts the driver prints.

  tri_run.py [--driver <termination-report>] [--probes <file.mlir>] [--mode unset|off|basic|derived]

unset leaves the variable out: on this branch that is derived; in the build the single-case
table of README.md was measured with, it was off.
"""
import argparse, json, os, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, *[".."] * 6))
parser = argparse.ArgumentParser()
parser.add_argument("--driver", default=os.path.join(ROOT, "build", "research", "generalized-gemm", "generalized-gemm-termination-report"))
parser.add_argument("--probes", default=os.path.join(ROOT, "research", "generalized-gemm", "test", "lit", "term_linear_pairs.mlir"))
parser.add_argument("--mode", default="unset", choices=["unset", "off", "basic", "derived"])
args = parser.parse_args()
env = dict(os.environ, GG_TERM_CANDIDATE_COUNTS="1")
env.pop("GG_TERM_TRIPLES", None)
if args.mode != "unset":
    env["GG_TERM_TRIPLES"] = args.mode
for run in range(3):
    t = time.time()
    p = subprocess.run([args.driver, args.probes, "--function=sum3_stall"], capture_output=True, text=True, env=env)
    dt = time.time() - t
    r = json.loads(p.stdout)[0]
    print(f"{args.mode:8} run{run+1} {r['verdict']:20} q={r['proposal']['queries']:4} kept={r['proposal']['invariants_kept']:3} "
          f"ranks={r['proposal']['rank_candidates']:3} {dt:5.2f}s | {p.stderr.strip()}")
