#!/usr/bin/env python3
"""Invariant candidates made per function (GG_TERM_CANDIDATE_COUNTS), over the corpus of
termination_probe_measure.py and the linear-pair probes: prints the functions for which
triples are made, and the totals.

  tri_counts.py [--driver <termination-report>] [--lit <test/lit>] [--loops <loops8.mlir>]

Run from anywhere; the defaults are the repository's build tree and its test/lit. The probes
of nest_probes_round*.py are written to a directory of tempfile.mkdtemp, as
termination_probe_measure.py does.
"""
import argparse, os, re, subprocess, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, *[".."] * 6))
BUILD = os.path.join(ROOT, "build", "research", "generalized-gemm")
parser = argparse.ArgumentParser()
parser.add_argument("--driver", default=os.path.join(BUILD, "generalized-gemm-termination-report"))
parser.add_argument("--lit", default=os.path.join(ROOT, "research", "generalized-gemm", "test", "lit"))
parser.add_argument("--loops", default=os.path.join(BUILD, "loops8.mlir"))
args = parser.parse_args()
driver, lit, loops = args.driver, args.lit, args.loops
scratch = tempfile.mkdtemp()
for n in (1, 2):
    with open(f"{scratch}/probes{n}_8.mlir", "w") as f:
        subprocess.run([sys.executable, f"{lit}/Inputs/nest_probes_round{n}.py", "8"], stdout=f, check=True)
CORPUS = [(f"{scratch}/probes1_8.mlir", []), (f"{scratch}/probes2_8.mlir", []), (loops, []),
          (f"{lit}/term_verdicts.mlir", []), (f"{lit}/term_scope.mlir", ["--replay-fuel=4096"]),
          (f"{lit}/term_records.mlir", ["--replay-fuel=1000"]),
          (f"{lit}/term_relations.mlir", ["--lower-structured", "--index-bit-width=64"]),
          (f"{lit}/term_linear_pairs.mlir", [])]
env = dict(os.environ, GG_TERM_CANDIDATE_COUNTS="1")
tot = dict(functions=0, with_counts=0, candidates=0, r6=0, r7=0, triples=0, with_triples=0)
for path, flags in CORPUS:
    for name in re.findall(r"^func\.func @(\w+)\(.*\{\s*$", open(path).read(), re.M):
        p = subprocess.run([driver, path, f"--function={name}"] + flags, capture_output=True, text=True, env=env)
        m = re.search(r"made: (\d+) over (\d+) cuts.*relation 6\): (\d+).*relation 7\): (\d+), (?:triples \(experiment\)|higher arity \(relation 6, k >= 3\)): (\d+)", p.stderr)
        tot["functions"] += 1
        if not m: continue
        c, cuts, r6, r7, tr = map(int, m.groups())
        tot["with_counts"] += 1; tot["candidates"] += c; tot["r6"] += r6; tot["r7"] += r7; tot["triples"] += tr
        if tr:
            tot["with_triples"] += 1
            print(f"{os.path.basename(path):24} {name:24} cuts={cuts} candidates={c} (without triples {c - tr}) triples={tr}")
print(tot)
