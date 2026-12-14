#!/usr/bin/env python3
"""One run a function of the termination report over four corpora, with a timeout a function:
verdict, Z3 queries, invariants kept, rank candidates, failure, seconds, and the candidate
counts the driver prints before Houdini (GG_TERM_CANDIDATE_COUNTS), which a timeout keeps.

  uncapped_measure.py --mode capped|uncapped --out <file.json> [--driver <termination-report>]
                      [--timeout 180] [--only stress,pairs,probes,regression] [--runs 1]
                      [--driver-commit <commit the driver was built from>]

uncapped sets GG_TERM_UNCAPPED=1 (branch exp/houdini-uncapped); capped leaves it out.
Corpora: stress (../triples_ab/stress/multi_var.mlir), pairs (test/lit/term_linear_pairs.mlir),
probes (nest_probes_round1/2.py at 8 bits, written to a tempfile.mkdtemp directory),
regression (loops8.mlir of the build tree, term_verdicts, term_scope, term_records,
term_relations, with the flags of termination_probe_measure.py).
The file records the driver (path, sha256, mtime, and --driver-commit as the caller states it:
the binary does not know its commit), every row the 1-minute load average before its run, and the commit and state of the checkout of this script.
"""
import argparse, hashlib, json, os, re, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, *[".."] * 6))
BUILD = os.path.join(ROOT, "build", "research", "generalized-gemm")
LIT = os.path.join(ROOT, "research", "generalized-gemm", "test", "lit")
ap = argparse.ArgumentParser()
ap.add_argument("--driver", default=os.path.join(BUILD, "generalized-gemm-termination-report"))
ap.add_argument("--loops", default=os.path.join(BUILD, "loops8.mlir"))
ap.add_argument("--mode", required=True, choices=["capped", "uncapped"])
ap.add_argument("--timeout", type=float, default=180)
ap.add_argument("--only", default="stress,pairs,probes,regression")
ap.add_argument("--out", required=True)
ap.add_argument("--runs", type=int, default=1)
ap.add_argument("--driver-commit", default="not stated")
a = ap.parse_args()
tmp = tempfile.mkdtemp()
for n in (1, 2):
    with open(f"{tmp}/probes{n}_8.mlir", "w") as f:
        subprocess.run([sys.executable, f"{LIT}/Inputs/nest_probes_round{n}.py", "8"], stdout=f, check=True)
CORPUS = {
    "stress": [(os.path.join(HERE, "..", "triples_ab", "stress", "multi_var.mlir"), [])],
    "pairs": [(f"{LIT}/term_linear_pairs.mlir", [])],
    "probes": [(f"{tmp}/probes1_8.mlir", []), (f"{tmp}/probes2_8.mlir", [])],
    "regression": [(a.loops, []), (f"{LIT}/term_verdicts.mlir", []), (f"{LIT}/term_scope.mlir", ["--replay-fuel=4096"]),
                   (f"{LIT}/term_records.mlir", ["--replay-fuel=1000"]),
                   (f"{LIT}/term_relations.mlir", ["--lower-structured", "--index-bit-width=64"])],
}
env = dict(os.environ, GG_TERM_CANDIDATE_COUNTS="1")
env.pop("GG_TERM_TRIPLES", None); env.pop("GG_TERM_UNCAPPED", None)
if a.mode == "uncapped":
    env["GG_TERM_UNCAPPED"] = "1"
git = lambda *c: subprocess.run(["git", "-C", ROOT] + list(c), capture_output=True, text=True).stdout.strip()
meta = dict(mode=a.mode, timeout=a.timeout, runs=a.runs, driver=os.path.abspath(a.driver),
            driver_sha256=hashlib.sha256(open(a.driver, "rb").read()).hexdigest(),
            driver_mtime=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(a.driver))),
            driver_commit_stated=a.driver_commit, script_commit=git("rev-parse", "HEAD"),
            script_checkout_dirty=bool(git("status", "--porcelain")), measured=time.strftime("%Y-%m-%d %H:%M:%S"))
rows = []
for group in a.only.split(","):
    for path, flags in CORPUS[group]:
        for name, run in ((n, r) for n in re.findall(r"^func\.func @(\w+)\(.*\{\s*$", open(path).read(), re.M)
                          for r in range(1, a.runs + 1)):
            row = dict(group=group, file=os.path.basename(path), function=name, run=run, load1=round(os.getloadavg()[0], 2))
            with open(f"{tmp}/out", "w") as so, open(f"{tmp}/err", "w") as se:
                t = time.time()
                p = subprocess.Popen([a.driver, path, f"--function={name}"] + flags, stdout=so, stderr=se, env=env)
                try:
                    p.wait(timeout=a.timeout); timed_out = False
                except subprocess.TimeoutExpired:
                    p.kill(); p.wait(); timed_out = True
                row["seconds"] = round(time.time() - t, 2)
            err = open(f"{tmp}/err").read()
            m = re.search(r"made: (\d+) over (\d+) cuts.*relation 6\): (\d+).*relation 7\): (\d+), (?:triples \(experiment\)|higher arity \(relation 6, k >= 3\)): (\d+)", err)
            if m:
                row.update(zip(("candidates", "cuts", "r6", "r7", "triples"), map(int, m.groups())))
            if timed_out:
                row["verdict"] = "TIMEOUT"
            else:
                try:
                    r = json.loads(open(f"{tmp}/out").read())[0]; pr = r["proposal"]
                    row.update(verdict=r["verdict"], queries=pr["queries"], kept=pr["invariants_kept"],
                               ranks=pr["rank_candidates"], failure=pr["failure"])
                except Exception:
                    row.update(verdict="ERROR", exit=p.returncode, stderr=err[-300:])
            rows.append(row)
            print(f"{group:10} {name:26} {row['verdict']:30} q={row.get('queries','-'):>5} kept={row.get('kept','-'):>4} "
                  f"cand={row.get('candidates','-'):>6} r6={row.get('r6','-'):>5} r7={row.get('r7','-'):>5} tri={row.get('triples','-'):>5} "
                  f"{row['seconds']:7.2f}s {row.get('failure','')}", flush=True)
json.dump(dict(meta, rows=rows), open(a.out, "w"), indent=1)
