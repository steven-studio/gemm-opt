#!/usr/bin/env python3
"""Runs of the termination report under named settings of the environment, with a timeout a
function; one JSON and one CSV.  Every row: setting, corpus, file, function, run, seconds, the
1-minute load before it, the candidate counts the driver prints before Houdini (kept at a
timeout), and verdict, queries, kept, ranks, failure.

  linear_general_measure.py ab     --driver <d> --driver-commit <c> --out <stem>
  linear_general_measure.py growth --driver <d> --driver-commit <c> --out <stem> [--n 4,6]

ab: the four corpora of ../uncapped_ab/uncapped_measure.py, under "pairs" (GG_TERM_LINEAR_MAX_ARITY=2,
relation 6 of two variables alone) and "general" (the defaults of this branch).
growth: multi_var_<n> of ../triples_ab/stress/multi_var.mlir, under capped and GG_TERM_UNCAPPED=1,
GG_TERM_LINEAR_MAX_ARITY = 2..n, GG_TERM_LINEAR_SIGNS = plus and all.
"""
import argparse, csv, hashlib, json, os, re, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, *[".."] * 6))
BUILD = os.path.join(ROOT, "build", "research", "generalized-gemm")
LIT = os.path.join(ROOT, "research", "generalized-gemm", "test", "lit")
STRESS = os.path.join(HERE, "..", "triples_ab", "stress", "multi_var.mlir")
ap = argparse.ArgumentParser()
ap.add_argument("experiment", choices=["ab", "growth"])
ap.add_argument("--driver", default=os.path.join(BUILD, "generalized-gemm-termination-report"))
ap.add_argument("--driver-commit", default="not stated")
ap.add_argument("--loops", default=os.path.join(BUILD, "loops8.mlir"))
ap.add_argument("--timeout", type=float, default=180)
ap.add_argument("--runs", type=int, default=1)
ap.add_argument("--n", default="4,6")
ap.add_argument("--out", required=True)
a = ap.parse_args()
tmp = tempfile.mkdtemp()
KNOBS = ("GG_TERM_UNCAPPED", "GG_TERM_LINEAR_MAX_ARITY", "GG_TERM_LINEAR_SIGNS", "GG_TERM_LINEAR_MAX_VARS", "GG_TERM_TRIPLES")
jobs = []  # (setting, environment, corpus, path, flags, function)
functions = lambda path: re.findall(r"^func\.func @(\w+)\(.*\{\s*$", open(path).read(), re.M)
if a.experiment == "ab":
    for n in (1, 2):
        with open(f"{tmp}/probes{n}_8.mlir", "w") as f:
            subprocess.run([sys.executable, f"{LIT}/Inputs/nest_probes_round{n}.py", "8"], stdout=f, check=True)
    corpus = [("stress", STRESS, []), ("pairs", f"{LIT}/term_linear_pairs.mlir", []),
              ("probes", f"{tmp}/probes1_8.mlir", []), ("probes", f"{tmp}/probes2_8.mlir", []),
              ("regression", a.loops, []), ("regression", f"{LIT}/term_verdicts.mlir", []),
              ("regression", f"{LIT}/term_scope.mlir", ["--replay-fuel=4096"]),
              ("regression", f"{LIT}/term_records.mlir", ["--replay-fuel=1000"]),
              ("regression", f"{LIT}/term_relations.mlir", ["--lower-structured", "--index-bit-width=64"])]
    for setting, env in (("pairs", {"GG_TERM_LINEAR_MAX_ARITY": "2"}), ("general", {})):
        for group, path, flags in corpus:
            jobs += [(setting, env, group, path, flags, name) for name in functions(path)]
else:
    for n in map(int, a.n.split(",")):
        for cap in ("capped", "uncapped"):
            for arity in range(2, n + 1):
                for signs in (("all",) if arity == 2 else ("plus", "all")):
                    env = {"GG_TERM_LINEAR_MAX_ARITY": str(arity), "GG_TERM_LINEAR_SIGNS": signs}
                    if cap == "uncapped":
                        env["GG_TERM_UNCAPPED"] = "1"
                    jobs.append((f"n={n} {cap} arity<={arity} signs={signs}", env, "stress", STRESS, [], f"multi_var_{n}"))
git = lambda *c: subprocess.run(["git", "-C", ROOT] + list(c), capture_output=True, text=True).stdout.strip()
meta = dict(experiment=a.experiment, timeout=a.timeout, runs=a.runs, driver=os.path.abspath(a.driver),
            driver_sha256=hashlib.sha256(open(a.driver, "rb").read()).hexdigest(),
            driver_commit_stated=a.driver_commit, script_commit=git("rev-parse", "HEAD"),
            script_checkout_status=git("status", "--porcelain"), measured=time.strftime("%Y-%m-%d %H:%M:%S"))
rows = []
for setting, extra, group, path, flags, name in jobs:
    env = {k: v for k, v in os.environ.items() if k not in KNOBS}
    env.update(extra, GG_TERM_CANDIDATE_COUNTS="1")
    for run in range(1, a.runs + 1):
        row = dict(setting=setting, env=" ".join(f"{k}={v}" for k, v in sorted(extra.items())), group=group,
                   file=os.path.basename(path), function=name, run=run, load1=round(os.getloadavg()[0], 2))
        with open(f"{tmp}/out", "w") as so, open(f"{tmp}/err", "w") as se:
            t = time.time()
            p = subprocess.Popen([a.driver, path, f"--function={name}"] + flags, stdout=so, stderr=se, env=env)
            try:
                p.wait(timeout=a.timeout); timed_out = False
            except subprocess.TimeoutExpired:
                p.kill(); p.wait(); timed_out = True
            row["seconds"] = round(time.time() - t, 2)
        err = open(f"{tmp}/err").read()
        m = re.search(r"made: (\d+) over (\d+) cuts.*relation 6\): (\d+).*relation 7\): (\d+), higher arity \(relation 6, k >= 3\): (\d+)(?: \[(.*)\])?", err)
        if m:
            row.update(zip(("candidates", "cuts", "r6_pairs", "r7", "higher"), map(int, m.groups()[:5])), by_arity=m.group(6) or "")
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
        print(f"{setting:38} {name:26} {row['verdict']:30} q={row.get('queries', '-'):>5} kept={row.get('kept', '-'):>5} "
              f"cand={row.get('candidates', '-'):>6} higher={row.get('higher', '-'):>6} {row['seconds']:7.2f}s "
              f"load={row['load1']} {row.get('by_arity', '')} {row.get('failure', '')}", flush=True)
json.dump(dict(meta, rows=rows), open(a.out + ".json", "w"), indent=1)
cols = ["setting", "env", "group", "file", "function", "run", "verdict", "queries", "kept", "ranks", "candidates", "cuts",
        "r6_pairs", "r7", "higher", "by_arity", "seconds", "load1", "failure"]
with open(a.out + ".csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
