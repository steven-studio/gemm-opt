#!/usr/bin/env python3
"""Baseline for Houdini + CEGIS: what the rank searches that exist already add to the
templates, function by function, with one driver and its own switches.

  templates : --max-cegis-rounds=0 --max-least-rounds=0   hints, T1 guard distance, T2 modular
  cegis     : --max-cegis-rounds=24 --max-least-rounds=0  + T3, coefficients from the solver's models
  default   : --max-cegis-rounds=24 --max-least-rounds=24 + T3 by least coefficients
                (since the Farkas search replaced it: --max-least-rounds=0 switches off the
                 Farkas search, and any other value leaves it on)

Houdini (the invariants) is the same in all three. Every run writes a --log trace; the
synthesis queries of cegis are counted from it (they are the only scripts that start with
a declare-const of a0). Nothing here changes the analysis.

  python3 cegis_baseline.py --driver <generalized-gemm-termination-report> --out baseline
"""
import argparse, csv, hashlib, json, os, re, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, *[".."] * 6))
LIT = os.path.join(ROOT, "research", "generalized-gemm", "test", "lit")
STRESS = os.path.join(HERE, "..", "triples_ab", "stress", "multi_var.mlir")
SETTINGS = [("templates", ["--max-cegis-rounds=0", "--max-least-rounds=0"]),
            ("cegis", ["--max-cegis-rounds=24", "--max-least-rounds=0"]),
            ("default", ["--max-cegis-rounds=24", "--max-least-rounds=24"])]

ap = argparse.ArgumentParser()
ap.add_argument("--driver", required=True)
ap.add_argument("--driver-source", default="", help="what the driver was built from, as stated")
ap.add_argument("--out", required=True)
ap.add_argument("--timeout", type=int, default=180)
ap.add_argument("--groups", default="stress,stress-pairs-only,pairs,probes")
a = ap.parse_args()


def functions(path):
    return re.findall(r"func\.func\s+@([\w.]+)", open(path).read())


def origins(node, out):
    if isinstance(node, dict):
        if "origin" in node:
            out.append(node["origin"])
        for v in node.values():
            origins(v, out)
    elif isinstance(node, list):
        for v in node:
            origins(v, out)
    return out


rows = []
log = open(a.out + ".log", "w")
with tempfile.TemporaryDirectory() as tmp:
    corpus = []
    wanted = a.groups.split(",")
    if "stress" in wanted:
        corpus.append(("stress", STRESS, {}))
    if "stress-pairs-only" in wanted:  # Houdini without the equality over all the variables
        corpus.append(("stress-pairs-only", STRESS, {"GG_TERM_LINEAR_MAX_ARITY": "2"}))
    if "pairs" in wanted:
        corpus.append(("pairs", f"{LIT}/term_linear_pairs.mlir", {}))
    if "probes" in wanted:
        for n in (1, 2):
            path = f"{tmp}/probes{n}_8.mlir"
            with open(path, "w") as f:
                subprocess.run([sys.executable, f"{LIT}/Inputs/nest_probes_round{n}.py", "8"],
                               stdout=f, check=True)
            corpus.append(("probes", path, {}))
    for group, path, env in corpus:
        for fn in functions(path):
            for setting, flags in SETTINGS:
                trace = f"{tmp}/trace"
                row = {"group": group, "file": os.path.basename(path), "function": fn,
                       "setting": setting, "flags": " ".join(flags),
                       "env": " ".join(f"{k}={v}" for k, v in env.items()),
                       "load1": round(os.getloadavg()[0], 2)}
                start = time.time()
                try:
                    done = subprocess.run([a.driver, path, f"--function={fn}", f"--log={trace}"] + flags,
                                          capture_output=True, text=True, timeout=a.timeout,
                                          env={**os.environ, **env})
                    row["seconds"] = round(time.time() - start, 2)
                    result = json.loads(done.stdout)[0]
                    row.update(verdict=result["verdict"], reason=result["reason"],
                               q_proposer=result["proposal"]["queries"],
                               rank_candidates=result["proposal"]["rank_candidates"],
                               kept=result["proposal"]["invariants_kept"],
                               failure=result["proposal"]["failure"],
                               origins="; ".join(sorted(set(origins(result.get("certificate", {}), [])))))
                except subprocess.TimeoutExpired:
                    row.update(seconds=round(time.time() - start, 2), verdict="TIMEOUT")
                except Exception as error:  # a crash or no JSON: recorded, not hidden
                    row.update(seconds=round(time.time() - start, 2), verdict="ERROR", reason=repr(error))
                lines = open(trace).read().splitlines() if os.path.exists(trace) else []
                queries = [l for l in lines if re.search(r" q=\d+ stage=", l)]
                row["q_total"] = len(queries)
                row["q_cegis_synthesis"] = sum('stage="(declare-const a0 Int)"' in l for l in queries)
                row["q_unknown"] = sum("answer=UNKNOWN" in l for l in queries)
                row["trace_lines"] = len(lines)
                if os.path.exists(trace):
                    os.remove(trace)
                rows.append(row)
                print(json.dumps(row), file=log, flush=True)

driver = os.path.realpath(a.driver)
head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
status = subprocess.run(["git", "-C", ROOT, "status", "--short"], capture_output=True, text=True).stdout
json.dump({"experiment": "cegis baseline", "settings": dict(SETTINGS), "timeout": a.timeout, "runs": 1,
           "solver_limits": "driver defaults: --rlimit=20000000 --timeout-ms=10000",
           "trace": "--log=<file> on every run",
           "driver": driver, "driver_sha256": hashlib.sha256(open(driver, "rb").read()).hexdigest(),
           "driver_source_stated": a.driver_source, "checkout_head": head, "checkout_status": status,
           "measured": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows},
          open(a.out + ".json", "w"), indent=1)
keys = ["group", "file", "function", "setting", "env", "verdict", "q_proposer", "q_total",
        "q_cegis_synthesis", "q_unknown", "rank_candidates", "kept", "seconds", "load1", "origins",
        "failure", "reason"]
with open(a.out + ".csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
