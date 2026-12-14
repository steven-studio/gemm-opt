#!/usr/bin/env python3
"""multi_var_4/6/8 (../triples_ab/stress/multi_var.mlir, i8) with the invariant CEGIS off (A,
GG_TERM_INV_CEGIS=0, since it is on by default) and on (B,
GG_TERM_INV_CEGIS=1); no GG_TERM_LINEAR_MAX_ARITY, so the general equalities are
made. One run each. Keeps, under multi_var_inv_cegis/, the driver's stdout, stderr and --log
trace of every run, and writes the summary read from them.

  python3 multi_var_inv_cegis.py --driver <generalized-gemm-termination-report>
"""
import argparse, collections, hashlib, json, os, re, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
INPUT = os.path.join(HERE, "..", "triples_ab", "stress", "multi_var.mlir")
ap = argparse.ArgumentParser()
ap.add_argument("--driver", required=True)
ap.add_argument("--driver-source", default="")
a = ap.parse_args()
out = os.path.join(HERE, "multi_var_inv_cegis")
os.makedirs(out, exist_ok=True)
rows, lines = [], []
for fn in ("multi_var_4", "multi_var_6", "multi_var_8"):
    for label, extra in (("A", {"GG_TERM_INV_CEGIS": "0"}), ("B", {"GG_TERM_INV_CEGIS": "1"})):
        base = os.path.join(out, f"{fn}.{label}")
        env = {k: v for k, v in os.environ.items() if not k.startswith("GG_TERM_")}
        env.update(extra)
        command = [a.driver, INPUT, f"--function={fn}", f"--log={base}.trace"]
        started = time.time()
        done = subprocess.run(command, capture_output=True, text=True, env=env, timeout=600)
        seconds = time.time() - started
        open(base + ".json", "w").write(done.stdout)
        open(base + ".stderr", "w").write(done.stderr)
        result = json.loads(done.stdout)[0]
        trace = open(base + ".trace").read().splitlines()
        answers = collections.Counter(m.group(1) for l in trace
                                      for m in [re.search(r" answer=(\w+)", l)] if m)
        row = {"function": fn, "setting": label, "env": extra, "exit": done.returncode,
               "command": " ".join([f"{k}={v}" for k, v in extra.items()] + command),
               "verdict": result["verdict"], "reason": result["reason"],
               "q_total": sum(answers.values()), "q_proposer": result["proposal"]["queries"],
               "answers": dict(answers),
               "solver_timeouts": sum(1 for l in trace if 'detail="timeout"' in l),
               "q_synthesis": sum(1 for l in trace if 'stage="invariant synthesis' in l),
               "seconds": round(seconds, 3), "load1": os.getloadavg()[0],
               "inv_cegis": [l for l in done.stderr.splitlines() if l.startswith("[inv-cegis]")]}
        rows.append(row)
        line = (f"{label} {fn:12s} {row['verdict']:20s} q_total={row['q_total']:3d} "
                f"q_proposer={row['q_proposer']:3d} z3_unknown={answers.get('UNKNOWN', 0)} "
                f"timeouts={row['solver_timeouts']} synthesis_q={row['q_synthesis']} "
                f"{seconds:5.2f}s | {row['reason']}")
        lines += [line] + ["     " + l for l in row["inv_cegis"]]
        print(lines[-1 - len(row["inv_cegis"])], *lines[len(lines) - len(row["inv_cegis"]):], sep="\n", flush=True)
json.dump({"experiment": "multi_var with the invariant CEGIS off and on, one run each",
           "driver": os.path.abspath(a.driver),
           "driver_sha256": hashlib.sha256(open(a.driver, "rb").read()).hexdigest(),
           "driver_source_stated": a.driver_source, "input": os.path.abspath(INPUT),
           "solver_limits": "driver defaults",
           "checkout_head": subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "measured": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows},
          open(os.path.join(out, "summary.json"), "w"), indent=1)
open(os.path.join(out, "summary.log"), "w").write("\n".join(lines) + "\n")
