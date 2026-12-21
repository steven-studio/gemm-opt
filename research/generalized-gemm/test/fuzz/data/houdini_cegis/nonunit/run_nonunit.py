#!/usr/bin/env python3
"""Runs the termination report once on every function of nonunit_probes.mlir and keeps what
it printed, as it printed it:

  raw/<function>.json    stdout of the driver
  raw/<function>.stderr  stderr (GG_TERM_CANDIDATE_COUNTS=1 writes the candidate counts there)
  raw/<function>.trace   the --log trace

and, apart from the driver, what every entry of the function does (the exhaustive oracle,
test/fuzz/termination_exhaustive.py, which executes the MLIR text with Python integers).
The summary (<out>.json) is read from those files and from the oracle; nothing in it is
written by hand.

  python3 run_nonunit.py --driver <generalized-gemm-termination-report> --out results

With --env and --flag the same is run under a switch, and --raw names the directory:

  python3 run_nonunit.py --driver <...> --env GG_TERM_INV_CEGIS=1 --raw raw_inv_cegis \
      --out results_inv_cegis

The invariant CEGIS is on by default now, so a run without --env has it (only where no rank
is found); --env GG_TERM_INV_CEGIS=0 gives the run without it. The results kept beside this
file were made before that, when it was off unless GG_TERM_INV_CEGIS was set.
"""
import argparse, collections, hashlib, json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
FUZZ = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, FUZZ)
import termination_exhaustive as te  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--driver", required=True)
ap.add_argument("--driver-source", default="", help="what the driver was built from, as stated")
ap.add_argument("--input", default=os.path.join(HERE, "nonunit_probes.mlir"))
ap.add_argument("--out", required=True)
ap.add_argument("--timeout", type=int, default=300)
ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the driver; may repeat")
ap.add_argument("--flag", action="append", default=[], help="one more driver flag; may repeat")
ap.add_argument("--raw", default="raw", help="the directory of the raw outputs, beside this file")
a = ap.parse_args()

raw = os.path.join(HERE, a.raw) if not os.path.isabs(a.raw) else a.raw
extra = dict(e.split("=", 1) for e in a.env)
os.makedirs(raw, exist_ok=True)
text = open(a.input).read()
rows = []
for function in te.parse_module(text):
    name = function.name
    paths = {k: os.path.join(raw, f"{name}.{k}") for k in ("json", "stderr", "trace")}
    command = [a.driver, a.input, f"--function={name}", f"--log={paths['trace']}"] + a.flag
    env = dict(os.environ, GG_TERM_CANDIDATE_COUNTS="1", **extra)
    started = time.time()
    done = subprocess.run(command, capture_output=True, text=True, timeout=a.timeout, env=env)
    seconds = time.time() - started
    open(paths["json"], "w").write(done.stdout)
    open(paths["stderr"], "w").write(done.stderr)
    row = {"function": name, "command": " ".join(["GG_TERM_CANDIDATE_COUNTS=1"] + a.env + command),
           "exit": done.returncode, "seconds": round(seconds, 3), "load1": os.getloadavg()[0]}
    if done.returncode == 0:
        result = json.loads(done.stdout)[0]
        proposal = result.get("proposal", {})
        row.update(verdict=result["verdict"], reason=result.get("reason", ""),
                   proposal=proposal, conflict=result.get("conflict", ""),
                   stops=[s.get("status") for s in result.get("stops", [])])
        if "certificate" in result:
            row["origins"] = [l["origin"] for l in te.walk_levels(result["certificate"]["levels"])]
    trace = open(paths["trace"]).read().splitlines() if os.path.exists(paths["trace"]) else []
    answers = collections.Counter(m.group(1) for line in trace
                                  for m in [re.search(r" answer=(\w+)", line)] if m)
    row["trace_lines"] = len(trace)
    row["trace_answers"] = dict(answers)
    row["trace_verdict_line"] = next((l for l in trace if "event=verdict" in l), "")
    row["stderr"] = done.stderr.strip()
    row["synthesized"] = [l for l in done.stderr.splitlines() if l.startswith("[inv-cegis]")]
    row["q_synthesis"] = sum(1 for l in trace if 'stage="invariant synthesis' in l)

    # The oracle, with nothing of the driver in it.
    _, _, numbering = te.layout(function)
    outcomes = collections.Counter()
    diverging = []
    for point, memory in te.entries(function):
        kind = te.outcome(function, point, memory, numbering)
        outcomes[kind] += 1
        if kind != "RET" and len(diverging) < 5:
            diverging.append([list(point), kind])
    row["oracle_outcomes"] = dict(outcomes)
    row["oracle_not_returning"] = diverging
    rows.append(row)
    print(f"{name:22s} {row.get('verdict', 'ERROR'):32s} q={sum(answers.values()):4d} "
          f"{seconds:6.2f}s oracle={dict(outcomes)}", flush=True)

head = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
status = subprocess.run(["git", "-C", HERE, "status", "--porcelain"], capture_output=True, text=True).stdout
json.dump({"experiment": "non-unit coefficient probes, one run each",
           "driver": os.path.abspath(a.driver),
           "driver_sha256": hashlib.sha256(open(a.driver, "rb").read()).hexdigest(),
           "driver_source_stated": a.driver_source,
           "input": os.path.abspath(a.input),
           "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
           "solver_limits": "driver defaults" + ("; " + " ".join(a.flag) if a.flag else ""),
           "environment": ["GG_TERM_CANDIDATE_COUNTS=1"] + a.env,
           "checkout_head": head, "checkout_status": status,
           "measured": time.strftime("%Y-%m-%d %H:%M:%S"), "rows": rows},
          open(a.out + ".json", "w"), indent=1)
