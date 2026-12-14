#!/usr/bin/env python3
import json, os, subprocess, sys, time, statistics
HERE = os.path.dirname(os.path.abspath(__file__))
probes = os.path.join(HERE, "multi_var.mlir")
drivers = {"A:c47c787": sys.argv[1], "B:triples-derived": sys.argv[2]}
rows = []
for fn in ("multi_var_4", "multi_var_6", "multi_var_8"):
    for tag, drv in drivers.items():
        env = dict(os.environ, GG_TERM_CANDIDATE_COUNTS="1"); env.pop("GG_TERM_TRIPLES", None)
        ts = []
        for run in range(3):
            t = time.time()
            p = subprocess.run([drv, probes, f"--function={fn}"], capture_output=True, text=True, env=env, timeout=1800)
            dt = time.time() - t; ts.append(dt)
            r = json.loads(p.stdout)[0]; pr = r["proposal"]
            print(f"{fn} {tag:18} run{run+1} {r['verdict']:8} q={pr['queries']:5} kept={pr['invariants_kept']:4} ranks={pr['rank_candidates']:4} {dt:6.2f}s failure={pr['failure']!r}", flush=True)
            print("   stderr:", p.stderr.strip(), flush=True)
        rows.append(dict(function=fn, driver=tag, verdict=r["verdict"], queries=pr["queries"], kept=pr["invariants_kept"],
                         ranks=pr["rank_candidates"], stderr=p.stderr.strip(), seconds=ts, median=statistics.median(ts)))
json.dump(rows, open(os.path.join(HERE, "stress-results.json"), "w"), indent=1)
