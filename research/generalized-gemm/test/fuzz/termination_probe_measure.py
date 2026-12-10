#!/usr/bin/env python3
"""Measures the termination report on the nest probes and on the regression corpus, one run a
function: verdict, Z3 queries, invariants kept, rank candidates, seconds.

  termination_probe_measure.py <driver> <lit-dir> <loops8.mlir> <out.json>

<lit-dir> is test/lit (the probes come from its Inputs/nest_probes_round*.py at 8 bits),
<loops8.mlir> the catalogue the build writes. The table of docs/GENERALIZED_GEMM_G2A.md,
"Invariant candidates for nests", is this script's summary at three trees.
"""
import json, re, subprocess, sys, time, os, collections, tempfile
driver, lit, loops, out = sys.argv[1:5]
scratch = tempfile.mkdtemp()
for n in (1, 2):
    with open(f"{scratch}/probes{n}_8.mlir", "w") as f:
        subprocess.run([sys.executable, f"{lit}/Inputs/nest_probes_round{n}.py", "8"], stdout=f, check=True)
CORPUS = [
    ("probes", f"{scratch}/probes1_8.mlir", []),
    ("probes", f"{scratch}/probes2_8.mlir", []),
    ("regression", loops, []),
    ("regression", f"{lit}/term_verdicts.mlir", []),
    ("regression", f"{lit}/term_scope.mlir", ["--replay-fuel=4096"]),
    ("regression", f"{lit}/term_records.mlir", ["--replay-fuel=1000"]),
    ("regression", f"{lit}/term_relations.mlir", ["--lower-structured", "--index-bit-width=64"]),
]
PROVEN = ("PROVEN_TERMINATING", "PROVEN_TERMINATING_IF_DEFINED")
rows = []
for group, path, flags in CORPUS:
    names = re.findall(r"^func\.func @(\w+)\(.*\{\s*$", open(path).read(), re.M)
    for name in names:
        t = time.time()
        try:
            p = subprocess.run([driver, path, f"--function={name}"] + flags, capture_output=True, text=True, timeout=900)
            r = json.loads(p.stdout)[0]
            row = dict(verdict=r["verdict"], reason=r["reason"], failure=r["proposal"]["failure"],
                       z3_queries=r["proposal"]["queries"], invariants_kept=r["proposal"]["invariants_kept"],
                       rank_candidates=r["proposal"]["rank_candidates"],
                       checker_obligations=len(r.get("obligations", [])))
        except Exception as e:
            row = dict(verdict="ERROR", reason=str(e)[:200], failure="", z3_queries=0, invariants_kept=0, rank_candidates=0, checker_obligations=0)
        row.update(group=group, file=os.path.basename(path), flags=flags, function=name, seconds=round(time.time() - t, 2))
        rows.append(row)
        print(f"{row['file']:22} {name:30} {row['verdict']:30} q={row['z3_queries']:5} kept={row['invariants_kept']:4} {row['seconds']:7.2f}s", flush=True)
summary = {}
for g in ("probes", "regression"):
    rs = [r for r in rows if r["group"] == g]
    summary[g] = dict(functions=len(rs), decided=sum(r["verdict"] != "UNKNOWN" and r["verdict"] != "ERROR" for r in rs),
                      proven=sum(r["verdict"] in PROVEN for r in rs), unknown=sum(r["verdict"] == "UNKNOWN" for r in rs),
                      verdicts=dict(collections.Counter(r["verdict"] for r in rs)),
                      z3_queries=sum(r["z3_queries"] for r in rs), invariants_kept=sum(r["invariants_kept"] for r in rs),
                      rank_candidates=sum(r["rank_candidates"] for r in rs), seconds=round(sum(r["seconds"] for r in rs), 1))
json.dump(dict(driver=driver, summary=summary, rows=rows), open(out, "w"), indent=1)
print(json.dumps(summary, indent=1))
