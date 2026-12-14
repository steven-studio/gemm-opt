#!/usr/bin/env python3
"""Compares two files of uncapped_measure.py: totals a corpus, and every function that differs
in verdict, queries, kept, or candidate counts.   uncapped_compare.py <capped.json> <uncapped.json>"""
import json, sys
import statistics
def load(p):
    """One row a function: the runs' seconds as a list and their median; the other fields must agree."""
    d = json.load(open(p)); out = {}
    print(f"{d['mode']}: driver {d.get('driver', 'not recorded')} sha256 {d.get('driver_sha256', '-')[:12]} "
          f"built from {d.get('driver_commit_stated', 'not recorded')}, runs {d.get('runs', 1)}")
    for r in d["rows"]:
        k = (r["group"], r["file"], r["function"]); rest = {x: v for x, v in r.items() if x not in ("seconds", "run", "load1")}
        if k in out:
            assert {x: v for x, v in out[k].items() if x not in ("seconds", "all_seconds")} == rest, k
            out[k]["all_seconds"].append(r["seconds"])
        else:
            out[k] = dict(rest, all_seconds=[r["seconds"]])
    for r in out.values():
        r["seconds"] = statistics.median(r["all_seconds"])
    return list(out.values())
A, B = (load(p) for p in sys.argv[1:3])
print()
assert [(r["group"], r["file"], r["function"]) for r in A] == [(r["group"], r["file"], r["function"]) for r in B]
g = lambda r, k: r.get(k, 0) or 0
print("| corpus | functions | candidates A -> B | queries A -> B | seconds A -> B | x seconds | verdict changes | timeouts B |")
print("|---|---|---|---|---|---|---|---|")
for grp in dict.fromkeys(r["group"] for r in A):
    a = [r for r in A if r["group"] == grp]; b = [r for r in B if r["group"] == grp]
    sa, sb = sum(r["seconds"] for r in a), sum(r["seconds"] for r in b)
    print(f"| {grp} | {len(a)} | {sum(g(r,'candidates') for r in a)} -> {sum(g(r,'candidates') for r in b)} | "
          f"{sum(g(r,'queries') for r in a)} -> {sum(g(r,'queries') for r in b)} | {sa:.1f} -> {sb:.1f} | {sb/sa:.2f} | "
          f"{sum(x['verdict'] != y['verdict'] for x, y in zip(a, b))} | {sum(r['verdict'] == 'TIMEOUT' for r in b)} |")
print()
print("| corpus | function | verdict A -> B | candidates | r6 | r7 | triples | queries | kept | seconds | failure B |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for x, y in zip(A, B):
    if any(x.get(k) != y.get(k) for k in ("verdict", "queries", "kept", "candidates", "r6", "r7", "triples", "ranks")):
        c = lambda k: f"{x.get(k, '-')} -> {y.get(k, '-')}"
        x, y = dict(x, seconds=x["all_seconds"]), dict(y, seconds=y["all_seconds"])
        print(f"| {x['group']} | `{x['function']}` | {c('verdict')} | {c('candidates')} | {c('r6')} | {c('r7')} | {c('triples')} | "
              f"{c('queries')} | {c('kept')} | {c('seconds')} | {y.get('failure', '')} |")
