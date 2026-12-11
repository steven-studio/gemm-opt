#!/usr/bin/env python3
"""Compares two files of uncapped_measure.py: totals a corpus, and every function that differs
in verdict, queries, kept, or candidate counts.   uncapped_compare.py <capped.json> <uncapped.json>"""
import json, sys
A, B = (json.load(open(p))["rows"] for p in sys.argv[1:3])
assert [(r["group"], r["function"]) for r in A] == [(r["group"], r["function"]) for r in B]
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
        print(f"| {x['group']} | `{x['function']}` | {c('verdict')} | {c('candidates')} | {c('r6')} | {c('r7')} | {c('triples')} | "
              f"{c('queries')} | {c('kept')} | {c('seconds')} | {y.get('failure', '')} |")
