# Triples of loop-carried variables: an A/B record (2026-12-11)

An experiment, not a result to build on yet. Branch `exp/houdini-triples`, on top of
`exp/houdini-linear-pairs` at c47c787.

**What is tried.** One more Houdini candidate in `TerminationProposers.cpp`: `x + y + z == v`
for three variables of a cut that one block carries, `v` as in relation 6 (a parameter, zero, a
closed value one of them takes) and, in the mode `derived`, also the one closed value of a
state that no loop carries, where it is no constant (`%t = n + k` of `sum3_stall`). On this
branch `derived` is the default; `GG_TERM_TRIPLES=off` or `=basic` changes it.

**A and B.** A is c47c787. B is c47c787 with this branch's change to
`TerminationProposers.cpp` (the source measured was compared byte for byte with the one
committed here, before one comment line was reworded). Z3 as in the build tree of the day, 8
bits, one run a function, one tree after the other.

| File | What |
| --- | --- |
| `measure-A.json`, `measure-B.json` | `termination_probe_measure.py` on A and B, unchanged. The `driver` field of B is the path of a build tree that no longer exists. |
| `tri_counts.py` | candidate counts per function over the same corpus and `term_linear_pairs.mlir` |
| `tri_run.py` | `sum3_stall` alone, three runs under one mode |

**Measured.**

| | A c47c787 | B derived |
| --- | --- | --- |
| Verdicts changed | | `sum3_stall` only: UNKNOWN to PROVEN_TERMINATING |
| Probes (50): queries / kept / ranks / seconds | 3736 / 5347 / 182 / 40.8 | 3736 / 5347 / 182 / 41.4 |
| Regression (63): queries / kept / ranks / seconds | 3427 / 2769 / 281 / 46.6 | 3427 / 2769 / 281 / 46.8 |
| `sum3_stall`: queries / kept / ranks / seconds | 489 / 34 / 96 / 3.89 | 23 / 36 / 1 / 0.65 |
| Candidates made, 119 functions that have any | 60938 | 60958 |
| Functions for which triples are made | | 2: `sum3_stall` (8), `c3_step_offset_pair` (12) |

No function of the 113 of `termination_probe_measure.py` changed in verdict, queries, kept or
ranks. With `basic` (no derived value) `sum3_stall` stays UNKNOWN: 489 queries, 400
candidates, 6 of them triples. The exhaustive oracle on B: 0 disagreements on
`term_linear_pairs.mlir` and the round 1 nest probes at 4 bits
(`linear_pairs_oracle.py`), and on 600 programs of seed 1 with the catalogue
(`termination_exhaustive.py`). The lit tests `term_*.mlir` on B: 8 of 9 passed, and
`term_linear_pairs.mlir` failed only at the pin of `sum3_stall` as UNKNOWN, which this
branch changes to PROVEN_TERMINATING.

**Not known.**

- The cost where many triples are made. Of 123 functions two carry three or more variables in
  one block, and 20 triple candidates were made in all: the corpus does not exercise the
  relation, so its unchanged numbers do not show that it is cheap. Eight variables in one
  block give 56 triples, which meets the bound of 150 candidates.
- A benefit beyond `sum3_stall`, a probe written for this shape.
- The full CTest, the unit tests and the mutation tests were not run.

## Stress probes: many variables at one header (`stress/`)

`stress/gen_stress.py` writes `stress/multi_var.mlir`: `multi_var_4`, `multi_var_6`, `multi_var_8`,
one header carrying 4, 6, 8 loop-carried i8 variables. `v0` counts up to the sum of the budgets'
starts, each step takes one from the first budget that is not 0, and the loop stalls when all are
0. The invariant that kills the stall is the sum of all N variables, which neither pairs nor
triples state, so Houdini runs to the end and the verdict is `UNKNOWN` with both drivers.

    python3 stress/run_stress.py <driver A> <driver B>     # three runs each, GG_TERM_CANDIDATE_COUNTS=1

A = `c47c787`, B = this branch's source (default `derived`), measured 2026-12-12, i8, seconds are
the median of three runs. Raw: `stress/stress.log`, `stress/stress-results.json`.

| function | candidates A -> B | triples | at the triples' bound (150) | queries A -> B | seconds A -> B |
|---|---|---|---|---|---|
| `multi_var_4` | 641 -> 673 | 32 | no | 576 -> 576 | 5.33 -> 5.37 |
| `multi_var_6` | 845 -> 995 | 150 | yes | 979 -> 978 | 20.77 -> 20.77 |
| `multi_var_8` | 927 -> 1077 | 150 | yes | 1020 -> 1019 | 49.66 -> 49.83 |

No triple is kept in any of the three (`invariants_kept` 53 / 73 / 91 with both drivers). Not
measured: which triples the bound cuts at 6 and 8 variables; a loop where some triples are kept.
