# Relation 6 as one generator of linear equalities

Branch `exp/houdini-linear-general`, cut from `exp/houdini-uncapped` (`19cf7bd`). The loops of two
and of three variables in `Proposer::invariantCandidates`
(`lib/GeneralizedGemm/TerminationProposers.cpp`) are one generator, the local `linearEqualities`:
`c1 x1 + ... + cn xn == v`, every `c` in {-1, 0, 1}, at least two not 0, at least one 1. A pair, a
triple and the sum of all the variables are that rule at k = 2, 3, n. Relation 7 is as it was.

Passes, in this order (it decides what a bound cuts): (a) k = 2, every sign, before relation 7,
as before; (b) k >= 3, all +, from k = n down to 3; (c) k >= 3, mixed signs, from k = 3 up.
b and c: after relation 7, variables of one block only, one bound for both.

| limit | default | switch |
|---|---|---|
| `maxInvariantCandidates`, and the quarter of it for a, for relation 7, for b + c | 600 / 150 | `GG_TERM_UNCAPPED=1` |
| variables of a cut (relations 6 and 7) | 8 | `GG_TERM_LINEAR_MAX_VARS` |
| variables one equality names (k) | all | `GG_TERM_LINEAR_MAX_ARITY` (2: pass a alone) |
| signs at k >= 3 | all | `GG_TERM_LINEAR_SIGNS=plus` (no pass c) |
| parameters as values | 4 | none |
| closed values a state | 3 | none |

Equalities at k >= 2 without a bound, before the values and the guarded copies: 3^n - 2^n - n
(61, 659, 6297 at n = 4, 6, 8), of them all + : 2^n - n - 1 (11, 57, 247). DERIVED, not measured.

## Checked (MEASURED, 2026-12-12, defaults, one run a function)

`small-check.json`: `uncapped_measure.py --mode capped --only stress,pairs`, driver built from the
working tree that this commit records (the file says "not stated" and a dirty checkout: it was
measured before the commit).

| function | verdict `19cf7bd` -> here | queries | seconds here |
|---|---|---|---|
| `multi_var_4` | UNKNOWN -> PROVEN_TERMINATING | 576 -> 29 | 1.12 |
| `multi_var_6` | UNKNOWN -> PROVEN_TERMINATING | 978 -> 39 | 2.42 |
| `multi_var_8` | UNKNOWN -> PROVEN_TERMINATING | 1019 -> 48 | 4.07 |

`multi_var_8` makes 150 equalities of k >= 3, `[k=6: 78, k=7: 64, k=8: 8]`: the sum of all first.
Of the 10 functions of `term_linear_pairs.mlir` only `sum3_stall` differs (48 more candidates,
the mixed signs of its triple; queries 23 -> 25; still PROVEN_TERMINATING).

`llvm-lit --filter 'term_'`: 9 of 9 pass. `ctest -R termination`: 7 of 7 pass. Both in a separate
build of this source.

Not run: probes and regression corpora (A/B against `19cf7bd`), the growth without bounds,
`termination_mutation.py`, the other 37 CTests. `GG_TERM_TRIPLES` is gone (`=off` is
`GG_TERM_LINEAR_MAX_ARITY=2`; `=basic` has no successor).
