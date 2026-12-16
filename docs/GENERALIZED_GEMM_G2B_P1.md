# Generalized GEMM recognition: G2b P1, the modular distance by residue class (T2p)

P1 is the first piece of G2b (`docs/GENERALIZED_GEMM_G2A.md`, "Left for G2b"). It adds one
rank template to the untrusted proposer: T2's modular distance for a loop variable whose
step is not one constant but one constant per residue class modulo 2, 4 or 8. It proves
`c_wrap` (`i += 3` where `i` is even, `i += 7` where it is odd, wrapping) at the full
domain. Nothing in the checker changes.

Base: `2ed3da8` (branch `exp/houdini-cegis`); this work is on `feat/p1-periodic-rank`.

Each claim below carries the kind of evidence it has:

- **VERIFIED**: read in the source at the place cited.
- **MEASURED**: a run whose command and output are in "Validation".
- **MODEL**: exhaustive at i8 or i4 in the Python models of
  `research/generalized-gemm/test/fuzz/termination_periodic_cwrap.py` and
  `termination_periodic_model.py`. Those model the loops from their MLIR text. They are
  not the importer, the evaluator or the checker.
- **DERIVED**: the derivation is written here.
- **UNKNOWN**: not established.

## What was there

`c_wrap` (`research/generalized-gemm/test/lit/Inputs/gen_loops.py`, `piecewise(3, 7, "")`)
is `i = 0; while (i <s n) { if (remsi(i, 2) == 0) i += 3 else i += 7 }` with no overflow
flag. VERIFIED.

T2 (`Proposer::modularDistances`, `lib/GeneralizedGemm/TerminationProposers.cpp`) takes one
model per path of the SCC and reads `x' - x` in it. Two paths with different samples give
no candidate for that variable, and so does an even step. Its candidates are
`c⁻¹·(t − x)` at the variable's width, `t` being 0 or the other side of a leaving
comparison. Whether the step is constant is left to the checks. VERIFIED. `c_wrap` has the
steps 3 and 7, so T2 proposes nothing for it.

With the scope `n ≤ 121` the guard distance `n − i` (T1, at `w + 2`) is a rank. At
`n ≤ 122` it has exactly one violating state, `i = 121, n = 122`: 121 is odd, 128 wraps to
−128. MODEL. No run from `i = 0` reaches 121, and `c_wrap` terminates for all 256 values of
`n`, in at most 77 steps. MODEL. So the `UNKNOWN` at `n ≤ 122` was not a wrap that happens:
excluding `i = 121` needs "`i` is 0 or 3 modulo 10", which Houdini's candidates (low one to
three bits, and 3, 5, 7 as moduli) cannot say. DERIVED from the candidate list, VERIFIED
there.

## The rank

Let `x` have width `w`, `m = 2^j`, and let the step depend on the class `r = x mod m`
only: `x' = x + a_r (mod 2^w)`.

Because `m` divides `2^w`, the class after the step, `s(r) = (r + a_r) mod m`, is a
function of `r`, wrap or not. DERIVED. (An odd modulus has no such map: at i8,
`255 + 1 = 0` takes class 0 modulo 3 to class 0. MODEL.)

Look for an offset per class and an odd `c` such that `y(x) = x + δ(x mod m)` steps by `c`
everywhere:

    δ(s(r)) − δ(r) + a_r = c   (mod 2^w)   for every class r.

Around a cycle of `s` of length `L` and step sum `S` the offsets cancel: `L·c = S
(mod 2^w)`. With `L = 2^l·q`, `q` odd:

    c = (S >> l) · q⁻¹   (mod 2^(w−l)),

which needs `2^l | S`, and `c` is odd exactly when the lowest set bit of `S` is bit `l`.
The low `w − l` bits of `c` are fixed and the `l` high ones are free. Several cycles must
agree on the bits they both fix. On a cycle the offsets follow forwards from one that is
0; off the cycles, backwards: `δ(r) = δ(s(r)) + a_r − c`. DERIVED.

The candidate, for a target `t`:

    R = c⁻¹ · (y(t) − y(x))   (mod 2^w),     y(v) = v + δ(v mod m).

**Descent.** If `y' = y + c` on a path and `t` is not changed by it, `R' = R − 1
(mod 2^w)`. So `R' <u R` if and only if `R ≠ 0`, that is `y(x) ≠ y(t)`. Where `y` is
injective this is `x ≠ t`, which `x <s t` implies: no overflow argument and no invariant.
DERIVED.

**Bound.** None is owed. A rank is a bit-vector ordered by unsigned `<`
(`TerminationCertificate.h`, the comment on `TerminationCertificate`;
`descentViolation` in `TerminationObligations.cpp` compares with `Ult`/`Ule`). VERIFIED.

**`c_wrap`.** `m = 2`, `a = (3, 7)`, one cycle with `L = 2`, `S = 10`: `c = 5` modulo 128.

| Width | c | c⁻¹ | δ(even), δ(odd) | States violating strict descent |
| --- | --- | --- | --- | --- |
| i8 | 5 | 205 | 0, 2 | 0 |
| i8 | 133 | 77 | 0, 130 | 0 |
| i4 | 5 | 13 | 0, 2 | 0 |
| i4 | 13 | 5 | 0, 10 | 0 |

MODEL, over every state and every `n`, with no invariant. The rank the proposer finds at
i8 is the first row, `205·((n + 2·(n&1)) − (i + 2·(i&1)))`. MEASURED.

## Boundary cases

| Case | What happens | Evidence |
| --- | --- | --- |
| Target `n` instead of `y(n)` | 3 violations at i8, all with `n` odd and `i = n − 2`: (121, 123), (123, 125), (125, 127). Sound for `n ≤ 122` | MODEL; the checker refuses it at the full domain and at `n ≤ 123`, accepts it at `n ≤ 122`: MEASURED |
| Target 0 or `y(0)` | 124 violations at i8 | MODEL; refused: MEASURED |
| `x ≤s n` | the target is `y(n + 1)`. One violation, `i = −128, n = 127`, where `n + 1` wraps and the loop diverges. None for `n ≤ 126` | MODEL; `c_le_wrap` is refuted at the full domain and proven at `n ≤ 126`: MEASURED |
| No odd `c`, and the loop diverges | `+1/+3` at `n` = 126, 127; `+1/+7` at `n` = 122 to 127 | MODEL; both refuted: MEASURED |
| No odd `c`, and the loop terminates | `+3/+6` (the odd class is a fixed point with `S = 6`); `5,1,1,1` modulo 4 (`L = 4`, `S = 8`) | MODEL; both `UNKNOWN`: MEASURED |
| The class does not decide the step | `remsi(i, 2) == 1` holds for positive odd `i` only: the odd class has two steps at every modulus, so there is no table | DERIVED; `c_pos_odd` diverges at `n` = 124 to 127 (MODEL) and is refuted: MEASURED |
| Steps that need a finer modulus | `3,3,7,7` modulo 4: the table modulo 2 has two steps in each class, the one modulo 4 gives `c` = 5 | MODEL; `c4_wrap` proven by T2p: MEASURED |
| `nsw` | `c_nsw` is proven by T1 before T2p is asked | MEASURED |

## Why the checker is not touched

- `adoptProofTerm` (`TerminationObligations.cpp`) rebuilds every integer operation and
  refuses only memory and float nodes. A T2p rank is `Const`, `Param`, `State`, `Add`,
  `Sub`, `Mul`, `And`, `ICmp`, `Ite`. VERIFIED. The `ite` is built with
  `TermContext::ite(Term condition, Term a, Term b)` (`SemanticTerm.h`; the condition is
  bv1 and the arms have one sort, `SemanticTerm.cpp`). VERIFIED.
- O5 and O6 are `descentViolation` over the path's own `postTerm`, discharged path by path
  in `Checker::dischargeLevel` (`TerminationCertificate.cpp`); the SCCs are recomputed
  there and not read from the certificate. VERIFIED.
- `CheckedVerdict` has a private constructor and a public `unknown` only. VERIFIED.
- What can go wrong in T2p costs a verdict and nothing else. A sample that is not the step,
  a wrong `c` or offset, a target the guard does not exclude: `attempt` fails, or, were it
  to pass, the checker's O5 or O6 does not discharge. No odd `c`, no table, or the solver
  not answering: no candidate, "no rank for the SCC". The query budget spent:
  `BudgetExhausted`, `UNKNOWN`.

The files changed outside the tests: `TerminationProposers.cpp` and its header's comment,
one proposer switch `TerminationLimits::periodicRanks` beside `farkasRanks` in
`TerminationCertificate.h` (the checker reads neither), and the flag `--periodic-ranks` of
`generalized-gemm-termination-report`.

## Implementation

All in `Proposer` (`TerminationProposers.cpp`).

- `ResidueTable { variable, bits, step[2^bits] }`. `residueSteps(x, bits, inside)` asks,
  for each path of the SCC and each class `r`, for a model of "scope, the invariant, the
  path's condition, and `x & mask = r`", and reads `x' − x` in it. `unsat`: the path is not
  enabled in that class. Two different steps in one class, or no answer: no table. Paths
  times `2^bits` queries.
- `PeriodicSolution { c, offset[] }`. `solvePeriodic(table)` is the arithmetic above and
  asks nothing. It returns at most two values of `c`: the free high bits zero, and the top
  bit set.
- `classOffset(v, bits, byClass)` is `byClass[v & mask]`, a chain of `ite`. (Until 2026-12-17 the rank was built with `normalized`, `v + δ(v & mask)`; see "64 bits".)
- `periodicDistances(component, inside)`: the variables are the states compared by a
  leaving comparison, as in T2. For each, `bits` = 1, 2, 3 (below the width) until a table
  exists; a table with one step everywhere is T2's case and is skipped. Targets: the other
  side of each comparison with `x`, that side `± 1` for `≤` and `≥`, and 0.
- It is the last family of `solveComponent`, after the Farkas search, and is not asked
  once the rank attempts are spent: a function that had a rank keeps it, with the same
  queries. MEASURED for the catalogue (see below).

## Tests

- Catalogue (`gen_loops.py`): `c4_wrap`, `c_le_wrap`, `c13_wrap`, `c17_wrap`, `c36_wrap`,
  `c5111_wrap`, `c_pos_odd`, at i8 and i4. The unit test's table expects, in that order,
  PT, RN, RN, RN, UK, UK, RN, and `c_wrap` PT. The exhaustive test at i4 runs every entry
  of every function against its verdict and each formula of each proof on each run.
- `testPeriodic` (`TerminationTest.cpp`): the origin of the rank of `c_wrap`; `UNKNOWN`
  with the switch off; proven at the scopes 121, 122, 127; the ranks of the table above
  written by hand and given to `checkCertificate`, with the refusals of "Boundary cases",
  a wrong inverse and wrong offsets; the guard distance accepted at `n ≤ 121` and refused
  at `n ≤ 122`.
- The old expectation "at `n ≤ 122` the proof must not survive" was true of the guard
  distance and of the proposer as it was, not of the loop. It is now two checks: that term
  is refused by the checker at 122, and with `periodicRanks` off the analysis is `UNKNOWN`.
- `termination_mutation.py` has a mutant "T2p removed", killed by the unit test (Validation).
- Since 2026-12-17: the table expects `c36_wrap` and `c5111_wrap` PT. `testPeriodic` also
  checks `c36_wrap` (the origin; `UNKNOWN` with the switch off; the even-step rank written
  by hand accepted, and refused with a wrong inverse, with the depth not counted, and in the
  odd-step form `y = i − 3`) and `c5111_wrap` (proven; the same certificate without its
  invariants refused; `UNKNOWN` with the switch off). Three more mutants: "T2p even step
  removed", "T2p depth not counted", "T2p residue invariants removed".

## Validation

2026-12-16, worktree `gemm-opt-p1`, build tree `build-p1` (Release, LLVM and MLIR from
`~/work/llvm-project/build`), `ninja -j4`.

| What | Command (in `build-p1`) | Result |
| --- | --- | --- |
| Build | `ninja -j4` (all 73 steps of `research/generalized-gemm`) | no error, no warning printed |
| Unit test | `./generalized-gemm-termination-test loops4.mlir loops8.mlir` | 152460 checks, 0 failures; exhaustive at i4: 35 proofs, 3009 entries, 12606 path segments; 5 min 47 s |
| Exhaustive oracle | `ctest -R generalized-gemm-termination-oracle` | Passed, 173 s |
| Obligation replay | `ctest -R generalized-gemm-termination-replay` | Passed, 533 s |

`generalized-gemm-termination-report loops8.mlir --function=c_wrap`, by scope:

| Scope of `n` | Verdict | Origin of the rank | Proposer queries | Rank candidates |
| --- | --- | --- | --- | --- |
| all | `PROVEN_TERMINATING`, O0 to O7 discharged (24 records) | T2p periodic distance | 268 | 40 |
| ≤ 121 | `PROVEN_TERMINATING` | T1 guard distance | 14 | 1 |
| ≤ 122 | `PROVEN_TERMINATING` | T2p periodic distance | 378 | 40 |
| ≤ 127 | `PROVEN_TERMINATING` | T2p periodic distance | 282 | 40 |
| all, `--periodic-ranks=false` | `UNKNOWN`, no rank for the SCC at L1 | | 254 | 39 |
| ≤ 122, `--periodic-ranks=false` | `UNKNOWN` | | 364 | 39 |

The other rows, full domain, i8 and i4 alike: `c4_wrap` `PROVEN_TERMINATING` by T2p;
`c_le_wrap`, `c13_wrap`, `c17_wrap`, `c_pos_odd` `REFUTED_NONTERMINATING`; `c36_wrap`,
`c5111_wrap` `UNKNOWN`; `c_nsw` `PROVEN_TERMINATING_IF_DEFINED` by T1. `c_le_wrap` at
`n ≤ 126` (i8): `PROVEN_TERMINATING` by T2p.

The whole catalogue (55 functions at each of i8 and i4) with `--periodic-ranks` on and
off: the verdict differs for `c_wrap` and `c4_wrap` only (`UNKNOWN` to
`PROVEN_TERMINATING`). No function proven with the switch off spends a different number of
proposer queries with it on. The 17 functions that have no rank either way (refuted or
`UNKNOWN`) spend 2 to 45 more.

`termination_mutation.py --only "T2p removed" --workers 1`, on a snapshot of this tree: the
baseline passes (oracle, unit test and the two lit tests the script runs), and the mutant
is killed by the unit test. The other mutants were not run.

Not run: the rest of the lit tests, and every suite other than those above.

## The even common step, and the classes a variable is never in

Added 2026-12-17 on the same branch. Evidence kinds as above; MODEL here is
`research/generalized-gemm/test/fuzz/termination_periodic_even_model.py` (exhaustive at
8, 6 and 5 bits; `--check` exits 1 unless the two loops below are as stated).

### Why the three loops had no rank

MEASURED (`test/fuzz/data/periodic_budget/per_function.txt`): at i8 `c36_wrap`,
`c5111_wrap` and `j_step_wrap` were `UNKNOWN` with no solver query unanswered. The cause is
the candidates, not the budget.

- `c36_wrap` (`+3` where `i` is even, `+6` where it is odd). DERIVED: the class map sends
  even to odd and odd to odd, the cycle is the odd class alone, and its step is 6: the
  common step `c` is even, and `solvePeriodic` returned nothing for an even `c`.
- `c5111_wrap` (`+5, +1, +1, +1` by `i mod 4`). DERIVED: one cycle of length 4 and sum 8,
  so `c = 2` modulo `2^(w-2)`: even again. MODEL: and no rank exists over all states. From
  `i = 4 (mod 8)` the run visits 4, 1, 2, 3 modulo 8 and never reaches 127, so at `n = 127`
  it does not end. The run from 0 is only ever at 0, 5, 6, 7 modulo 8. The first search has
  no invariant that says so.
- `j_step_wrap` (`i += k; k += 1`). VERIFIED in `gen_loops.py`: the step is another state,
  not a function of a residue of `i`. Not a loop of this template: see "Not done".

### The rank for c = 2^e · o, e > 0

DERIVED. With `y = x + toCycle[x mod m]` (for a class on a cycle its offset; for a class
off the cycles the sum of the steps that lead to one, plus that class's offset) and
`depth[x mod m]` the number of those steps,

    R(x) = ((o⁻¹ · ((T − y(x) + 2^e − 1) >> e)) mod 2^(w−e)) + depth[x mod m]

- On a cycle class `y' = y + c`, so `T − y` falls by `2^e·o`, its quotient by `2^e` falls by
  `o` modulo `2^(w−e)` whatever its low `e` bits are, and `R' = R − 1` modulo `2^(w−e)`.
- Off the cycles `y' = y` and the depth falls by one. The `w−e` bits leave room for the
  depth above them; with an odd `c` there is no such room, and the offsets are solved
  backwards as before.
- `R` is 0 on a cycle class where `y(x)` is `T` or up to `2^e − 1` above it. `T` is the
  first value at or above the target that is in a class modulo 8 the variable is ever in on
  a cycle, in the coordinate `y`: where the run leaves. Which classes those are is read
  from a `ResidueTable` at 3 bits under the invariants kept.

MODEL: 0 violations for `c36_wrap` with no invariant; for `c5111_wrap` 0 with the classes
0, 5, 6, 7 and 128 (at i8) with all classes. Other tables of the model (`+2/+2`,
`1,1,3,3`, `+4/+4`) have violations at states near the top of the range and are refused.

### The residue invariants

`residueInvariants` (called by `strengthen`, so only after a rank search that found
nothing): for each loop-carried variable of a cut, four at most, the candidates
`(x & 7) ≠ r` for each `r` (`x & (2^(w−1) − 1)` below four bits), each excused where the
variable is poison. Houdini over these alone, the invariants kept so far assumed and never
dropped. Where any is kept the ranks are searched once more under them, as after the
invariant CEGIS. `--periodic-ranks=false` switches this off too.

MEASURED: for `c5111_wrap` the classes 1, 2, 3, 4 are excluded, and the rank found by the
second search is T1's guard distance: under the invariant the run does not wrap. What T2p
adds for this loop is the invariant, not a rank. `testPeriodic` checks that the same
certificate without its invariants is refused.

The cost: a function with no rank and a kept residue invariant is searched twice.
MEASURED at i8: `b2_wrap` 83 to 134 queries, `c5111_wrap` 472 to 555, `c36_wrap` 432 to
465, `j_step_wrap` 90 to 100. A function that had a rank is not touched.

### Why the checker is still not touched

VERIFIED by `git diff 5687db6 -- lib include`: the only source file changed is
`TerminationProposers.cpp`. The new rank is a term given to `attempt` and then to
`checkCertificate` like every other; the new invariants enter through
`strengthenInvariants` and are checked by O3 and O4 like every other.

## 64 bits: what the solver cannot do within the budget

MEASURED (`test/fuzz/data/periodic_budget_p1b/offline/`, the strict descent query of the
accepted rank of `c_wrap` at i64, no limit, Z3's own resource count; the budget is
`rlimit` 20 000 000):

| Rank written as | Answer | rlimit count |
| --- | --- | --- |
| `c⁻¹·(y(n) − y(x))`, as before (`c_wrap_i64_strict.smt2`) | unsat | 28.7 M |
| `c⁻¹·(n − x) + k[n] − k[x]`, `k = c⁻¹·offset` (`v_half`) | unsat | 25.4 M |
| every product distributed by hand (`v_dist`) | none in 30 s | |
| the other `c` (`v_c2`) | unsat | 34.9 M |
| `c⁻¹` as a chain of shifts and adds (`v_chain_shl`) | none in 30 s | |
| `ite(R = 0, 0, R)` (`s1`); in `w+1` bits with the zero test apart (`s2`, `s3`) | 36.4 M; none in 40 s | |
| as before, the loop's class test a mask in place of `remsi` (`s7`) | unsat | 12.7 M |
| `v_half` with that class test (`s7_half`) | unsat | 7.6 M |
| "`R' = R − 1`" alone (`e_q179_eq`) | unsat | 6 348 |
| "`R ≠ 0`" alone (`e_q179_nz`) | unsat | 23 616 |

- The queries that fail at i64 are the descent queries of the right candidate (in the
  trace of `../periodic_budget`, `c_wrap` at i64: queries 180, 181 and 186 to 189, the two
  solutions with the target `y(n)`), not queries of
  candidates tried before it. T2p is the last family, and there is no budget shared between
  queries other than their number. Ordering the candidates differently cannot change this
  verdict. HYPOTHESIS, not tested: a different order could change the wall time.
- Each half of the descent is settled by Z3's preprocessing (the last two rows: the
  equalities are solved as polynomials). The unsigned comparison of the two is not, and is
  left to the bit level: `zp.cpp` shows the goal as `bvule` over two 64-bit constant
  products.
- The second row is what the proposer now builds for an odd `c`: the same value, the
  offsets multiplied by `c⁻¹` in the proposer and outside the product.

MEASURED end to end (`periodic_budget_p1b`): that rewriting did not bring any of the four
back at i64. `c_wrap`, `c4_wrap`, `k2_wrap` and `k4_wrap` are `UNKNOWN` at i64 as before;
`c36_wrap` is too. The i64 limit of T2p stands. UNKNOWN: whether any rank of this shape
has a descent query within the default budget at 64 bits; `k8_wrap` is proven there, in
both runs.

## Widths, before and after

MEASURED: `test/fuzz/data/periodic_budget` (before, commit `048c8a8`) and
`periodic_budget_p1b` (after), default budget (10 s, `rlimit` 2e7), T2p on. Single samples.

| Function | i8 | i16 | i32 | i64 |
| --- | --- | --- | --- | --- |
| `c36_wrap` | UK → PT | UK → PT | UK → PT | UK → UK |
| `c5111_wrap` | UK → PT | UK → PT | UK → PT | UK → PT |
| `j_step_wrap` | UK → UK | UK → UK | UK → UK | UK → UK |
| `c_wrap`, `c4_wrap`, `k2_wrap`, `k4_wrap` | PT → PT | PT → PT | PT → PT | UK → UK |
| `k8_wrap` | PT → PT | PT → PT | PT → PT | PT → PT |

No verdict of the other functions changed, with the switch on or off, and the functions
that were proven before spend the same number of queries. Seconds of `c36_wrap` after:
5, 208, 66, 199; of `c5111_wrap`: 6, 97, 101, 62. The 15 functions together with T2p on,
before → after: i8 36 → 42 s, i16 647 → 837 s, i32 358 → 517 s, i64 618 → 874 s; the
machine's load was not the same in the two runs (the runs with the switch off, whose
queries are identical, took 643 → 713 s at i16 and 414 → 485 s at i64).

## Validation, 2026-12-17

Worktree `gemm-opt-p1`, build tree `build-p1`, at most four processes at a time.

| What | Command | Result |
| --- | --- | --- |
| Build | `ninja -C build-p1 -j4` | no error, no warning printed |
| Unit test | `./generalized-gemm-termination-test loops4.mlir loops8.mlir` | 152863 checks, 0 failures; exhaustive at i4: 37 proofs, 3009 entries, 12606 path segments; 9 min 3 s beside three other processes |
| lit, all 48 files | `llvm-lit -j1 build-p1/lit` | 47 passed, `term_verdicts.mlir` failed; 1004 s |
| lit, `term_verdicts.mlir` after its change | `llvm-lit -j1 build-p1/lit --filter term_verdicts` | passed |
| Mutants | `termination_mutation.py --only "T2p removed,T2p even step removed,T2p depth not counted,T2p residue invariants removed" --workers 1` | baseline passes; 4 of 4 killed, each by the unit test |
| Model | `termination_periodic_even_model.py --check` | ok |
| Widths | see `test/fuzz/data/periodic_budget_p1b/README.md` | "Widths, before and after" |

- The first run of the unit test had one failure, in a check written that day: it expected
  the rank of `c5111_wrap` to be T2p's. It is T1's (see "The residue invariants"); the
  expectation was wrong and was changed.
- `term_verdicts.mlir` expected `UNKNOWN` for its `piecewise` function, the loop of
  `c_wrap`. That has been `PROVEN_TERMINATING` since T2p (`048c8a8`); the lit suite was not
  run then. The file now expects the proof, and `UNKNOWN` with `--periodic-ranks=false`.
- The other mutants of `termination_mutation.py` were not run. The exhaustive oracle ran as
  part of the mutation baseline only (120 programs); `ctest` was not run, nor the replay
  test, nor any suite other than those in the table.

## Relation to the literature

VERIFIED from the texts in `docs/papers/` (not part of the repository's history), read on
2026-12-17. Only what is cited here was read closely.

- Cook, Kroening, Rümmer, Wintersteiger, "Ranking Function Synthesis for Bit-Vector
  Relations", FMSD 43 (2013), manuscript version. Its methods are linear ranking functions
  by a reduction to Presburger arithmetic and integer linear programming (Sect. 3), and
  templates `p(c, x) = Σ cᵢ·cast_w(xᵢ)` whose coefficients are found by QBF or by
  enumerating likely values with SAT (Sect. 5), inside the Terminator loop of disjunctive
  ranking relations (Sect. 2.3). Sect. 2.4 notes for one driver loop that "integer
  underflows do not change the remainder modulo" four. The text has no rank by residue
  class, no multiplicative inverse and no piecewise rank (the words do not occur): T2p is
  not a method of that paper.
- What T2p shares with it is the shape of Sect. 5: a fixed family of candidates, each
  decided by an exact bit-vector query. Its evaluation (Sect. 6.3: 61 loops, 3600 s, 2 GB)
  reports that SAT enumeration with coefficients in {−1, 0, 1} proves 34 of the 51
  terminating loops and times out on none, while the unrestricted QBF template proves 5
  and times out on all the others. Here too the restricted family answers or says
  `UNKNOWN`, and what does not scale is the solver's work per query (64 bits, above).
  Different tools, loops and solvers: the numbers are not comparable.
- Hensel, Giesl, Frohn, Ströder, "Termination and Complexity Analysis for Programs with
  Bitvector Arithmetic by Symbolic Execution" (AProVE). Read: the abstract and the
  introduction's list of contributions. It represents bit-vector relations over the
  integers "by case analysis or by using 'modulo' relations", case analysis for addition
  and modulo for multiplication. Here nothing is translated to the integers for the
  check; only the Farkas proposer relaxes to them.
- Falke, Kapur, Sinz (VSTTE 2012): not read; UNKNOWN.

## Not done

- `j_step_wrap` (`i += k; k += 1`): the step is not periodic in a residue of `i`. MODEL: it
  ends for every `n` at i8, after at most 165 steps (the triangular numbers modulo `2^w`
  reach every value). No template here has a rank for it.
- 64 bits: see above.
- The moduli stop at 8, and the classes are of the variable itself, not of another state.
- The even-step rank at widths above 8 is tested by the report tool on `c36_wrap` only
  (MEASURED, the table above); the model is exhaustive up to 8 bits.
- Whether T2p changes a verdict of the suites that do not use the loop catalogue
  (coordinates, synthesis, computation, domain) is UNKNOWN beyond the lit suite: see
  "Validation, 2026-12-17".
