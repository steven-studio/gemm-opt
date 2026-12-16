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
- `normalized(table, solution, v)` is `v + δ(v & mask)`, the offset a chain of `ite`.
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

## Not done

- An even common step (`+3/+6`, `5,1,1,1`): the rank would be `(y(t) − y(x)) >> e` scaled
  by an odd inverse, with a congruence invariant keeping `y(t) − y(x)` in the coset.
- `j_step_wrap` (`i += k; k += 1`): the step is not periodic in a residue of `i`.
- The moduli stop at 8, and the classes are of the variable itself, not of another state.
- Whether T2p changes a verdict of the suites that do not use the loop catalogue
  (coordinates, synthesis, computation, domain) is UNKNOWN: they were not run.
