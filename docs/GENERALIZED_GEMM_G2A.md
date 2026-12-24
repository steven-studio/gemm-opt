# Generalized GEMM recognition: Phase G2a, path-sensitive termination

G2a analyzes the transition system of a G1 `SemanticProgram` and tries to prove
that it terminates. It is research-only: nothing here is linked into production
lowering, and it issues no GEMM verdict. The G1 record is
`docs/GENERALIZED_GEMM_G0_G1.md`.

Decisions recorded on 2026-11-01:

1. Four verdicts with exact distinctions. `IF_DEFINED` is never promoted.
2. Minimal additive exports from G1, with no change to its behaviour.
3. `REFUTED_NONTERMINATING` only from an exact, replayed, complete-state cycle.
   (Since 2026-12-19 also from a recurrent set, checked by N0 to N4: "A recurrent set"
   below. The decision of 2026-11-01 stands as written for the replayed cycle.)
4. P2b is an optional rank proposer. Its verdicts are not read.
5. The FSM branch is not integrated. SCCs are computed over G1 transitions.

## Verdicts

Each claim quantifies over the domain: the given parameter scope, defined
parameters, non-negative memref extents, and fully initialized argument memory.

With `--lower-structured` the claims are about the lowered CFG, whose entries
include some that the source forbids, such as `scf.for` with step zero. A proof
covers those too, and stands. A cycle does not refute the source, so it gives
`UNKNOWN`, and a replayed stop may be such an entry.

| Verdict | Meaning |
| --- | --- |
| `PROVEN_TERMINATING` | Every run returns |
| `PROVEN_TERMINATING_IF_DEFINED` | No run is infinite, but a run may stop on a side condition. Undefined behaviour allows anything, so this says nothing about a compiled program on such a run |
| `REFUTED_NONTERMINATING` | One entry in the domain, replayed exactly, repeats a complete configuration; or one entry in the domain has a recurrent set (N0 to N4) |
| `UNKNOWN` | Anything else, including every failure. It never implies nontermination |

`CheckedVerdict` has no public constructor for the first three. They come only
from `checkCertificate` and `verifyNonterminationWitness` (two forms: the replayed
cycle and the recurrent set). Proposers are in a
separate library that the checker does not link.

A proven verdict comes with a report per side-condition kind (UB, underspecified,
model limit): `UNREACHABLE` (all of O7 discharged), `REACHABLE` (a replayed entry
stops that way), or `UNKNOWN`.

## Exact integer semantics

Everything is G1's bitvector semantics at exact widths. In particular:

- Unflagged arithmetic wraps. `nsw` and `nuw` overflow is deferred poison, and
  only a branch on it is undefined. They are different programs: at i8,
  `i<n; i+=2` diverges under wrap for n=127 and hits UB under `nsw`.
- C is not an input. The C loops in the tests are hand translations, in `nsw`
  form and in unflagged form (like `-fwrapv`).
- C overflow is immediate UB; MLIR `nsw` overflow into a dead value is not, and
  a dead value leaves no trace in a `SemanticProgram`. So `IF_DEFINED` carries
  over to C (UB-free C runs are poison-free MLIR runs), and `PROVEN_TERMINATING`
  does not on its own.
- `index` results hold only at the stated `--index-bit-width`.
- There is no forward-progress assumption from C, C++ or LLVM.

## Proof rule

A cut set `C` breaks every cycle, so every run splits into paths from the entry
or a cut to the next cut or the exit. A path is a sequence of G1 transitions, so
parallel edges stay separate. `cond(π)` is its guards and the no-stop conditions
of its source blocks. `post(π)` is its simultaneous update.

`cond` excludes the block where the path ends. Otherwise O4 would not establish
the invariant at a state that is stuck on arrival, and O7 could not exclude that
state. (The design text said otherwise. This is the correction.)

Each formula below is the negation of the obligation, as a G1 term over the
configuration at the start of the path, so `unsat` discharges it.

| ID | Obligation |
| --- | --- |
| O0 | Structural, no solver: the model is supported; the fingerprint matches; the scope is well formed; the cut set breaks every cycle (recomputed); path enumeration is complete; invariants and ranks hold only existing integer leaves; the proof tree matches SCCs recomputed here, lists exactly each SCC's paths, and removes at least one |
| O1 | The domain is nonempty (`sat` expected) |
| O2 | At each location exactly one guard holds, so a run cannot vanish |
| O3 | Initiation: `Scope ∧ cond(π) ⇒ Inv_b(post)` for paths from the entry |
| O4 | Consecution: `Scope ∧ Inv_a ∧ cond(π) ⇒ Inv_b(post)` |
| O5 | Strict descent: `Scope ∧ Inv_a ∧ cond(π) ∧ Cont_S,b(post) ⇒ R_b(post) <u R_a` |
| O6 | Weak descent: the same with `≤u` |
| O7 | Each side condition: `Scope ∧ Inv_a ∧ reached ∧ violated` is unsat |

`Cont_S,b(c)` says some path of the current SCC `S` leaving `b` is enabled at
`c`. An infinite run inside `S` satisfies it at every step. So a step that leaves
the loop, or lands on a stuck state, owes no descent. One rule covers exit
overshoot and poison successors.

Ranks are `BV(W)` under unsigned `<`: a finite total order, so a rank is in a
well-founded domain by its sort. Wrapping inside a rank is not a soundness
problem: it only defines a different function, which must still pass O5.

**Why no infinite run exists (O0 to O6).** O3 and O4 give `Inv` at every cut
visit. An infinite run visits cuts forever, and eventually stays in one SCC of
the path graph. In a proof node, all paths weakly decrease a well-founded rank
and the strict ones decrease it, so strict paths occur finitely often. The tail
then lies in an SCC of the remaining paths: a child node, which `O0` proves
exists. Each node removes a path, so this ends in a contradiction.

**Why every run returns (with O7).** A run that is not infinite ends at the exit,
at a stop, or with no enabled guard. O2 excludes the last. O7 excludes each stop:
all earlier blocks did not stop, and `Inv` holds even at a state stuck on arrival.

### Things the obligations do not see

- An uninitialized read is no side condition, and the relation leaves it free.
  That over-approximates, so "no infinite run" stands. It would be wrong for
  "every run returns", so any read of a fresh allocation keeps the underspecified
  report at `UNKNOWN`. Initialization is not tracked.
- Side conditions containing a float term are dropped from `cond`. A premise only
  weakens, so proofs cover more runs. They stay O7 obligations. This is required:
  leaving FP terms in a query turned 60 ms into `unknown` in the prototype.
- Under `reassoc`, `contract`, `arcp` or `afn`, an O7 over a float term covers the
  expression as written. That report stays `UNKNOWN`, so such a program does not
  reach `PROVEN_TERMINATING` through it. Floats never reach control: `cmpf` and
  FP casts are refused.
- If O1 to O6 read memory, the verdict rests on G1's root-separation assumptions,
  and without authorization it is `UNKNOWN`. If only an O7 needs it, that stop
  stays `UNKNOWN` and the termination theorem is unaffected.

## Candidates (untrusted)

| Template | Form |
| --- | --- |
| T1 guard distance | `ext(b) − ext(a) + c`, `c` in {0, 1}, at width `w+2`, keeping the comparison's signedness; both signs for `eq`/`ne` |
| T2 modular distance | `c⁻¹·(t − x) mod 2^w`, for odd `c` with `x' = x + c` on every path of the SCC |
| T2p periodic distance | `c⁻¹·(y(t) − y(x)) mod 2^w`, `y(v) = v + δ(v mod m)`, for a step that is one constant per class modulo `m` = 2, 4 or 8 and an odd common step `c` in `y`; for an even `c = 2^e·o`, `o⁻¹·ceil((T − y(x))/2^e) mod 2^(w−e)` plus the steps to a cycle. Tried last. After a search with no rank, the classes modulo 8 a variable is never in are proposed as invariants. `docs/GENERALIZED_GEMM_G2B_P1.md` |
| T3 affine, CEGIS | `Σ aₖ·ext(xₖ) + a₀`, integers with no bound (the rank's width follows them), up to 6 atoms, by CEGIS on bit-level counterexamples with QF_LIA |
| T3 linear, Farkas | the same form over every parameter and state the SCC's paths compare, change or read, tried where T1 to T3 give no rank: the paths relaxed to linear constraints over the integers (no wrapping; disjunctions and non-linear terms over-approximated), the universal descent and bound conditions turned by Farkas' lemma into linear constraints on the coefficients and non-negative multipliers, solved exactly over the rationals (QF_LRA), brought to integers (lcm of the denominators, the coefficients over their gcd, the constant rounded up). It replaced "T3 by least coefficients" (the section below describes that earlier search) |
| T5 linear per cut, Farkas | for an SCC of several cuts, `Σ a_c,k·ext(xₖ) + k_c` with coefficients and a constant of its own at each cut `c`, by the same relaxation and lemma as T3 linear; every path strict, then some path strict and the others weak. Tried after T2 and before T3. Where it finds none, relations between the variables of the SCC's cuts are proposed as invariants and it is asked once more. Section "A rank per cut" below |
| T6 piecewise | over the atoms of T3 read as signed numbers: a variable, its negation, its absolute value, and for two of them the minimum, the maximum, their negations and the distance, each written in `w + 3` bits and moved by `2^(w+1)` into the unsigned range, so that it goes down as an unsigned number exactly where the value does; and a constant, the rank of an SCC none of whose paths can be taken. No bound is asked of the guard: a value of fixed width cannot go down for ever, and where it could wrap the question fails. Tried last, and only with `TerminationLimits::piecewiseRanks` (`--piecewise-ranks`, default false). Section "Piecewise ranks" below |
| T4 lexicographic | SCC slicing over T1 to T3 and T5: the paths a rank leaves weak go to the next level, one rank per cut and node |
| P2b hint | `generateCandidates` only, with the bound taken from the model's own comparisons |

T2 proves wrapping `i<n; i+=3`: `i<n` implies `i≠n`, so the number of steps left
is nonzero and falls by exactly one, with no overflow argument.

**Invariants** are Houdini: start from a candidate set per cut and drop what a
solver model falsifies. Candidates: equalities to values that depend on no state
(this is what makes an entry-block constant visible, since `T` has it as state),
`¬shadow`, each comparison in a path condition and its negation, signs, bounds
from those values, low-bit and odd-modulus congruences, and orderings among loop
variables and parameters. Each may be excused where a variable is poison. The
result is proven by O3 and O4 in the checker.

**Witness search** replays model parameters from failed obligations, then boundary
values, with Brent's algorithm in constant space. Each cycle is re-verified from
its entry by `verifyNonterminationWitness`: the configuration after `prefix`
steps must equal, in location, state, shadow and every memory cell, the one
`period` steps later. A cycle beyond the fuel is `UNKNOWN` to replay; a recurrent set
is then looked for ("A recurrent set" below).

If a replay contradicts a proof, the verdict becomes `UNKNOWN` and `conflict` is
set. That would be a defect, and neither side is believed.

## Supported and unsupported

Supported: any CFG G1 imports, including multiple exits and latches, `cf.switch`,
parallel edges, nested and irreducible loops, symbolic bounds, signed and
unsigned guards, and non-affine updates as far as Z3 can finish.

These give `UNKNOWN`, with a reason:

- Every G1 refusal: external, indirect or recursive calls, callees with cycles,
  and the rest of the list in the G1 record. One kind of external call is modelled
  since 2026-12-18: see "Pure input calls" below.
- A proof needing a polynomial, multiphase, disjunctive or memory-reading rank,
  coefficients beyond the cap, or an invariant outside the candidates.
- Any solver timeout, resource limit, error or refused script.
- A path, term, query or candidate limit. A limit can only lose a verdict.

Known misses, with exact truth at i8 in the test table: `i+=k; k+=1` under wrap, which
terminates. Piecewise `+3/+7` under wrap with the full domain was one until T2p
(`docs/GENERALIZED_GEMM_G2B_P1.md`).

## Trusted base

- Everything in the G1 record's trusted base.
- The `unsat` answers of the Z3 library the driver is linked with. There is no proof object and
  no second solver. The version is not fixed by this repository: it was 4.8.12 when this section
  was written and has been 4.13.3 since 2026-11-17 ("The rank search and the solver's models"
  below). Each report names its solver in the field `solver`, and a benchmark run records the
  library and its SHA-256 (`scripts/svcomp/provenance.py`); the run of the tag
  `v0.5-svcomp26-rc1` (2026-12-23) had `z3 4.13.3` in every report.
  Replay uses the same Z3, so it finds wrong records and hidden state, not a Z3
  bug. The exhaustive oracle covers only small widths.
- A crash inside the Z3 library cannot be contained in process. API errors can.

## Changes to G1

Additive only: `smtSortText`, `smtTermName`, `encodeTerms` in
`RelationalEncoding.h`, and `startSymbolicPath`, `extendSymbolicPath` in
`SymbolicEvaluator.h`. `encodeTransitionRelation` and `summarizeAcyclic` now call
the same code.

## Known limitations

- `PROVEN_TERMINATING_IF_DEFINED` says no run is infinite. It does not say a run
  returns normally, and it is never promoted.
- Under `--lower-structured` a proof stands, and a cycle gives `UNKNOWN`: lowering
  drops source preconditions such as a positive `scf.for` step.
- With `reassoc`, `contract`, `arcp` or `afn` anywhere in the program, a discharged
  float O7 stays Unknown: it covers the evaluation as written, not the others.
- A read of a fresh allocation keeps Underspecified Unknown, because initialization
  is not tracked.
- Memory in O1 to O6 gates the verdict on the root separation assumption. Memory
  in an O7 only leaves that stop Unknown until the assumption is authorized.
- The model has `nsw` poison, not C's immediate overflow, and a dead overflow is
  invisible to it. A C-level claim needs the front end to preserve that.
- Replay fuel limits refutation, never a proof. A long cycle gives `UNKNOWN`, unless a
  recurrent set is found for it.

## Left for G2b

G2b is deferred. These limits stay as they are until it is designed:

- `j_step_wrap` is `UNKNOWN` although it terminates. Multiphase and disjunctive ranks,
  and richer invariants, are the likely route. `c_wrap` was the other such row; it is
  proven since G2b P1 (`docs/GENERALIZED_GEMM_G2B_P1.md`).
- Polynomial and memory-reading ranks are not proposed.
- Houdini can keep an invariant no rank needs. If its consecution reads memory, the
  proof gains the separation premise. A lone `s += a*b` over three roots shows this.

## Records from before the import (note of 2026-12-23)

The history of this repository begins with the commit `9036fc2` ("Initial import", dated
2026-11-20; it is the only commit without a parent). The sections headed "Validation (DATE, ...,
base HASH)" in the `docs/` files carry dates from 2026-10-31 to 2026-11-16 and name commits this
repository does not have; so do the rows "Byte-identical to HASH" in them. Of the 22 hashes found
after "base " or "identical to " in `docs/*.md`, 16 are not objects of this repository
(`git cat-file -t HASH`: "Not a valid object name"), checked at `d5e8c87`:
`05727c9`, `13205db`, `184d0eb`, `2542b68`, `2a1afa0`, `4ecb778`, `5e08faa`, `7bf6534`, `8aa5447`,
`8d6c8d0`, `b0f0814`, `c6c7ded`, `c98571b`, `d5fb2a7`, `d974400`, `dd2432e`.
(`d974400` is named outside such a heading, in `GENERALIZED_GEMM_STATEMENT_BV.md` and
`GENERALIZED_GEMM_SCOPE.md`; the date of those passages was not checked.)
The 6 that are: `0df7215`, `176954c`, `1dc73cc`, `553ac2a`, `59379cb`, `ff52767`.

What follows from that, and no more: the numbers of those sections are records of their dates
and cannot be computed again from this repository at the commit they name. Where they are (added 2026-12-24; the note of 2026-12-23 said UNKNOWN): this repository was split
from systolic-mlir at its commit `d21e842` (`README.md`, "Origin"), and all 16 are commits of that
repository (`git cat-file -t HASH` there: `commit`; author dates from 2026-10-31 to 2026-11-16;
`b0f0814` is dated 2026-10-31, the day before its heading's) and ancestors of `d21e842`. Checked in a clone of
`github.com/steven-studio/systolic-mlir`. The paths of that repository differ from the ones here
(`README.md`, "Origin"), and none of those runs was made again for this note. Nothing in them is corrected or re-dated. The Z3
version they name (4.8.12) is the one of their date; see "Trusted base" above for the version in
use since.

## Validation (2026-11-01, LLVM 24.0.0git, Z3 4.8.12, base b0f0814)

> Record of its date. `b0f0814` is not a commit of this repository, whose history begins with `9036fc2`
> (2026-11-20): `GENERALIZED_GEMM_G2A.md`, "Records from before the import".

| Check | Result |
| --- | --- |
| `check-generalized-gemm` | 8 of 8 CTest suites: G1 unit, relational, oracle fuzz, native differential; G2a unit, oracle, replay; lit |
| G2a unit | 119,466 checks, 0 failures, with 31 proofs checked without a solver over 2,385 entries and 10,674 path segments |
| Oracle, fresh seed 20261102 | 2,000 programs plus the catalogue, 35,898 entries, 422,151 certificate checks, 0 disagreements |
| Verdicts in that run | 854 proven, 549 proven if defined, 665 refuted, 70 unknown; 9 functions lie outside the oracle |
| ASan, UBSan, leaks | Clean: unit, and 200 programs plus the catalogue with 0 disagreements |
| G1 output | Byte-identical to b0f0814: 162 outputs over 1,857 functions |
| Mutation | 72 of 72 killed, baseline passing first; see below |

The full mutation run killed 65 of 72. The other 7 had tests added and are killed
in a rerun on the final tree. The 65 ran on the tree before those test additions
and were not repeated, since only tests and one comment changed.

Two of the 7, `empty strict accepted` and `listed paths not compared`, cannot change
a verdict for the worse: the certificate is refused later, or the computed paths are
the ones checked. Their tests pin the diagnostic only. The other 5 are soundness or
precision tests, and `children not discharged` and `witness run may end` were real
gaps in the suite. The code was correct in both.

Polynomial suites (13 of 13) and `check-systolic` (188 of 190, the 2 known legacy
failures) ran before those last test additions. Neither builds any file that changed
after that run. No FPGA or hardware path is involved.

## The rank search and the solver's models (2026-11-19, Z3 4.13.3)

**What failed.** The machine's Z3 went from 4.8.12 to 4.13.3 on 2026-11-17, and since then
the unit test's required table failed on one entry, `t3_swap` at 8 bits:
`while (x > 0 && y > 0) (x, y) = (y - 1, x)`, `UNKNOWN: no rank for the SCC at L1` where the
table says `PROVEN_TERMINATING`. The same source, compiler and program with Z3 4.8.12 prove it.

**Which side was wrong.** Not the table: the program terminates (the exhaustive oracle runs it)
and x + y is a rank. The search was. T3 asks the solver for coefficients and a constant that
fit the counterexamples seen so far and takes the model it is given, and nothing says which
model a solver returns. With Z3 4.13.3 the coefficients (1, 1) come back in the first round,
and the constant comes back each round as the least one the samples allow, -65, then -64,
then -63: one more counterexample, one more round, and the 24 rounds are spent. With Z3 4.8.12
the models happened to be others. So the verdict of the tool depended on the solver's choice
among models, which no proof obligation fixes; it could never be wrong (the checker decides),
but it was not stable.

(`leastAffine`, described from here to the end of this section, was removed later: the Farkas
search, `farkasRank`, takes its place, last after T1, T2 and T3, and its coefficients depend on
no sample. What follows, measurements included, is of the commits that had it.)

**What is changed.** `leastAffine` (`TerminationProposers.cpp`), tried last, after T1, T2 and
T3 have given no rank for a component: the same template, with nothing of it left to a model.

- The constant is the template's largest, 2^(w+1) for atoms of w bits. No other is better:
  the rank is `a₀ + L` in w + 6 bits with `|L|` at most 24 * 2^w, so with this constant it
  stays below 2^(w+6) and can wrap only by being negative, and wherever it is not negative
  with a smaller constant it is not negative with this one. The descent does not read `a₀`.
- The coefficients are tried in one order: by the sum of their magnitudes, then atom by
  atom, each through 1, -1, 2, -2, ..., 0. A candidate that a sample already refutes, in exact
  integer arithmetic, is passed over without a query; the first one left is put to the solver
  (the same descent obligation as T3's), and a counterexample is one more sample. That sample
  refutes the candidate it came from, so every round moves on.

A rank that descends and stays in range as an integer is refuted by no sample, whatever the
solver answers; it is reached once the candidates before it are gone, each in one round at
most, many of them in none. That is the guarantee, and its bound: 24 rounds
(`maxLeastRounds`) and 4096 candidates (`maxLeastCandidates`). What the solver's models still
decide is how many candidates one counterexample removes, so a rank far down the order can
still be missed. A result is a candidate like any other: `attempt` and the checker judge it.

T3 itself is not changed, and the new search runs only where no family gave a rank: every
proof found before is found as before, query for query.

**Measured** (the catalogue at each width, T3 off with `--max-cegis-rounds=0`, then as the
tool runs):

| Program | Width | Least coefficients alone | As the tool runs |
| --- | --- | --- | --- |
| `t3_swap` | 4 | x + y + 32, 38 queries | T3, 50 queries |
| `t3_swap` | 8 | x + y + 512, 41 | T3 gives none; least coefficients, 137 |
| `t3_swap` | 32, 64 | x + y + 2^(w+1), 39 and 42 | T3 gives none; least coefficients, 135 and 138 |
| `t3_two_step` | 8 | 2x + y + 512, 76 | T3, 133 |
| `t3_low` | 8 | 2x + y + 512, 73 | T3 gives none; least coefficients, 319 |
| `t3_low` | 64 | 2x + y + 2^65, 72 queries, 3 s | T3 gives none; least coefficients, 342 queries, 29 s |

`t3_two_step` and `t3_low` are new in the catalogue (`gen_loops.py`) and in the unit test's
table: two branches, (x - 1, y + 1) and (x + 1, y - 3), under `x > 0 && y > 0` and under
`x + low > 0 && y + low > 0`. No counter descends on both branches, and with `low` the rank is
negative where the loop still runs, so only the constant keeps it in range.

**Tests.** `term_least.mlir`, every command with T3 off but the last three: the rank found for
each program, coefficient by coefficient and with its constant, at 8 bits and for `t3_swap`
at 4 and 64; no rank with both searches off; proved as the tool runs. Four mutants in
`scf_search_mutation.py` (the search not tried; the constant not the largest; the order
reversed; refuted candidates put to the solver all the same). `T3 removed` of
`termination_mutation.py` now takes both searches out: the second would otherwise stand in
for the first.

**What the search hides, and the test for it.** A guard distance is an affine rank with
coefficients 1 and -1, so the least coefficients find it too. With T1 taken out
(`T1 removed`), T2 proves most of T1's rows, and the two it does not, `b2_nsw` and `e_tri`,
used to be UNKNOWN (T3 gave no rank for them with Z3 4.13.3): the unit test's table caught
the mutant by them. The new search proves those two, so every row is proved without T1,
three and a half times slower (528 s against 150 s for the test), and the table says
nothing. The unit test therefore lists five rows whose ranks must come from T1 (`a_nsw`,
`b2_nsw`, `e_tri`, `g_ne1`, `j_halve`, every level of each proof): T1 is tried first and
its candidates are fixed terms, so the origin is the same whatever the solver. With that
list the mutant is caught again, by six checks (the ranks come from T2 and, for `b2_nsw`
and one level of `e_tri`, from the least coefficients). `T2 removed` is still shown by the
table: no affine rank stands in for a modular distance.

**Not changed, and said plainly.** T3 still takes its coefficients and constant from models,
so whether T3 or the search after it finds a rank still depends on the solver; only the
verdict no longer does, for ranks within the bound above. No test requires that it is T3
that succeeds. `c_wrap` and `j_step_wrap` are `UNKNOWN` as before (Left for G2b). Z3 was not
downgraded, and no version of it is required.

## Invariant candidates for nests (2026-12-10, Z3 4.13.3, base ff52767)

Two changes to the Houdini candidates of `TerminationProposers.cpp`, for nested loops and
functions of several nests. Both are in the untrusted proposer: the checker
(`TerminationCertificate.cpp`, `TerminationObligations.cpp`) is unchanged, and every fact is
still kept only where the solver shows it on every path into a cut, then checked again in the
certificate.

**Step 1, the equality of a state with its one definition** (commit 1fecab6). A value computed
in an outer loop's body and used by the inner loop as its step is held in a state that no loop
carries. The signs, bounds and orderings were of loop-carried variables only, and the
equalities were to values that read no state, so nothing was said of such a state and the
inner loop had no rank. The proposer now makes `s == definition` (`onceAssignedDefinitions`)
for a BV state that no loop carries and that a transition inside a loop reads in its guard or
in the value it gives a loop-carried variable, as a fourth relation under the relations' bound
(a quarter of `maxInvariantCandidates`).

**Step 2, orderings made for each cut.** There was one list of orderings for all cuts: the
first eight loop-carried variables of the function and the parameters, made last under the
limit of 600 candidates. A function of four nests of two has eight such variables, so a fifth
nest got none, and the limit cut the orderings before that. That list is gone. Each cut now
gets the orderings of the variables that belong to it (still eight at most, and parameters up
to ten terms), under a bound of their own (half the limit), after the other candidates have
been cut at the limit by themselves. A loop-carried variable belongs to a cut where

- it is live there: the condition of a path leaving the cut, a value such a path writes to
  memory, a side condition of a block reached from the cut, or the value given to a state
  live at the next cut reads it (`liveStates`, a backward fixed point over the cut paths); or
- it is a variable of the nest the cut stands in (`loopOf`, the cyclic component of the
  transition graph).

Liveness alone is not enough, and this was measured, not foreseen: with the first rule only,
five probes that were proved became UNKNOWN (`p04_inner_steps_outer_nsw`, `p05_jump_nsw`,
`p34_dowhile_nsw`, `b_jump_x1`, `b_jump_x3`). Where the inner loop's exit overwrites the outer
counter, nothing reads the outer counter at the inner loop's cut, and the outer loop's rank
still needs the inner counter at or above it there. A mutant of `termination_mutation.py`
holds this.

**Measurements.** The regression corpus is `loops8.mlir` of the catalogue and the functions of
`term_verdicts.mlir`, `term_scope.mlir`, `term_records.mlir` and `term_relations.mlir`, 63
functions; the probes are 50 nested and multi-variable `cf` functions at 8 bits, written for
this work (`test/lit/Inputs/nest_probes_round1.py` and `nest_probes_round2.py`). One run of
`generalized-gemm-termination-report` per function, serially, on an idle machine
(`test/fuzz/termination_probe_measure.py`); times are of one run each. "Kept" is `invariants_kept`, "ranks" is `rank_candidates`. The number of
candidates made before Houdini is not in the report and was not measured.

| | Baseline ff52767 | Step 1 | Step 2 |
| --- | --- | --- | --- |
| Probes decided / UNKNOWN (of 50) | 36 / 14 | 43 / 7 | 49 / 1 |
| Probes: Z3 queries | 9537 | 5687 | 4344 |
| Probes: kept | 5769 | 5826 | 5186 |
| Probes: ranks | 680 | 383 | 239 |
| Probes: seconds | 80.8 | 63.6 | 46.1 |
| Regression decided / UNKNOWN (of 63) | 57 / 6 | 57 / 6 | 57 / 6 |
| Regression: Z3 queries | 3401 | 3402 | 3421 |
| Regression: kept | 2572 | 2584 | 2618 |
| Regression: ranks | 281 | 281 | 281 |
| Regression: seconds | 46.8 | 46.9 | 46.6 |
| Research CTest passed (of 30, `-j 3`) | 28 | 29 | 29 |
| The same, after the unit test's expectation was changed (c97c88f) | | | 30 |

No verdict of the regression corpus changed in either step, and the three pinned counts of
`term_relations.mlir` (105, 84, 105) are as they were. Other counts of that file moved:
`step_first` 182 to 188 and `step_first_literal` 155 to 161 in step 1; `two_nests` 506 to 532,
`two_small` 568 to 582 (228 to 243 queries) and `ne_carried` 286 to 280 in step 2.

| Probe | Baseline | Step 1 | Step 2 |
| --- | --- | --- | --- |
| `p13_step_derived_nsw`, `a1_step_i_plus_1` (one program) | UNKNOWN, 416 queries | proved, 34 | proved, 34 |
| `a2_step_n_minus_i` | UNKNOWN, 352 | proved, 34 | proved, 34 |
| `a3_step_gap` | UNKNOWN, 433 | proved, 36 | proved, 36 |
| `a7_step_masked` | UNKNOWN, 407 | proved, 35 | proved, 35 |
| `a11_step_down` | UNKNOWN, 418 | proved, 34 | proved, 34 |
| `a10_step_two_levels` | UNKNOWN, 1705 | proved, 70 | proved, 70 |
| `b_jump_x4`, `x5`, `x6` | UNKNOWN, 332, 400, 498 | UNKNOWN | proved, 202, 281, 386 |
| `b_distance_x4`, `x5`, `x6` | UNKNOWN, 500, 626, 710 | UNKNOWN | proved, 201, 289, 385 |
| `c2_step_scaled_distance` | UNKNOWN, 431 | UNKNOWN, 456 | UNKNOWN, 456 |

`c2_step_scaled_distance` is left: the inner loop starts at `d = 2 * i`, the equality
`d == 2 * i` is kept, and the rank needs an ordering between the counter and `d`, a state that
no loop carries; orderings are of loop-carried variables. `start_scaled` of
`term_definitions.mlir` pins it.

The exhaustive oracle (`termination_exhaustive.py`) over the probes gives 0 disagreements at
the baseline and at step 2 (it was not run over them at step 1; the oracle's CTest row passed
at all three). Of the CTest rows, `generalized-gemm-unit` failed at all three for a
reason outside this work (below), and `generalized-gemm-synthesis` ran into its 900 s limit at
the baseline under the load of three tests at once; alone it passes at the baseline and at
step 1 (545 s and 542 s, 7498 checks).

**Tests.** `term_definitions.mlir` (step 1) and `term_cut_orderings.mlir` (step 2); four
mutants in `termination_mutation.py`, each killed by those files: no equality made for a
definition; the equality made for a state no loop reads; a cut's orderings over its live
variables only; a cut's orderings over every loop's variables.

**`generalized-gemm-unit` and MLIR's verifier.** The unit test's I3 expected a `cf.switch`
with a repeated case value to be refused as `UnsupportedTerminator`. Since llvm-project
ade4eeb33e5c (2026-11-24, #245483) MLIR's verifier rejects such a switch itself, so the
importer refuses the function as `NotVerified` before its own check is reached. The
expectation was changed to `NotVerified`; the test passes again (37739 checks, 0 failures).
The whole research CTest was then run again at c97c88f: 30 of 30 passed, 3908 s at `-j 3`
(`generalized-gemm-synthesis` 865 s of its 900 s limit under that load).
The refusal was fail-closed throughout.

### Orderings against a state related by use (2026-12-11, base 0df7215)

The probe left above, `c2_step_scaled_distance`, needs the inner counter at or above
`i2 = 2 * i`, a state that no loop carries. A fifth relation makes the orderings of a
loop-carried variable and a state of the fourth relation (no loop carries it, one definition
that reads other state) where the two are related by use: a transition inside a loop gives the
variable a value that reads the state, or has a guard that reads both, directly or through the
definitions of other such states. Only such pairs, at the cuts both belong to (live there, or
of the cut's nest), made last and with no bound of their own. In `c2` the distance and the
step are values of one block, so they are part of the counter's step and the one pair is the
counter and `i2`. Proposer only; the checker is unchanged.

Measured as above (`termination_probe_measure.py`, one run a function, one tree after the
other).

| | main 0df7215 | With the fifth relation (0c575be) |
| --- | --- | --- |
| Probes decided / UNKNOWN (of 50) | 49 / 1 | 50 / 0 |
| Probes: Z3 queries | 4344 | 3920 |
| Probes: kept | 5186 | 5208 |
| Probes: ranks | 239 | 200 |
| Probes: seconds | 40.9 | 38.1 |
| Regression decided / UNKNOWN (of 63) | 57 / 6 | 57 / 6 |
| Regression: Z3 queries | 3421 | 3416 |
| Regression: kept | 2618 | 2674 |
| Regression: ranks | 281 | 281 |
| Regression: seconds | 44.0 | 41.9 |
| Research CTest passed (of 30, `-j 3`, one run) | 30, 3908 s | 29, 4147 s |
| `generalized-gemm-termination` alone | 144.2 s | 140.7 s |
| `generalized-gemm-synthesis` alone | 494.0 s (see below) | 639.5 s |

`c2_step_scaled_distance` goes from UNKNOWN (456 queries, 2.26 s) to
PROVEN_TERMINATING_IF_DEFINED (37 queries, 0.28 s). No other verdict changed, of the probes
or of the regression corpus; the pinned counts of `term_relations.mlir` (105, 84, 105) are as
they were, and `step_first` and `step_first_literal` keep more (188 to 216, 161 to 189). The
exhaustive oracle over the probes gives 0 disagreements. `start_scaled` of
`term_definitions.mlir`, pinned as UNKNOWN before, is now pinned as proved; one more mutant in
`termination_mutation.py` (no ordering made for such a pair), killed by that file, with the
five proposer mutants before it.

**The CTest row.** The one test that did not pass is `generalized-gemm-synthesis`, at its
900 s limit with three tests running at once; alone on the same tree it passes in 639.5 s. On
main under the same load it took 865 s of the 900. The two numbers of the last row are not
one experiment: the 494.0 s on main was measured by the repository's author in a separate
run (with `generalized-gemm-synthesis-programs` at 178.2 s), the 639.5 s here, at another
time, once each. Whether this change makes that test slower is therefore not known. What is
known is that its limit leaves no margin under load, at main as here.

## Pure input calls (2026-12-18, base 176954c)

Until this, every call to a function without a body refused the function. With
`ImportOptions::pureInputCalls` (the termination report sets it, `--pure-input-calls=false`
clears it; no other tool or analysis sets it) one kind of such call is modelled.

**The rule.** The callee's declaration carries the unit attribute `gg.pure_input` and
nothing else beyond its name, type and visibility; it takes no argument and returns one
signless integer of at most 64 bits. The attribute is the declaration's claim that each
call returns any value and does nothing else: no memory read or written, no effect on
the caller. The importer cannot check the claim and does not try. The rule reads the
attribute and the type only, never a function or file name. The attribute on a
declaration of any other shape refuses the function (`ExternalCall`, with the reason),
and so does every external call without it, as before.

**The model.** Per call (after inlining, so per copy): a state `h` of kind
`PendingInput`, "the value this call returns the next time it runs", and a parameter `q`
of kind `Input`. The call's result is `h` as its block is entered, never poison. Every
transition out of the block sets `h := q`. Nothing else changes: no new term operator, and
O1 to O7 are built as before, formula for formula.

**Why a proof covers every sequence of values.** A path between cuts passes a block once
at most (the cut set breaks every cycle), so it runs each call once at most, and `q` is
free in every obligation of the path: the obligation holds for every value the call may
return next. Take a run with any values. At each cut, give `h` the value its call returns
next; a path then matches the model with `q` set to the value the call returns the time
after. O3 and O4 give the invariants on that run and O5 and O6 the descent, if no
invariant and no rank names `q`: it is one symbol, and along the run it stands for a
different value at each step. So:

- O0 refuses an invariant or a rank that names an `Input` parameter (`adoptProofTerm`:
  "a proof term may not name a pure input"). Without this the rule is unsound:
  `TerminationTest.cpp` (`testPureInputs`) has a loop that leaves when two successive
  inputs are equal, which inputs that alternate never leave, and a rank over `q` whose
  every descent formula is unsat.
- A scope that bounds an `Input` parameter, or holds it distinct, is malformed.
- `h` is a state like any other and a certificate may read it. What it may say about it
  is only what holds for every `q`.

Why not the call's result as a parameter directly: `Cont_S,b(post)` of O5 and O6 would
then name the same symbol as `cond(π)`, the value of this step and of the next held
equal. A loop that stays while the input equals a counter it steps has `cond` and `Cont`
contradict each other, and every rank passes.

**Refutation.** The evaluator reads `q` from the entry at every step and starts `h` at
`q`: a replayed run is the run on which each call returns one value every time. It is a
run of the program, so a repeated configuration on it refutes. A program that runs for
ever only on values that change is not refuted this way (`UNKNOWN`).

**Outside the termination analysis.** Every other analysis imports without the option:
the call refuses the function as before. A model with an `Input` parameter must not be
given to them: they hold a parameter fixed over a run. The fingerprint carries the option
only where a declaration in the module carries the attribute, so every other fingerprint
is unchanged.

**Trusted, added by this:** the attribute itself (a premise of every verdict on such a
function, written by whoever wrote the declaration); in the importer the recognition of
the declaration and the three places that make `h` and `q`; the start value in
`initialConfiguration`; the two refusals above.

**Tests.** `SemanticModelTest.cpp` (`testPureInput`): the shape of the model, and each
declaration that is not the rule. `TerminationTest.cpp` (`testPureInputs`): seven loops
at i3, each run by G1's evaluator over every choice of every value at every step, which
uses no part of the proof rule; a proof only where no choice runs for ever, a refutation
only where one does; certificates and scopes that name an input. `test/lit/term_pure_input.mlir`.
The 61 benchmarks: `research/generalized-gemm/benchmarks/cook_wdk/README.md`.


## A rank per cut (2026-12-18, base 553ac2a)

The certificate has always had a rank at each cut of an SCC (`RankLevel::rank`), the paths
of the SCC with the strict ones named, and the levels below for what is left weak;
`checkCertificate` reads the rank of the cut where a path starts and of the cut where it
ends (O5, O6). The proposers used none of it: `attempt` gave every cut of the SCC the same
term, and the Farkas search solved for one function. This section is the search that does.
Nothing in `TerminationCertificate.cpp` or `TerminationObligations.cpp` is changed.

**What was missing**, on `cvsndrcv.c` of `benchmarks/cook_wdk` (60 s limit: TIMEOUT; with
no limit UNKNOWN after 119 s, "no rank for the SCC at L1"; 115 of those seconds in T3 by
CEGIS, measured by switching it off):

    while (len < 16) {
      fieldLen = 0;
      while (fieldLen < 4 && len + fieldLen < 16) { len++; fieldLen++; if (nondet()) break; }
      if (nondet()) break;
    }

The outer loop ends because the inner one runs at least once on each pass. The two loop
heads are two cuts. A proof needs (a) a rank at the inner head over the inner loop's own
variables, and another at the outer head, and (b) how the inner variables stand to the
outer one: the invariant kept at the inner head named the inner `len` nowhere (read from
the proposer's output). Houdini's candidates relate the variables of one block to one
another, to parameters and to constants, and hold each guard as it stands and negated.

**T5** (`perCutFarkas`). For an SCC of two or more cuts, after T1 and T2 and before T3:
unknowns `a_c,k` and `k_c` for each cut `c`, over the values the paths compare, change or
read; a path from `c` to `d` must have `f_c(x) − f_d(x') ≥ d_p`, `f_c(x) ≥ 0`,
`f_d(x') ≥ 0` on its linear relaxation with the invariant of `c`, each turned into linear
constraints by Farkas' lemma as for T3 linear, one QF_LRA query. `d_p` is asked two ways:
1 on every path; then an unknown in [0, 1] per path, their sum at least 1 (some path
strict, the rest weak). Signed, then unsigned: four queries at most. The rationals are
brought to integers by their common denominator and the gcd of all of them, coefficients
and constants alike (rounding a constant, as T3 linear does its one, would change the
difference between two cuts), and the ranks of the cuts are built in one width. The ranks
go to `attempt`, which asks the bit-vector obligation of each path, strict and then weak,
and sends the weak paths to `solve` again (T4): the levels below are searched the same way.
For T5's ranks a path whose strict descent the solver does not decide ends the attempt.

**Relations between cuts** (`relateCuts`), where T5 finds no rank, once per SCC, then T5
again: `x == z`, `x − y == z`, `x + y == z` for `x`, `y` loop-carried variables of the
cut's block and `z` one of another cut of the SCC (bit-vector equalities: they hold under
wrap), and `a ≤ b` for each guard `a < b` of a path that leaves the cut. At most 64 a cut,
each excused where a state it reads is poison; Houdini over them alone with what is known
assumed and never dropped. What is kept joins the invariants of the certificate
(`proposeRankLevels` gives them back), and is checked there by O3 and O4 like the rest. A
function whose SCCs of several cuts all have a rank by T1, T2 or the first T5 search gets
none of them.

On `cvsndrcv.c` the relations kept at the inner head include
`len_inner − fieldLen == len_outer` and `fieldLen ≤ 4`, and T5 then has a rank at each
head; all seven paths of the SCC are strict.

**What it changes elsewhere.** An SCC of one cut is searched as before, query for query.
An SCC of several cuts that T1 or T2 proves is too. One that reached T3 is now asked T5
first: where T5 has a rank the certificate is T5's; where it has none, its queries (and
the relations, if any are kept) come before T3, and the function costs that much more.

`TerminationLimits::perCutRanks` (`--per-cut-ranks`, default true) switches both off; like
`farkasRanks` and `periodicRanks` it is read by the proposers only.

**Soundness.** None is claimed for the search. The relaxation knows nothing of wrapping;
a rank or a relation that is wrong is refused by `attempt`, and whatever passes it is
checked again, from the certificate alone, by `checkCertificate`. A pure input is named by
no T5 rank and no relation (`namesInput`), and `adoptProofTerm` refuses one that is.

### Validation (2026-12-18)

Termination unit test: 153687 checks, 0 failures. lit: 51 of 51. The catalogue's proofs
given again to the Z3 library (`replay_obligations.py`, run alone): 74 proofs, 864
obligations, 0 mismatches. The 61 benchmark programs (`benchmarks/cook_wdk/README.md`, "A
rank per cut"): one verdict changes in each mode, cvsndrcv from TIMEOUT to
PROVEN_TERMINATING; replay 50 proofs and 959 obligations (`call`), 51 and 1052 (`oracle`),
0 mismatches.

## A recurrent set (2026-12-19, base 59379cb)

### What was missing

A refuted verdict came from one thing: an entry replayed exactly until a complete
configuration repeats (`verifyNonterminationWitness`, the form with `prefix` and
`period`). Three kinds of run that never end were out of its reach:

- the configuration repeats only after more steps than the fuel (`replayFuel`, 2^18): a
  count down by 4 until 0, from a start that is no multiple of 4, comes round after 2^30
  passes (filter.cpp.c of `benchmarks/cook_wdk`; settings.c likewise);
- a counter beside the loop only grows, so nothing repeats until it wraps (the read
  counter of the benchmark's `oracle` mode);
- no entry can be made at all: an argument memory of 2^32 cells is above `replayCells`
  (2^16), so nothing is replayed (every `oracle` program with a call in a loop, ecdisp
  among them).

### The witness and its check (trusted)

`RecurrentSetWitness` (`TerminationCertificate.h`): one entry, given as a value for every
parameter (a pure input's among them: every call returns it, which is what the evaluator
does with an entry) and one value for every cell of each function-argument root; a cut
set; the path from the entry into the first set; and a set of states, a term over state
and shadow, at some of the cuts. A set at a cut may be one state (the run's way in) or
many (where it stays), so a prefix needs nothing of its own.

Every formula is taken at that entry by `underPolicy` (`TerminationObligations.cpp`): a
parameter leaf is its value, and a load from an argument root, whose memory is the root as
it was at the entry, is the root's fill. What is left has state and shadow leaves only:
QF_BV, no array, no quantifier, and no choice of input left to make. Then
(`verifyNonterminationWitness`, the form with a `RecurrentSetWitness`):

| | expects | |
|---|---|---|
| N0 | structural | supported, not lowered from structured loops; the parameters in the scope, no dimension negative; the cuts break every cycle; the sets well-sorted over state and shadow (`adoptProofTerm`: a pure input is refused as in a certificate); the entry path exists and ends at a set; no path between the sets writes memory or passes a stop with a float in it |
| N1 | unsat | at each block of those paths: no guard holds, or two (O2's formula) |
| N2 | unsat | a state at the entry that does not take the entry path into the set at its end. State is free at the entry but for the pending value of a pure input call, which is the entry's value of the input, as `initialConfiguration` starts it |
| N3 | unsat | at each cut with a set: a state of the set that takes no path into a set |
| N4 | sat | at each cut with a set: the set has a state |

A path's condition (`CutPaths.h`) is its guards and the absence of every stop of the
blocks it leaves, but for a stop with a float in it, which N0 refuses; and a path that
goes to the exit is not among those of N3. So N3 says: from every state of a set, the
program goes on, without a stop and without returning, to a state of a set. With N1 (that
path is the one taken) and N2 (the run from the entry gets into a set), by induction on
the cuts passed: the run from the entry never ends. N4 follows from N2 for the set the run
enters and is asked of every set all the same; a witness with an empty set is refused.

No path between the sets writes memory, so the memory of every configuration of the run
is the entry's, and the fill is the value of every load in bounds (out of bounds is a
stop of the block, in the path's condition). The entry is in the domain: defined
parameters in the scope, every argument cell initialized.

What this rests on that the replayed cycle does not: the path relation (the symbolic
transition of a path between cuts), which O0 to O7 rest on too. The replayed cycle rests
on the evaluator alone. O0 to O7, `adoptProofTerm` and the scope are as they were.

### The search (untrusted)

`TerminationRecurrence.cpp`, called from `analyzeTermination` only after replay, where
there is no proof, no replayed cycle and no conflict, and only at the entries replay did
not settle (no entry could be made, or the fuel ran out; an entry that returned or
stopped is not tried). At each, with every cell 0 and then 1:

1. The run is followed from cut to cut, `maxRecurrenceSteps` (4) cuts, by asking the
   solver which path's condition holds of the one state and for the values after it.
2. At the cuts of the last arrivals the state is generalized. Of each variable three
   things are claimed, each weaker than the one before: it is the value it arrived with;
   its low 4, 3, 2 or 1 bits are that value's (what a step by a multiple of 2^k keeps);
   it is not poison. Houdini over the paths between those cuts lowers a claim a path does
   not keep. A counter that only grows keeps none and is not mentioned: the set is over
   the rest. At the cuts before them the set is the one state the run arrived with.
3. The closure (N3's formula) is asked here first; what passes is given to the check.

Its limits (`TerminationLimits`: entries 12, queries 600, witnesses checked 16) are the
search's; the check reads none of them. `--recurrent-sets=false` switches it off.

### What it does not find

A set that needs a relation between two variables (x < y kept by both moving), an input
that must differ from call to call, a memory that is not one value throughout, or a loop
that writes memory. The check would take a set with a relation; the search does not make
one. A loop that writes is refused by N0.


### Validation (2026-12-19)

Termination unit test: 158423 checks, 0 failures. lit: 52 of 52. `term_widths.mlir`
was changed for it: its `b2_wrap` (a cycle of 2^31 steps) was expected UNKNOWN and is now
refuted, so the test asks UNKNOWN with `--recurrent-sets=false` and the refutation by
default. The catalogue's proofs given again to the Z3 library
(`replay_obligations.py`, run alone): 74 proofs, 924 obligations, 0 mismatches, 9
recurrent sets. The 61 benchmark programs (`benchmarks/cook_wdk/README.md`, "A recurrent
set"): the proofs are as before (46 and 4 `call`, 47 and 4 `oracle`); filter.cpp and
settings in both modes, and ecdisp, voice.cpp and wavepcistream3.cpp in the `oracle` mode,
go from UNKNOWN to REFUTED_NONTERMINATING; replay 50 proofs and 973 obligations (`call`),
51 and 1097 (`oracle`), 0 mismatches.

## A short replay before the search (2026-12-19, base 1dc73cc)

### What was slow

The driver looked for a proof first (invariants, ranks, the invariants by CEGIS, the
ranks again) and replayed afterwards. For a loop that does not terminate that search is
made in full and finds nothing. Measured on 16 SV-COMP tasks with the expected verdict
false that gave no answer in 60 s (below): with 300 s, 14 are refuted, each by a replay
that repeats a configuration after 4 to 9 steps, after 63 to 282 s of which nearly all is
the proposer's queries; 60% of the solver's time on the 16 is spent in queries it leaves
undecided.

### What is done

`analyzeTermination`, after the query on the domain and before anything else: the
boundary entries (`parameterPoints`; no model of a failed obligation exists yet) are
replayed for at most `replayFirstFuel` steps each (4096; 16 times that in all, and never
more than `replayFuel`). A cycle found is given to `verifyNonterminationWitness`, the
same check as after the search; if it accepts, the verdict is REFUTED_NONTERMINATING and
no proof is looked for. Otherwise everything is as before, the replay after the search
and the recurrent sets included. `--replay-first=false` switches it off.

Nothing trusted is changed: `TerminationLimits::replayFirst` and `replayFirstFuel` are
read by the driver alone.

### What changes with it

- The witness of a refutation may be another one: the entry is a boundary value, where
  before it could be the model of a failed obligation.
- A refuted function reports no proposer statistics (0 queries).
- A proof and a cycle that disagree were reported as a conflict (verdict UNKNOWN); the
  cycle is now verified before a proof is asked for, so on this way the conflict is not
  seen and the verdict is the refutation. The unit test with a solver that lies holds
  both: the conflict with `replayFirst = false`, the refutation by default.

### Validation (2026-12-19)

Termination unit test: 158159 checks, 0 failures. lit: 53 of 53
(`term_replay_first.mlir` is new). The 61 benchmark programs
(`benchmarks/cook_wdk/README.md`, "A short replay before the search"): no verdict
changes; replay 50 proofs and 973 obligations (`call`), 51 and 1097 (`oracle`), 0
mismatches.

137 SV-COMP termination tasks (sv-benchmarks 7512b3bc: the 34 of
`BitVectors-Termination.set` and the 103 of `termination-restricted-15`; converted by
`cook_wdk/convert.py --nondet call` for an LP64 target, 60 s of wall time each, four at a
time; the tasks and results are not in this repository): 14 tasks go from no answer in
60 s to a correct false in about 0.01 s each, no other answer changes, and no answer is
wrong before or after. Correct true 78, correct false 29 to 43, without an answer 30 to
16.

## Piecewise ranks (T6, 2026-12-20)

`piecewiseRanks` in `TerminationProposers.cpp`, after every other family and only where
`TerminationLimits::piecewiseRanks` is set (`--piecewise-ranks`); the checker reads
neither, and with the switch off every search is as it was, query for query. The
candidates are terms with `ite`, which a certificate could always hold: nothing in
`checkCertificate` or in the obligations changed.

Each candidate is one term for every cut of the SCC, put to `attempt` like any other: the
paths on which it goes down are the level's strict paths, the rest go to the next level,
so `min(p, q)`, `|x|` or `-max(y, z)` can be the first component of a lexicographic rank.

A rank here is not bounded by the loop's guard, as a T1 or T3 rank is; it is bounded by
its width. For a program converted with `--signed-overflow=stop` that is the conversion's
reading at work: `while (x > 0) y = y - 1;` ends where `y - 1` overflows, and `y` is a
rank. T3's Farkas search already finds that rank; T6 adds shapes, not that reading. With
wrapping arithmetic the same loop has no such rank and is refuted.

`--max-rank-candidates` (default 96, the limit that was there) is for the lexicographic
ranks whose levels each spend candidates: `aaron3-1` of SV-COMP needs more than 96.

Measured (2026-12-20) on 887 SV-COMP termination tasks, converted with `--calls=inline
--signed-overflow=stop --arrays=scalars --recursion=loop --pure-input='__VERIFIER_nondet_*'`
and out-of-range reads left as accesses, the driver run with `--piecewise-ranks
--max-rank-candidates=400`: 60 s wall a task, then the 59 timeouts under BenchExec at
900 s CPU. 325 true, 143 false, 0 wrong, 793 points of 1590; the same tasks without the
family, measured the same way, 769. The 12 tasks that changed are all expected true and
were all unknown: `2Nested-1`, `aaron3-1`, `Copenhagen_disj-2`, `Piecewise`,
`Pure3Phase-1`, `TelAviv-Amir-Minimum`, `WhileFalse`, both `CookSeeZuleger-TACAS2013-Fig8a`,
`and-03`, `hh2012-ex3`, `Addition03-1`. No task lost its answer. Not measured: the
conversion with out-of-range reads as stops; a witness validator on any of these proofs.
BenchExec reported swapping during the 900 s run, so its times are not reliable.

Tests: `test/lit/term_piecewise_ranks.mlir`.

## A state below an extent (2026-12-21)

At the end of `invariantCandidates`: for each parameter that is the extent of a memory
(`Parameter::Dimension`) and each state of its sort that a run at the cut may still read,
sixteen at most, the candidate `s <u extent`. A program with no such parameter gets none,
and its candidate lists are as they were. They are for the programs `convert.py
--allocas=arguments` makes: the offset where a string's end was written is a state the
loop does not move, and that it is in range is what, with `offset <= that state`, puts
every access of the loop in range (O7). Like every invariant it is a suggestion, kept by
Houdini where it is inductive and checked again with the certificate.

Tests: `test/lit/term_alloca_argument.mlir` (without these candidates the first function
is only proven under a condition).


## Sums with an extent, of two widths (2026-12-22)

After the candidates above, and under the same condition (a parameter that is the extent
d of a memory): for a state x of d's width and a narrower state y, both carried by a loop
and both still read by a run at the cut, y extended with its sign and without,

- `x + y == d`: an offset going up from the first element beside the count of what is
  left (`dst++` while `n--`, n an `int`, the offset 64 bits wide);
- `x + 1 == y` and `y <=u d`: the same going down from the last element.

Sixty at most. Relation 6 makes sums only of variables of one width, so it made none of
these. They are suggestions like every other: kept where Houdini finds them inductive,
and checked again with the certificate. Nothing in the checker is changed.

Not made: `x + y + 1 == d` for two states of d's width (one offset going down as the
other goes up). On the one task found that needs it (SV-COMP's `cstrcpy_mixed_alloca`)
it was kept, and the checker's O4 of the rank then came back undecided by the solver, at
a 10 s and at a 60 s limit; without the candidate that program is proven under a
condition.

Measured (outside this repository; sv-benchmarks 7512b3bc; every conversion option,
`--out-of-range=access`, `--piecewise-ranks --max-rank-candidates=400`; 60 s wall, 4 at a
time; the MLIR byte for byte that of the run before, the answers of before kept for the
tasks without an answer at 60 s):

| | proven | refuted | against the expected answer |
|---|---|---|---|
| `Heap-Termination.set`, 218 tasks, before | 109 | 7 | 0 |
| the same, now | 113 | 7 | 0 |
| the 887 tasks of the other sets, before | 343 | 143 | 0 |
| the same, now | 344 | 143 | 0 |

The five are the four `cstrncpy` tasks (`cstrncpy-alloca-1`, `cstrncpy_diffterm_alloca`,
`cstrncpy_mixed_alloca`, `cstrncpy_reverse_alloca`) and `array-memsafety/openbsd_cmemset-alloca-1`,
each proven under a condition before. No task with an answer at 60 s before is without it
at 60 s now. No witness was validated.

Tests: `test/lit/term_extent_sums.mlir` (with the driver from before these candidates
each of its two functions is only proven under a condition).
