# The 61 Windows-driver termination benchmarks (Cook et al.), as MLIR

What is here, and where it came from (all fetched 2026-12-17):

- `src/` is **not in this repository**: `python3 fetch.py` downloads it. The 61 C programs
  of Cook, Kroening, Rümmer, Wintersteiger, "Ranking function synthesis for bit-vector
  relations" (TACAS 2010, LNCS 6015, pp. 236-250; Formal Methods in System Design 43(1),
  2013, Sect. 6.3) are taken unchanged from `test/tacas10-bitvectors/` of
  https://github.com/mmjb/T2 at commit `10f137385078750799e28bbb441d2cdca00cb40e`;
  `sources.sha256` records each file. The page the papers name
  (http://www.cprover.org/termination/ranking/index.shtml) answers 404. Why they are left
  out: `LICENSE.txt` of T2 gives its MIT licence to "all non-DLL files below src/", the
  benchmarks are under `test/`, they carry no notice of their own, and they were cut from
  Windows Driver Kit sources. The MLIR made from them (`mlir-*/*.mlir`) is left out for the
  same reason; `convert.py` makes it again.
- `labels.tsv`: 51 terminating, 10 not. The papers give the counts and no list. The list here
  is a set difference: the archive of
  https://aprove.informatik.rwth-aachen.de/eval/Bitvectors/ (`c.zip`, sha256 `1e32fbef…3c3b`)
  holds 51 of the 61 and its page says the non-terminating examples were left out. 40 of those
  51 are the T2 files but for white space; the other 11 differ in how `assume` is written (and
  three have it commented out).
- `convert.py`, `prelude.h`: C -> LLVM IR (clang 18, `i386-pc-windows-msvc`, `-fwrapv`, `-O0`
  then `mem2reg`) -> MLIR. The choices are in the comment at the top of `convert.py`.
  `mlir-call/` and `mlir-oracle/` are its output (only `conversion.tsv`, which says what was
  done to every program, is kept in git). All 122 files passed `mlir-opt`. The conversion was read by hand on a few
  programs and has not been tested against an execution of the C.
- `run.py`: the batch run. `results-call/`, `results-oracle/`: `results.tsv`, `summary.txt`
  (60 s per program, one program at a time, default budgets of the report tool, commit
  7f9d547). `raw/` (the JSON reports) is not kept in git.

The two modes differ in one thing: a call to a function with no body (`nondet()`, 
`READ_PORT_UCHAR()`, `min()` in ecdisp.c) inside a loop.

- `call`: an external call, as written. Until 2026-12-18 the analysis refused every
  external call, and `results-call/`, `results-call-m2r/` are what the tool answered then.
  Since then the converter declares `nondet()` a pure input and the analysis models it:
  see "Pure input calls" below.
- `oracle`: a read of an unknown array of 2^32 elements at a 32-bit counter. It lets the rest
  of the analysis be measured, and it is an approximation: the values repeat after 2^32
  calls, so a proof under it is not a proof for every sequence of values, and a
  non-terminating run that needs chosen values is never an exact repetition.

## Loop variables left in memory (`--mlir-opt`)

Two terminating programs were UNKNOWN in both modes because the variable their loop turns
on is a memory cell in the converted program, and the analysis proposes no rank over a
value that is only ever in memory:

- testapp.c: the counter `G_ReadLen` is a global. LLVM's `mem2reg` promotes `alloca`s only,
  and the converter writes the global as a `memref.alloca` of one element (the program is
  one function).
- mp_util.c: `FlagsObj` is a local, first read through `(volatile ULONG *)`. That read is a
  `load volatile` in the IR, and `mem2reg` promotes no `alloca` with a volatile load or
  store. The converter writes the read as a plain load: the object itself is not declared
  volatile.

`convert.py --mlir-opt <path of mlir-opt>` passes every converted file through
`mlir-opt --mem2reg`, which makes a one-element `memref.alloca` that is only loaded and
stored into block arguments. Nothing of the report tool changes. A file with a cell that
is read before it is written is left as it was (st_misc.c: mem2reg would make the read
`ub.poison`, which the tool refuses). Of the 61, testapp and mp_util are promoted; the
other 58 have no such cell. `mlir-call-m2r/`, `mlir-oracle-m2r/`, `results-call-m2r/` and
`results-oracle-m2r/` are the output and the runs (commit f5678c9, same limits). Against a
run of the unpromoted files with the same binary, the only verdicts that differ are those
two, UNKNOWN to PROVEN_TERMINATING, in both modes:

| mode | 51 terminating, before | after | 10 non-terminating, before and after |
|---|---|---|---|
| `call` | 29 proven, 3 if-defined, 19 unknown | 31 proven, 3 if-defined, 17 unknown | 5 refuted, 5 unknown |
| `oracle` | 44 proven, 4 if-defined, 2 unknown, 1 timeout | 46 proven, 4 if-defined, 1 timeout | 5 refuted, 5 unknown |

This rests on the `--mem2reg` of the MLIR this was run with (llvm-project 40546308d471),
which promotes a memref of one element; other versions were not looked at.

`replay.py` gives every recorded proof obligation of a set of `.mlir` files to the Z3
library outside the analyzer and compares the answers, as `test/fuzz/replay_obligations.py`
does for its catalogue.

## Pure input calls (`call` mode, 2026-12-18)

What the 61 programs call that has no body (clang 18, the -O0 IR of each `main`):

| function | call sites | result | arguments | where | attributes of the LLVM declaration |
|---|---|---|---|---|---|
| `nondet` | 30 in 20 files | i32 (27), i64 (2), i16 (1) | none | 28 in a cycle, 2 outside | none |
| `min` | 1 (ecdisp.c:21) | i32 | 2 integers | in a cycle | none |
| `READ_PORT_UCHAR` | 1 (common.cpp.c:20) | i8 | 1 pointer | in a cycle | none |

No declaration and no call site carries a memory attribute (`memory(none)`, `readnone`):
the sources declare `int nondet();` or nothing. What a function is can therefore not be
read from the IR, and is said by a list, in `convert.py`:

- **A pure input**: the name is on the list (`nondet`; `--pure-input NAME` adds one) and
  the call passes no argument (since 2026-12-19 a listed name is a pure input with
  arguments as well: "A device read given as a pure input", below). In a cycle and with `--nondet=call` the call is written
  to a declaration with the attribute `gg.pure_input`, which the termination analysis
  reads as: any value at each call, and nothing else done
  (`docs/GENERALIZED_GEMM_G2A.md`, "Pure input calls"). This is the benchmark's reading
  of `nondet()`.
- **Anything else** is declared without the attribute and the analysis refuses the
  function, as before: `min(a, b)` is a function of its arguments, and
  `READ_PORT_UCHAR(port)` reads a device; nothing in the benchmark says what either
  may do. `conversion.tsv` says which rule each call fell under and why.

The rule is on the function's name and the shape of the call, the same for every file;
no file or benchmark is named anywhere. `--nondet=oracle` is as it was (its output is
byte for byte that of `mlir-oracle-m2r/`), and so is a call outside every cycle (a
parameter). The files are passed through `mlir-opt --mem2reg` as above, which keeps the
attribute; st_misc is again the one file left unpromoted.

`mlir-call-pure/` and `results-call-pure/`: this conversion and its run (60 s per
program, one at a time, default budgets). Before: `results-call-m2r/`; the binary of this
change on those inputs gives the same 61 reports but for the path in the fingerprint.

| | 51 terminating | 10 non-terminating |
|---|---|---|
| before | 31 proven, 3 if-defined, 17 unknown | 5 refuted, 5 unknown |
| after | 45 proven, 4 if-defined, 1 unknown, 1 timeout | 7 refuted, 3 unknown |

The 18 that changed, all from UNKNOWN (`ExternalCall`):

- to PROVEN_TERMINATING (14): allocsup, comm, csynth2.cpp, easup, eeprom, gart,
  hwsim.cpp, isochapi, miniport2.cpp, moudep, mpu.cpp, namelookup, queue, rtstream.cpp;
- to PROVEN_TERMINATING_IF_DEFINED (1): st_misc (two struct fields nothing initialises);
- to REFUTED_NONTERMINATING (2): voice.cpp and wavepcistream3.cpp, both labelled
  non-terminating; the replayed run has `nondet()` return one value at every call;
- to TIMEOUT (1): cvsndrcv, which is labelled terminating and is not proven (the
  `oracle` mode times out on it as well).

Still UNKNOWN: common.cpp (`READ_PORT_UCHAR`) and ecdisp (`min`), not pure inputs;
filter.cpp and settings, no rank and no replayed cycle, as before. No verdict is against
a label. The verdicts are those of the `oracle` mode on the same programs but for
three: voice.cpp and wavepcistream3.cpp, which the oracle leaves UNKNOWN, and common.cpp,
which the oracle proves because it replaces `READ_PORT_UCHAR` too.

Replay (`replay.py --wall 120` over `mlir-call-pure/*.mlir`, the proofs given again to
the Z3 library outside the checker): 49 proofs, 920 obligations replayed, 0 mismatches;
cvsndrcv gives no report within 120 s and is not replayed.

To run again:

    python3 fetch.py
    python3 convert.py --clang-dir /usr/lib/llvm-18/bin --out mlir-call-pure --nondet call \
        --mlir-opt <llvm build>/bin/mlir-opt src/*.c
    python3 run.py --driver <build>/generalized-gemm-termination-report --mlir mlir-call-pure \
        --out results-call-pure --wall 60 --jobs 1

## A rank per cut (2026-12-18, base 553ac2a)

`results-call-p2/` and `results-oracle-p2/`: the same inputs (`mlir-call-pure/`,
`mlir-oracle-m2r/`), the same command and limits (60 s per program, one at a time, default
budgets), with the search for a rank of its own at each cut of an SCC and the relations
between the cuts' variables (`docs/GENERALIZED_GEMM_G2A.md`, "A rank per cut"). Before:
`results-call-pure/` and `results-oracle-m2r/`.

| mode | | proven | if-defined | refuted | unknown | timeout | wall |
|---|---|---|---|---|---|---|---|
| `call` | before | 45 | 4 | 7 | 4 | 1 | 173 s |
| `call` | after | 46 | 4 | 7 | 4 | 0 | 112 s |
| `oracle` | before | 46 | 4 | 5 | 5 | 1 | 207 s |
| `oracle` | after | 47 | 4 | 5 | 5 | 0 | 162 s |

One verdict changes, in both modes: cvsndrcv, TIMEOUT to PROVEN_TERMINATING, with the
origin `T5 linear per cut, Farkas`. No verdict is against a label. cvsndrcv, `call` mode,
with no limit on the wall time:

| | time | proposer queries | of them undecided | verdict |
|---|---|---|---|---|
| before | 119.5 s | 1696 | 17, in 58.4 s | UNKNOWN (no rank for the SCC at L1) |
| after | 3.2 s | 200 | 0 | PROVEN_TERMINATING |

In the `oracle` mode it is proven in 10.4 s (174 proposer queries, 2 undecided in 8.2 s).

The other rows that are not as before, verdicts unchanged:

- dump (REFUTED_NONTERMINATING, both modes): 173 to 194 queries, 28 to 29 invariants,
  13.8 s to 8.6 s; the replayed cycle is another one (period 208, before 769).
- ecdisp (`oracle` mode, UNKNOWN, no rank for the SCC at L3): 654 to 678 queries,
  25.6 s to 36.6 s. The new search is tried on its two-cut SCC and finds nothing; this is
  its cost where it does not help.

Replay (`replay.py --wall 120`): `call` 50 proofs, 959 obligations replayed, 0 mismatches;
`oracle` 51 proofs, 1052 obligations replayed, 0 mismatches; no program without a report.

`test/lit/term_cook_wdk.mlir` holds six small loops, one per cause of failure found on the
benchmark and one with the external function declared a pure input, and is run a second
time after `mlir-opt --mem2reg`, where the loop with its counter in a cell is proven. The
loop after cvsndrcv.c is proven since the rank per cut; `test/lit/term_per_cut_rank.mlir`
holds its variants. All are written by hand after testapp.c, cvsndrcv.c, filter.cpp.c and
voice.cpp.c; none is the output of `convert.py` on a benchmark file.

## A recurrent set (2026-12-19, base 59379cb)

`results-call-p3/` and `results-oracle-p3/`: the same inputs, command and limits as
`results-call-p2/` and `results-oracle-p2/`, with the search for a recurrent set where the
replay settles nothing (`docs/GENERALIZED_GEMM_G2A.md`, "A recurrent set"). A refutation of
this kind is accepted by `verifyNonterminationWitness` on the obligations N0 to N4 only.

| mode | | proven | if-defined | refuted | unknown | timeout | wall |
|---|---|---|---|---|---|---|---|
| `call` | before | 46 | 4 | 7 | 4 | 0 | 112 s |
| `call` | after | 46 | 4 | 9 | 2 | 0 | 110 s |
| `oracle` | before | 47 | 4 | 5 | 5 | 0 | 162 s |
| `oracle` | after | 47 | 4 | 10 | 0 | 0 | 164 s |

The rows that change, all from UNKNOWN (no rank) to REFUTED_NONTERMINATING, all labelled
nonterminating; no other row's verdict changes and none is against a label:

| program | mode | before | after | set at | entry | queries |
|---|---|---|---|---|---|---|
| filter.cpp | `call` | 0.59 s | 0.69 s | L1 | parameters 1 | 97 to 111 |
| filter.cpp | `oracle` | 0.58 s | 0.63 s | L1 | parameters 1 | 97 to 111 |
| settings | `call` | 5.97 s | 5.90 s | L1 | parameters 4294967288 | 66 to 78 |
| settings | `oracle` | 5.84 s | 5.96 s | L1 | parameters 4294967288 | 66 to 78 |
| ecdisp | `oracle` | 36.61 s | 37.20 s | L1 L3 | parameters 1 2147483647 2147483647, fill 0 | 678 to 744 |
| voice.cpp | `oracle` | 1.60 s | 1.68 s | L5 | parameters 3675417567, fill 0 | 128 to 156 |
| wavepcistream3.cpp | `oracle` | 10.38 s | 10.54 s | L5 | parameters 0 2147483647, fill 0 | 145 to 241 |

The times are of one run each. What the replay could not do: in filter.cpp and settings
the cycle is longer than the fuel (2^18 steps); in ecdisp no entry is built, the memory
being larger than the cells a replay may hold (2^16).

The two that stay UNKNOWN, `call` mode only, are not loops the analysis reads: common.cpp
(`unsupported: ExternalCall: external_READ_PORT_UCHAR_i8`, labelled terminating) and
ecdisp (`unsupported: ExternalCall: external_min_i32`, labelled nonterminating).

Replay (`replay.py --wall 120`, which also requires every N record of a recurrent set
discharged): `call` 50 proofs, 973 obligations replayed, 0 mismatches, 2 recurrent sets;
`oracle` 51 proofs, 1097 obligations replayed, 0 mismatches, 5 recurrent sets; no program
without a report.

In `test/lit/term_cook_wdk.mlir` the loop after filter.cpp.c is now refuted;
`test/lit/term_recurrent_set.mlir` holds loops of the three shapes (a step of four as in
filter.cpp, of eight as in settings, a memory too large to replay as in ecdisp), written
by hand.

## A device read given as a pure input (2026-12-19, base a2abdfe)

`convert.py --pure-input NAME` now holds for a call with arguments too: the call is written
to a declaration with `gg.pure_input` and its arguments are not passed on. This is a claim
about NAME by whoever gives the option, which nothing checks: the result is any value at
each call whatever the arguments, and the call does nothing else, to what they point at
included. `conversion.tsv` says of each such call `arguments not passed on`, and the first
line of the file names the option. Without the option the output is byte for byte that of
`mlir-call-pure/` (the 61 files and `conversion.tsv` compared). The analysis is not
changed: it reads a declaration without arguments, as before.

`mlir-call-port/` and `results-call-port/`: `--pure-input READ_PORT_UCHAR`, the same
command and limits otherwise. One file differs from `mlir-call-pure/`, common.cpp, in the
declaration and the call of `READ_PORT_UCHAR` (common.cpp.c:20, a read of a device port in
the loop's condition). Before: `results-call-p3/`.

| | proven | if-defined | refuted | unknown | wall |
|---|---|---|---|---|---|
| before | 46 | 4 | 9 | 2 | 110 s |
| after | 47 | 4 | 9 | 1 | 111 s |

One row changes: common.cpp, labelled terminating, from UNKNOWN (`unsupported:
ExternalCall: external_READ_PORT_UCHAR_i8`, 0.00 s) to PROVEN_TERMINATING (0.14 s, 30
queries, origin `T1 guard distance`), as in the `oracle` mode. No verdict is against a
label. Replay (`replay.py --wall 120`): 51 proofs, 986 obligations replayed, 0 mismatches,
2 recurrent sets, no program without a report.

The proof of common.cpp holds under the claim above and is not a proof about the device.
`min` (ecdisp.c:21) is not given as a pure input: its result is a function of its
arguments. ecdisp stays UNKNOWN in this mode.

    python3 convert.py --clang-dir /usr/lib/llvm-18/bin --out mlir-call-port --nondet call \
        --pure-input READ_PORT_UCHAR --mlir-opt <llvm build>/bin/mlir-opt src/*.c
    python3 run.py --driver <build>/generalized-gemm-termination-report --mlir mlir-call-port \
        --out results-call-port --wall 60 --jobs 1

## A short replay before the search (2026-12-19, base 1dc73cc)

`results-call-p5/` and `results-oracle-p5/`: the inputs of `results-call-p3/` and
`results-oracle-p3/` (`mlir-call-pure/`, `mlir-oracle-m2r/`), the same command and limits,
with the boundary entries replayed for a few steps before any search for a proof
(`docs/GENERALIZED_GEMM_G2A.md`, "A short replay before the search").

| mode | | proven | if-defined | refuted | unknown | wall |
|---|---|---|---|---|---|---|
| `call` | before | 46 | 4 | 9 | 2 | 110 s |
| `call` | after | 46 | 4 | 9 | 2 | 38 s |
| `oracle` | before | 47 | 4 | 10 | 0 | 164 s |
| `oracle` | after | 47 | 4 | 10 | 0 | 104 s |

No verdict changes. The rows that are not as before are refutations by replay, now made
without a query of the proposer (the times are of one run each):

| program | modes | before | after | proposer queries before |
|---|---|---|---|---|
| wavepcistream.cpp | both | 50.5 s | 0.01 s | 305 |
| dump | both | 8.4 s, 8.6 s | 0.01 s | 194 |
| wavepcistream3.cpp | `call` | 6.5 s | 0.01 s | 82 |
| voice.cpp | `call` | 6.1 s | 0.01 s | 56 |
| notify.1 | both | 0.7 s | 0.01 s | 45 |
| wavepcistream2.cpp | both | 0.5 s | 0.01 s | 58 |
| midatlas | both | 0.3 s | 0.01 s | 74 |

The replayed cycle of dump, notify.1, wavepcistream.cpp and wavepcistream2.cpp is another
one than before (dump: period 4, before 208): the entry is a boundary value. The
refutations by a recurrent set (filter.cpp, settings; ecdisp, voice.cpp and
wavepcistream3.cpp in the `oracle` mode) are as before, after the search.

Replay (`replay.py --wall 120`): `call` 50 proofs, 973 obligations replayed, 0 mismatches,
2 recurrent sets; `oracle` 51 proofs, 1097 obligations replayed, 0 mismatches, 5 recurrent
sets; no program without a report.

## Signed overflow that ends the run (`--signed-overflow=stop`, 2026-12-19, base 7ee8af2)

The benchmark is converted with `-fwrapv`: signed arithmetic wraps, the semantics its
authors state, and that stays the default (`--signed-overflow=wrap`). With the default the
61 files convert to the same bytes as before (`mlir-call-pure/`, compared after this
change).

`--signed-overflow=stop` is for C programs whose expected answer is given for the runs on
which no signed overflow happens (C leaves the others undefined). clang is run without
`-fwrapv`, marks the signed add, sub and mul `nsw`, and after each of them convert.py
writes a test and a branch to a block that returns:

| operation | overflowed when |
|---|---|
| `r = a + b` | `((a ^ r) & (b ^ r)) < 0` |
| `r = a - b` | `((a ^ b) & (a ^ r)) < 0` |
| `r = a * b` | the product of the sign extensions at twice the width is not the sign extension of `r` |

Nothing in the analysis or the checker changes: they are given another program. What a
verdict then says: PROVEN_TERMINATING, that every run ends or overflows; a refutation, that
a run goes on for ever with no such overflow. Not covered: `INT_MIN / -1`, division by
zero, shifts, conversions. `nsw` on any other operation is refused.

Why (measured on SV-COMP termination tasks, outside this repository; sv-benchmarks
7512b3bc, 60 s wall, `call` mode): with `wrap`, 6 of 361 tasks were refuted against the
expected answer (`termination-nla`: `dijkstra2`..`6-both-t.c`, `sqrt1-both-t.c`), each by a
run through a signed overflow (run natively on the reported entry with
`-fsanitize=signed-integer-overflow`: `2147483647 + 1` and `46341 * 46341`). With `stop`:
no answer against the expected one; 73 of the 74 refutations that agreed with the expected
answer are refuted again and one runs out of time; 17 tasks more are proven and 6 fewer
(time, and one with no rank found); 38 run out of time where 27 did.

Tests: `convert_test.py` (ctest `generalized-gemm-convert-signed-overflow`, on LLVM IR
written in the test, no clang needed) and `test/lit/term_signed_overflow.mlir`.

## Calls to functions the file defines (`--calls=inline`, 2026-12-20, base 367502c)

The benchmark's programs define `main` only, and a call to a function the file defines is
refused; that stays the default (`--calls=refuse`). With the default the 61 files convert
to the same bytes as before (`mlir-call-pure/`, compared after this change).

`--calls=inline` is for C programs with helper functions, and with the assertion functions
SV-COMP tasks carry (`reach_error`, `__VERIFIER_assert`). On the `-O0` LLVM IR, before
anything else:

1. `noinline` is taken off, and LLVM's inliner (`opt -passes=cgscc(inline)`, with a
   threshold nothing reaches) puts each body in place of its call. A recursive function is
   not inlined, its call stays, and the file is refused as before.
2. A call in `main` that ends the run becomes `main`'s return, and the rest of its block is
   dropped. Such a call is one to `abort`, `exit`, `_Exit`, `_exit` or `__assert_fail`,
   declared `noreturn` and without a body (`PROCESS_ENDERS`), or to a function defined in
   one block with nothing in it but locals, stores, loads and calls, of which the first is
   such a call (`void reach_error() { __assert_fail(...); }`), found to a fixpoint.
3. A call to any other function declared `noreturn` is refused (since 2026-12-22). Until
   then every function declared `noreturn` was taken to end the run. The attribute says
   only that the function does not come back: `void spin(void) { for (;;); }` may carry
   it. And clang writes `unreachable` after such a call and drops what follows, so there
   is nothing left to convert: `termination-bwb/reverse-bits1.i` of sv-benchmarks declares
   `__VERIFIER_nondet_int` so, its `main` is in LLVM IR one call and `unreachable`, and it
   was converted to a function that only returns.
   A pure input that is declared so is no longer refused (since 2027-01-01, `inputs_return`).
   The list of pure inputs says that it returns a value, as SV-COMP's rules say of
   `__VERIFIER_nondet_X` ("can be assumed to return an arbitrary value of the indicated
   type"), so clang is given the file with `noreturn` taken out of the attributes after the
   parameters of that function, spaces in its place. What is converted is the program without
   the attribute, to the byte, and a note in `conversion.tsv` says so. No other function
   loses it, and where it is written in another way (before the name, as `_Noreturn`, by a
   macro) the call is refused as before. Of the 2148 termination tasks of SV-COMP 2026 one
   has such an input, `reverse-bits1.i`: refused before, now `PROVEN_TERMINATING` after 0.95 s
   of CPU time, in a formal run of 2027-01-01 by `formal_run.sh` itself (`convert.py` with the
   sha256 b98d99d5…e663472d; 900 s of CPU time and 15 GB a task).
   `abort` and `__assert_fail` (glibc: it writes the message and calls `abort`) are not
   taken to end the run in a file that names `signal`, `sigaction` or another function
   that sets a handler (C11 7.22.4.1: "unless the signal SIGABRT is being caught and the
   signal handler does not return"), nor `exit` in one that names `atexit` or `on_exit` or
   has a destructor (C11 7.22.4.4: the registered functions are called first). `_Exit` and
   `_exit` call neither (POSIX). Assumed and not checked: that a function without a body
   which the file calls sets no handler and registers nothing, and that the write of the
   assertion's message comes back.
4. `main`'s `return` is the end of the run, and a file where it need not be is refused,
   with or without `--calls=inline` (since 2026-12-22, `outside_main`): one that names
   `atexit`, `on_exit` or `__cxa_atexit`, or has a destructor (a return from `main` is a
   call of `exit`, C11 5.1.2.2.3, which calls the registered functions first), or has a
   constructor (it runs before `main`). The registered function is not converted, so the
   file is refused whether that function returns or not.
5. A local of an inlined function is a local of `main` afterwards, and LLVM's inliner marks
   where its lifetime starts and ends (`llvm.lifetime.start`, `llvm.lifetime.end`). The
   markers were dropped unread until 2026-12-22. Now a file is refused (`check_lifetimes`)
   where such a local is used after its lifetime has ended (a pointer to it outlived the
   call), is read before it is written in the function (C gives no value; here it was
   what an earlier call had left, or one value for the whole run), has its address stored,
   passed on, compared or made an integer, or is pointed to by a pointer that may point
   elsewhere too. A store counts as a write only if it is to the local itself and of its
   whole size, so a local written piece by piece and then read is refused too.

The local of a block (since 2026-12-22): clang at `-O0` gives every local one `alloca` for
the whole call, so the local of a loop's body kept what the time round before had left in
it. C makes it a new object each time (N1570 6.2.4p6: its value "becomes indeterminate
each time the declaration is reached"). The file is now compiled once more, only to see
where clang puts the start and the end of each local's scope (`-O1` with LLVM's passes
off), and is refused (`check_scopes`) where a local whose scope is entered in a cycle is
read there before it is written, or where a local is read, written or passed on after its
block was left. A store counts as a write only if it is of the whole local, so an array
of a loop's body that is filled element by element and then read is refused too. A local
whose scope is entered once and that is read before it is written is one parameter, as
before.

`volatile` (since 2026-12-22): a file with an access to a volatile object anywhere in it
is refused (`no_volatile`). Such an object "may be modified in ways unknown to the
implementation" (N1570 6.7.3p7); here it was read as an ordinary one, which keeps what
was last stored.

What the program has not written (since 2026-12-22, `--unwritten=fresh`, the default): a
local of `main`, an element of an array, a field, a cell or a byte of `alloca(n)` that is
read before the program stored to it is a new value at each read, a call of the pure
input `input___unwritten_iN`, until a store. Until then it was one value for the whole run
(a parameter, or the contents of an argument). C gives such an object an indeterminate
value (N1570 6.7.9p10, 7.22.3.4), and WG14's proposed response to DR 451 is that it "can
appear to change its value"; a proof for one value at every read does not cover that.
How it is written:

- a local that is only loaded and stored (`fresh_locals`): where every way from entry to
  a load passes a store, nothing changes. Any other load is `select(written, held, new)`
  with a second local of one bit, false at entry and true after each store. Where the
  local is reached through a pointer first (`get(&x)` inlined), the pointers are made
  values first and the local kept in memory for that (`promote_locals`);
- an array made scalars (`--arrays=scalars`): a bit for each element; `a[i] = v` sets the
  bit of the element that `i` is and leaves the others, `a[i]` reads element and bit by
  the same select;
- every memory the emitter writes for `main` (an alloca that stays in memory, `alloca(n)`
  made an argument): a second memory of the same extent, of marks; a store sets the mark
  at its index, a load is `select(mark, held, new)`. The marks hold any contents at
  first, as every memory does to the termination tool, so the run where none is set, the
  program's, is one of those an answer is for;
- a global has its initial values, and is as before.

An element is one integer of one type here (a memory read at two types is refused, and
`memset`/`memcpy` are), so a store writes all of what a load reads: there is no part of
an element that is written. A local whose scope is entered in a cycle is refused where
it is read before it is written (above), and an `alloca` in a cycle is not made a memory,
so a mark is never to be taken back.
If a read of a local before its store is left as its parameter all the same, the file is
refused (`read_unwritten`).

What this does not do: an answer "does not terminate" may be for a run in which what was
not written is read as the values that keep the loop going. Such a run reads an
indeterminate value; whether it is a run of the program is not this converter's to say.

`--unwritten=fixed` is the old reading, in force only where it is given: one parameter, or
any contents of an argument, the same at every read. It is for comparing with results
from before, not for SV-COMP tasks, and a file made with it says so in its first line.

`undef`, `poison` and `freeze` (since 2026-12-22): a file with one of them in `main` is
refused. Until then `undef` and `poison` were each one more parameter. LLVM's reference
says of `undef` that it "can arbitrarily change its value over its live range" and that
"branching on an undefined value is undefined behavior"; a parameter is one value at every
use and every time round a cycle. `poison` is stronger (most instructions pass it on; it
is undefined behaviour as the condition of a `br`), and `freeze` gives "an arbitrary, but
fixed, value", which is not written either.

`--undef=parameter` is a compatibility mode for this benchmark only, and is in force only
where it is given on the command line (or as `undef="parameter"` to `convert`): nothing
chooses it, and a refusal never falls back to it. It is the old reading, the one the
files of this benchmark here were made with (`ioctl`: an uninitialised pointer read as an
integer): its sources read locals before they are written, as `// nondet` says. What it
does not say of a program, so that an answer got with it is not an answer for that
program in general:

- one parameter is one value for the whole run; `undef` may be another value at each use
  and each time round a cycle, so a run in which it changes is not in the model (a proof
  of termination does not cover it);
- a branch on `undef` or `poison` is undefined behaviour in LLVM, and comes from a read C
  leaves undefined or unspecified; the model takes the branch one way or the other and
  goes on, so a refutation may be of a run the program need not have;
- `poison` is treated as `undef`, though it is passed on by the instructions that use it.

It is not to be used for SV-COMP tasks, and the scripts that run them do not pass it.
A file made with it says so in its first line (`--undef=parameter`).
A local of `main` itself that is read before it is written is still one parameter.

Calls to functions without a body (since 2026-12-22; until then a call with no result was
dropped, and one that returned an integer outside every cycle was a parameter, whatever
the function):

| the call | what it becomes |
|---|---|
| a pure input (`nondet`, `--pure-input NAME`) that returns an integer and is given no pointer | as before: a parameter outside every cycle, a `gg.pure_input` call in one |
| any other function that returns an integer | an external call, in a cycle or not: the analysis refuses the function. (`--nondet=oracle`, the reading of this benchmark's sources, is as before) |
| `memset`, `memcpy`, `memmove`, LLVM's intrinsics of these names | refused: they write memory, and the write is not converted |
| a function that returns nothing, or a pointer | refused: it may write memory or a global, register a function with `atexit`, set a signal handler, or not come back |
| a pure input that returns nothing, or is given a pointer | refused: a pure input returns an integer and does nothing else |
| `llvm.lifetime.*`, `llvm.dbg.*`, `llvm.donothing` | dropped: markers |

That a result is not used says nothing of what the function does, so nothing is left out
for that reason. A function that registers a callback or sets a handler is in the fourth
row unless it returns an integer (`atexit`, `sigaction`), and then in the second; a file
that names `atexit` is refused before either (`outside_main`).

Still assumed: of a pure input, what the list says of it (for `__VERIFIER_nondet_*`,
SV-COMP's rules: an arbitrary value); and that the functions of `PROCESS_ENDERS` are the
C library's.

Nothing in the analysis or the checker changes: they are given another program. A failed
assertion is a run that ends, which is all termination asks; that it failed is not kept.
Trusted here, as clang and mem2reg already are: LLVM's inliner, and that the functions of
`PROCESS_ENDERS`, which the file only declares, are the C library's.

Measured on SV-COMP termination tasks (outside this repository; sv-benchmarks 7512b3bc,
`call` mode, `--signed-overflow=stop --calls=inline`, 60 s wall, 3 at a time): of 557
tasks (`BitVectors-Termination`, `ControlFlow-Termination`, and `Loops`, `BitVectors`,
`ControlFlow` of the Other sub-category) 211 are proven, 90 refuted, none against the
expected answer, 256 unknown: 512 points of 949. On the 361 of the first two sets, 364
points where `stop` alone had 345, and no task with an answer lost it; on the other 196,
148 points where every file was refused before. Unknown: a call left in a cycle that is
not a pure input 98 (`__VERIFIER_nondet_*` in a loop: not on the list, and not added
here), conversion refused 75, out of time 41, no rank 23, path limit 11, a proof under a
condition 6, a type 2. The 3 tasks out of time that were not so without inlining, run
again under BenchExec 3.38 (900 s CPU, 15 GB; the 4-core limit not enforced): all three
unknown (no rank twice, rank search out of queries once). No witness was validated.

Tests: `convert_test.py` (class `Calls`; the inliner test is skipped where
`/usr/lib/llvm-18/bin/opt` is missing) and `test/lit/term_inline_calls.mlir`.

## Small arrays as locals (`--arrays=scalars`, 2026-12-20, base 164b088)

An array stays memory by default (`--arrays=memory`), and with the default the 61 files
convert to the same bytes as before (`mlir-call-pure/`, compared after this change; with
`--arrays=scalars` they convert too, and no array of theirs is changed).

`--arrays=scalars` works on the LLVM IR after mem2reg. An array it takes is a local
`[N x iW]` of `main` or a global `[N x iW]` with a constant initializer, N at most 16
(`--arrays-limit N` for another bound, 1 or more; only 16 was measured),
whose address goes nowhere but into loads and stores through an index: a call given the
pointer, a phi or a store of it, or an offset from an offset leaves the array as it was.
Each element becomes a local. A local array's elements start at fresh arguments of the
function (C leaves them undefined), a global's at its initializer. An access by a
constant index in range is a load or a store of that local. An access by another index
is put behind a test `index <u N`: in range it is a chain of selects over the elements;
out of range it is

- `--out-of-range=access` (default): the access the program made, on an array kept for
  it, and then the end of the run. The analysis sees an access it cannot place, as it
  did before, and the proof stays one under a condition unless the range is shown.
- `--out-of-range=stop`: the end of the run. This is not the same program: C leaves an
  access out of range undefined, and here it is taken as a stop, as
  `--signed-overflow=stop` does for overflow. A proof then says nothing of a run that
  reads or writes out of range.

Nothing in the analysis or the checker changes. Two more things came with it: where clang
refuses a file as `gnu89` (two `for (int i ...)` in one function: "redefinition"), it is
run again as `gnu99`; and `convert()` takes `arrays` and `out_of_range`.

Measured on SV-COMP tasks (outside this repository; sv-benchmarks 7512b3bc, `call` mode,
`--signed-overflow=stop --calls=inline`, 60 s wall, 4 at a time; the 41 tasks out of time
convert to the same MLIR as without the option and keep their 900 s BenchExec results):
on the 557 tasks of the section above, 9 have an array made locals. With
`--out-of-range=access` the points stay 520 of 949: `loops/eureka_05.i`, refused before
(a global `int array[5]`), converts and is proven under a condition. With
`--out-of-range=stop` it is proven: 522. None against the expected answer in either. Of
the 75 files refused before, that one is the only one refused for a small array. On the
64 tasks of `Arrays.set` (9 with an array made locals): 0 points before and after in
both; 46 refused where 53 were (the `gnu99` run), 17 with a call left in a cycle that is
not a pure input, 1 proven under a condition. What holds those tasks is the call (`__VERIFIER_nondet_*` in a loop)
and pointers (a phi of a pointer 30, memory read at two widths 8), not the array. No
witness was validated.

Tests: `convert_test.py` (class `Arrays`) and `test/lit/term_scalar_arrays.mlir`.

## A function that calls itself as a loop (`--recursion=loop`, 2026-12-20, on the section above)

A call to a function that calls itself is refused by default (`--recursion=refuse`), and
with the default the 61 files convert to the same bytes as before.

`--recursion=loop` (with `--calls=inline`) gives each function that calls itself, and no
other, to LLVM's `mem2reg` and tail call elimination before the calls are inlined. Where
every call to itself is the last thing the function does (`return sum(n - 1, m + 1)`), or
is followed only by an operation LLVM carries in an accumulator (`return id(x - 1) + 1`),
the function comes back a loop with no call to itself, and the inliner puts it in `main`.
A function that still calls itself (two calls, as `fibo`; a call inside a call, as
`McCarthy91`; work after the call that is not such an operation) is as before: its call
stays and the file is refused, unless the inliner drops the call as never reached for the
constants `main` passes. (Since 2026-12-31 `--recursion-stack`, below, takes such a function
first.) Functions that call each other are for `--mutual-recursion`, below.

With `--signed-overflow=stop` a function is left as it was where the accumulator goes
through an operation marked `nsw` (`n + sum(n - 1)` on `int`): LLVM adds up in the other
order, the partial results are not the program's, and where one of them overflows says
nothing of where the program does. Unsigned and wrapping arithmetic do not mind the order.

Nothing in the analysis or the checker changes. Trusted here, beside the inliner: LLVM's
tail call elimination. A loop for a recursion has no stack: a run that C would end by
running out of stack is here a run like any other.

Measured on SV-COMP tasks (outside this repository; sv-benchmarks 7512b3bc, `call` mode,
`--signed-overflow=stop --calls=inline --recursion=loop`, 60 s wall, 4 at a time; tasks
out of time under BenchExec 3.38 at 900 s CPU, 15 GB, the 4-core limit not enforced: 41
with their results from before, their MLIR being the same, and the one new one run):
on the 557 tasks, 528 points of 949 where there were 520: of 8 files refused before, 3
are proven, 2 refuted, 2 have no rank found, 1 has a call left in a cycle. On the 102
tasks of `Recursive.set`, all refused before: 47 convert, 32 are proven (64 points of
195), 10 have a call left in a cycle that is not a pure input, 2 no rank, 2 a proof under
a condition, 1 a rank search out of queries (the new one, at 900 s), 55 are refused. None
against the expected answer. No witness was validated.

Tests: `convert_test.py` (class `Recursion`; skipped where `/usr/lib/llvm-18/bin/opt` is
missing) and `test/lit/term_recursion_loop.mlir`.

## Pure inputs by the beginning of their name (`--pure-input NAME*`, 2026-12-20, on the section above)

`--pure-input` takes a name that ends in `*` for every function without a body whose name
begins so. The default list is as it was (`nondet`), the 61 files convert to the same
bytes, and what the checker asks of a pure input is unchanged.

It is for SV-COMP tasks: `--pure-input='__VERIFIER_nondet_*'`. The rules of SV-COMP 2026
(https://sv-comp.sosy-lab.org/2026/rules.php, "Benchmark Verification Tasks", read
2026-12-20) say that `__VERIFIER_nondet_X()` "can be assumed to return an arbitrary value
of the indicated type" with "no side effects", which is what a pure input is here. It
stays a claim of whoever gives the option: nothing checks that a file's function of that
name is the one the rules mean (a file that defines it has its body inlined, and is not
touched by the option). A function that returns a float or a pointer is refused as before.

Measured on SV-COMP tasks (outside this repository; sv-benchmarks 7512b3bc, `call` mode,
`--signed-overflow=stop --calls=inline --recursion=loop --arrays=scalars
--pure-input='__VERIFIER_nondet_*'`, 60 s wall, 3 at a time; every task out of time under
BenchExec 3.38 at 900 s CPU, 15 GB, the 4-core limit not enforced, a run of an earlier
configuration being taken where the MLIR is the same), points of the 557 tasks, the 64 of
`Arrays.set`, the 102 of `Recursive.set`:

| | 557 (of 949) | Arrays (of 128) | Recursive (of 195) |
|---|---|---|---|
| without any of the three options | 520 | 0 | 0 |
| `--recursion=loop` alone | 528 | | 64 |
| all, `--out-of-range=access` | 640 | 0 | 72 |
| all, `--out-of-range=stop` | 646 | 16 | 72 |

None against the expected answer in any row, and no task with an answer lost it. With
`access`, of 723 tasks 285 are proven and 142 refuted; unknown: conversion refused 167, no
rank 51, a proof under a condition 38, rank search out of queries 21, path limit 13, out
of time at 900 s 4, a type 2. No call is left in a cycle. No witness was validated; the
rules' page says nothing of undefined behaviour under the termination property, so `stop`
for overflow and for an index out of range stay this converter's reading.

Tests: `convert_test.py` (class `PureInputs`) and `test/lit/term_verifier_nondet.mlir`.

## `--cells=typed` (2026-12-21)

Not for this benchmark. `int *p = alloca(sizeof(int));` is to clang K bytes with no type,
and `*p` a load of an `i32` from them: a memory of bytes read as an integer, which the
conversion refuses. With `--cells=typed` (`typed_cells`, on the module after mem2reg) such
an `alloca` in main() is a local of the integer type of K bytes where main only loads
that type from the pointer and stores that type to it. Every access is then to the whole
cell at its one type, so the bytes are that integer: the same program. Left as they were,
and refused as before: a cell whose pointer goes anywhere else (an offset, a phi, a call,
a comparison, a store of the pointer), one read at two types, one of 3, 5, 6, 7 or more
than 8 bytes, and an `alloca` in a cycle, which is a new cell at each pass. An `alloca`
outside every cycle is passed once at most and moves to entry. As every other local, the
cell starts as a parameter: read before it is written it holds any value.

Without the option the output is byte for byte that of `mlir-call-pure/` (the 61 files and
`conversion.tsv` compared).

Measured on the 218 tasks of SV-COMP's `Heap-Termination.set` (outside this repository;
sv-benchmarks 7512b3bc, every option above and `--out-of-range=access`, the driver with
`--piecewise-ranks --max-rank-candidates=400`, 60 s wall, 4 at a time, then the 4 tasks
out of time under BenchExec 3.38 at 900 s CPU, 15 GB, the 4-core limit not enforced): 61
proven and 7 refuted, none against the expected answer, where 5 and 5 were without the
option, and no task with an answer lost it. Of the 202 that are the `MainHeap` tasks of
SV-COMP 2026: 57 and 2, 116 points, from 2. (One of these answers, `skip_to`, and the 2
points before the option were not soundly derived: see the next section.) Of the 67 of them that were refused for a
memory read at two types: 56 proven, 2 refuted, 2 with no rank found or the search out
of queries, 1 with an obligation not discharged, 6 still refused for the same reason (an
array beside the cells). No witness was validated.

Tests: `convert_test.py` (class `TypedCells`).

## `--allocas=arguments`, and an alloca of several elements (2026-12-21)

Not for this benchmark.

**What was wrong.** `char *s = alloca(n)`, n not a constant, is `alloca i8, i64 %n` to
clang. The emitter read the type and not the count, and wrote a memory of one element;
`mlir-opt --mem2reg` then took every access to it for an access to that element, in
range or not, and a loop that walks the memory read what was last stored at every index.
Every task with an answer in the measurements above (536 answers) was converted again
without mem2reg and searched for a memory of one element accessed at an index that is
not a constant: one, SV-COMP's `termination-dietlibc/skip_to`, answered true as expected,
by that. Now: an `alloca` of a number of elements other than 1 is refused ("alloca of a
number of elements"), and mem2reg is not applied to a file with a memory of one element
accessed at an index that is not a constant (since 2027-01-01: or at a constant that is
not 0). The 61 files of this benchmark are byte for byte as before.

**The option** (`offset_pointers`, on the module after mem2reg):

1. An `alloca` of a number of bytes that is not a constant, outside every cycle, is an
   argument of the function: `memref<?xT> {llvm.noalias}`, T the one integer type it is
   read and written at. Its contents are any values: what is allocated is not
   initialized, and this conversion reads an element that was never written as any value
   (as it does a local). No other memory overlaps it: in the source they are two
   allocations. Its extent is the caller's, so the run goes on only where the count is
   that extent, and ends at the `alloca` otherwise; every count has its caller, so no
   run of the program is left out.
2. A pointer into such a memory is its offset in elements, a 64-bit integer: a
   getelementptr adds, a phi of pointers into one memory is a phi of offsets, two
   pointers into one memory compare as their offsets do, and against null a pointer into
   an `alloca` is not null.
3. A store of v at offset e that a run passes once at most, and that a load is sure to
   come after (it dominates the load), with no other store to that memory on any way
   between them, is forwarded: the load's value is v where its offset is e, and what the
   memory holds otherwise. The load stays where it was, so an access out of range is
   still one. This is what lets the analysis see that `while (*p) p++` ends at the 0
   written at `s[n-1]`: a certificate may not read memory, and after the forwarding the
   facts it needs are about integers.

A memory is left as it was, and refused, where a pointer into it does anything else: is
passed to a call, stored, converted to an integer, selected, compared or joined by a phi
with a pointer that is not into it, read at two types, moved by a getelementptr of
another element size. What main returns is not used by the conversion: `ret` is given 0,
and what no instruction that stays uses is dropped: a phi, getelementptr, cast, select or
icmp, and (since the section below) arithmetic that cannot end a run.

With it the proposer has one more kind of invariant candidate, made only for a program
with a memory whose extent is a parameter: "a state is below the extent"
(`TerminationProposers.cpp`, at the end of `invariantCandidates`).

Measured (outside this repository; sv-benchmarks 7512b3bc; every option above and
`--out-of-range=access`; the driver with `--piecewise-ranks --max-rank-candidates=400`;
60 s wall, 4 at a time, then BenchExec 3.38 at 900 s CPU for the tasks out of time):

| | proven | refuted | against the expected answer |
|---|---|---|---|
| `Heap-Termination.set`, 218 tasks, `--cells=typed` alone, without `skip_to` | 60 | 7 | 0 |
| the same with `--allocas=arguments` | 92 | 7 | 0 |
| the 887 tasks of the other sets, before | 325 | 143 | 0 |
| the same with both options | 337 | 143 | 0 |

No task with an answer lost it. Of the 202 `MainHeap` tasks of SV-COMP 2026: 88 proven
and 2 refuted, 178 points. Of the 77 of them that were refused for a phi of pointers: 31
proven, 15 proven under a condition (an access out of range was not excluded), 22 still
refused, 5 with no rank found or the search out of queries, 3 with a type the analysis
does not take, 1 with an obligation not discharged. The 39 that call `malloc` are
refused as before. For the 887, 59 of the 61 tasks out of time at 60 s have the answer
measured at 900 s before this change, their MLIR being the same and holding no memory of
a dynamic extent; the 2 others count as unknown. No witness was validated.

Tests: `convert_test.py` (class `OffsetPointers`) and
`test/lit/term_alloca_argument.mlir`.

## `--allocas=arguments`: what nothing uses is dropped (2026-12-21, on the section above)

Not for this benchmark. Of the 22 `MainHeap` tasks still refused for a phi of pointers,
20 had a pointer into the memory made an integer or joined with null, and in 19 of them
by something only main's return read: `return p - s` (two `ptrtoint` and a `sub`), or
the last place found, null at first, carried round the loop by two phis that read each
other. The step that drops what is dead after `ret` is given 0 looked one instruction at
a time and at no arithmetic. Now: what no instruction that stays reads, directly or
through others that are dropped, goes; and `add`, `sub`, `mul`, `shl` without `nsw` or
`nuw`, `and`, `or`, `xor`, `lshr`, `ashr` are among what may go. Arithmetic with `nsw` or
`nuw` stays (under `--signed-overflow=stop` a run ends where it overflows), and so does a
division (it can trap). Only inside `offset_pointers`, so only with the option.

Measured as in the section above (60 s wall, 4 at a time; the answers at 900 s of the
section above kept for the tasks whose outcome at 60 s is the same):

| | proven | refuted | against the expected answer |
|---|---|---|---|
| `Heap-Termination.set`, 218 tasks, before | 92 | 7 | 0 |
| the same, now | 108 | 7 | 0 |
| the 887 tasks of the other sets, before | 337 | 143 | 0 |
| the same, now | 342 | 143 | 0 |

No task with an answer lost it. 18 and 7 tasks are converted that were refused: 16 and 5
proven, 2 and 2 proven under a condition. Of the MLIR files made before, 142 of 145 and
623 of 623 are byte for byte the same after the first line; the 3 others (dietlibc's
`strlen`, `strspn`, `strcspn`) lost a counter nothing read, and are proven as before. Of
the 202 `MainHeap` tasks of SV-COMP 2026: 210 points (178 before). No witness was
validated.

## `--allocas=arguments`: a store forwarded through a cell (2026-12-21, on the section above)

Not for this benchmark. `while (*p) { if (*p == old) *p = new; p++; }` writes the memory
in the loop, so the 0 stored at `s[n-1]` before it was not forwarded: another store is
on the way. Now, for a store S that a run passes once at most, where every other store
to the memory that can be passed after S is one that S dominates, a local holds what
the memory holds at S's offset from S on: S gives it its value, each of those stores
gives it its own where its offset is S's and leaves it otherwise, and a load that S
dominates reads it where its offset is S's, and the memory otherwise. The load stays.
mem2reg makes the local a value. Where a store can be passed after S and also without
it, nothing is done, as before; a load that was forwarded without a cell still is.

Measured as in the section above (60 s wall, 4 at a time; the answers of the section
above kept for the tasks without an answer at 60 s):

| | proven | refuted | against the expected answer |
|---|---|---|---|
| `Heap-Termination.set`, 218 tasks, before | 108 | 7 | 0 |
| the same, now | 109 | 7 | 0 |
| the 887 tasks of the other sets, before | 342 | 143 | 0 |
| the same, now | 343 | 143 | 0 |

The two are `strreplace-alloca-1` and `array-memsafety/strreplace-alloca-2`. No task
with an answer lost it. Of the MLIR files, 158 of 163 and 628 of 630 are byte for byte
the same after the first line; of the 7 others, 2 are the tasks above, 4 (`cstrncat`)
are proven under a condition as before, and 1 (`count_up_and_down_alloca`) is out of
time at 60 s as before and had no answer at 900 s. No witness was validated.

## Functions that call each other, and returned values nothing reads (`--mutual-recursion`, `--recursion-returns`, 2026-12-31)

Not for this benchmark. Both options need `--calls=inline --recursion=loop`; without
`--recursion=loop` nothing changes. Both are on where they are not given, `inline` and
`slice`; when they came (2ec11d2 to a2cdeb1) the defaults were `refuse` and `forward`.

`--mutual-recursion=inline` (the default): where two functions call each other, are
the whole of their cycle of calls and neither calls itself, one is put in place of its
calls by LLVM's `always-inline` pass. The other then calls itself, and `--recursion=loop`
takes it from there. The one that stays is the one called from outside the pair, or the
one defined first where that does not decide; the other is called by nothing any more and is
taken out. Left as they were, and refused: three
functions in a cycle, a pair of which one calls itself too, a pair with `main`, a function
with a variable number of arguments or whose address is taken. `refuse`: no pair is looked
at, and a file with one is refused.

`--recursion-returns` is for a function that tail call elimination left calling itself,
where after each such call it only works out what it returns. The call is then made the
last thing the function does, and tail call elimination is tried again:

- `keep`: nothing is done.
- `forward`: only where the call's result is returned unchanged, and nothing
  after the call can end a run (an overflow under `--signed-overflow=stop`, a division).
  `EvenOdd01-2` needs it after the inlining: without it the call stays, and is refused.
- `slice` (the default): also where the value differs (`y = fact(x - 1); return y * x;`), if no other
  function reads it, or if only `main` does, to choose how it ends (`if (f(n) == 2) abort();`).
  The function then returns another value than the program's.

What `slice` asks beside that:

- Where an operation that goes can end a run, `main` alone calls the function, and `main` ends
  after the call whatever happens: a run that ended at that operation ends without it, too, and
  none is made endless.
- Where `main` reads the value, it alone calls the function, and after the call it has nothing
  but operations on values, branches that do not go round, and calls that end the run. With
  another value it ends in another way, and ends.
- A division never goes, unless it is by a number above 0 that is written there: a run may stop
  at it, read or not, the analysis then says no more than `PROVEN_TERMINATING_IF_DEFINED`, and
  without the division it would say more. (It did go until 8a40ecf.) Nor may `main` have one
  after the call where it reads the value.

What the function works out after the call may have branches, also by the call's result
(`if (r > 3) return 3;`), and they go with it. Where there are any, or where `main` reads the
value, a shift by a number of bits that is not written there may be nowhere in the file: a
branch by its value is a condition of the answer, too, and has to stay in sight.

A second call after the first, as in `fibonacci`, a call inside a call, as in `Ackermann`,
and a loop or a memory access after the call are left as they were. They are for
`--recursion-stack`, below, and refused where that does not take them.

Nothing in the analysis or the checker changes. Trusted here, beside what
`--recursion=loop` trusts: LLVM's `always-inline` pass, and the conditions `return_calls`
reads off the LLVM IR.

Measured on SV-COMP 2026 tasks (outside this repository; sv-benchmarks 7efe28dd), with the
options `scripts/svcomp/formal_run.sh` had then (there was no `--recursion-stack` yet). Of the
2148 tasks with the termination property 159 have a cycle of calls, and 3 are not taken by
clang. These 162 were converted by the version before (560dc69) and by this one, and the files
compared (not a formal run):

- with neither option given, which was `refuse` and `forward` then: the same MLIR after the
  first line, or the same refusal, for all 162;
- with `--mutual-recursion=inline --recursion-returns=slice`: 10 more are converted, and
  the others as before.

The 10 in a formal run (900 s CPU and 15 GB a task, 2 at a time), all refused before, all
with the expected answer `true`:

| needs | tasks | proven | witness confirmed by UAutomizer 0.3.2 |
|---|---|---|---|
| `--mutual-recursion=inline` | `EvenOdd01-1`, `EvenOdd01-2`, `EvenOdd03`, `afterrec_2calls-2` | 4 | 4 |
| `--recursion-returns=slice` | `LogRecursive`, `RecursiveMultiplication-1`, `TerminatorRec02`, `TwoWay`, `rec_strlen-alloca-1`, `rec_strlen-alloca-2` | 6 | 3 |

UAutomizer answers "unknown" for the witnesses of `LogRecursive` and the two `rec_strlen`.
`MutualRecursion_1a` and `MutualRecursion_1b` stay refused: after the inlining the function
has four calls to itself, one after the other (`--recursion-stack`, below).

Tests: `convert_test.py` (class `RecursionReturns`; skipped where `/usr/lib/llvm-18/bin/opt`
is missing).

## A function that still calls itself, as a loop that keeps its calls (`--recursion-stack`, 2026-12-31)

Not for this benchmark. The option needs `--calls=inline --recursion=loop`; without
`--recursion=loop` nothing changes. It is for a function that calls itself after all of the
above: two calls one after the other, as in `fibonacci`, or a call inside a call, as in
`Ackermann`.

- `refuse`: the call stays, and the file is refused. This was the default when the option
  came (1ef6b83 to fd96171).
- `explicit`: the function is made one loop that keeps, of each call that has not come back,
  where it goes on and the values it needs there, on a stack of 2^32 frames.
- `tabled` (the default): the same, and the calls that have come back are kept with what they
  returned, so that none is made twice. A call with the arguments of one that is still running
  starts that one again: the program does not come back from such a call either. The rows are a
  memory of any contents and any number of rows. With too few of them the run ends early, and
  is the same up to there. Each call has a row by its arguments; of a function of one argument
  the calls with 0, -1, 1, -2, 2 have the rows 0 to 4 (-1 had the last of 2^32
  before). A run on small numbers of either sign then fits a small table, and small tables
  are where the analysis looks for a run without an end.

The function's arguments alone must decide what it does: integers, of 32 bits together at
most, for `tabled` of 64 (a row then has two numbers), no memory but its own locals, no call
but to itself and to functions that end the run. Any other function is left as it was, and
refused. No value is guessed, no call is left out, and nothing is cut off at a depth: the
loop can run forever exactly where the function can (`explicit_stack` and `tabled_stack` in
`convert.py` say why).

Nothing in the analysis or the checker changes. Trusted here, beside what
`--recursion=loop` trusts: LLVM's `mem2reg` and `reg2mem`, and the rewriting itself.

Measured on SV-COMP 2026 tasks (outside this repository; sv-benchmarks 7efe28dd), with the
options `scripts/svcomp/formal_run.sh` had then, without this one:

- `refuse`, then the default: the 2148 tasks with the termination property converted by the
  version before (0142c37) and by this one, with 40 s for a conversion (not a formal run): the
  same for 2049, all 159 with a cycle of calls among them; the other 99 took longer and were
  not compared, and none of them has such a cycle;
- of the 159 tasks with a cycle of calls 49 are converted without it and 96 with `tabled`;
  with `--mutual-recursion=inline` as well, 53 and 119 (not a formal run).

Eight of them in formal runs (900 s CPU and 15 GB a task, 2 at a time), with `tabled`, all
refused before:

| task | expected | answer | seconds | witness, by UAutomizer 0.3.2 |
|---|---|---|---|---|
| `Fibonacci01-2` | true | true | 14.6 | out of memory |
| `Parts` | true | true | 96.2 | out of memory |
| `MutualRecursion_1b` | true | true | 51.7 | out of memory |
| `MutualRecursion_1a` | false | false | 0.1 | confirmed |
| `Ackermann-2` | true | true | 83.3 | out of memory |
| `Ackermann01-1` | true | unknown | 255.0 | – |
| `Ackermann02` | true | unknown | 209.2 | – |
| `MultCommutative-2` | true | unknown | 179.5 | – |

`MutualRecursion_1a` and `MutualRecursion_1b` need `--mutual-recursion=inline` as well. The
three `unknown` are rank searches out of queries. UAutomizer came to its limit of 7 GB (that
of SV-COMP 2026 for a validator) on each of the four witnesses for `true`, after 44 to 62 s:
in these runs none of them is confirmed, and none rejected (in the later run below `Parts` is
confirmed). They hold no invariants; the rank and the invariants are not translated to C.

The ranks found are lexicographic, and of the program's own numbers. For `Fibonacci01-2`:
the calls that can still return (each returns once), then going on after a call before
starting one, then `n - 1`. For `Parts` the two loops of `main` come first (`x - p`,
`x - q`), then the same two, then the arguments `p` and `q`.

`explicit` finds no rank for `Fibonacci01-2`. On a stack alone a run that ends has the same
depth and the same `n` twice, from `x` = 4 on, and with the top k frames compared as well
from `x` = k + 4 on (looked at for k up to 8). The task goes up to `x` = 46, where a rank
that reads the top of the stack would need 43 frames of it.

Tests: `convert_test.py` (classes `ExplicitStack` and `TabledStack`; skipped where
`/usr/lib/llvm-18/bin/lli` is missing) and `scripts/svcomp/witness_test.py`.

### `tabled` as the default (2026-12-31)

The first line of a converted file names the option wherever it is in force, given or not, as
it does for `--recursion-returns`; `--recursion-stack=refuse` converts as before. Without
`--recursion=loop` (this benchmark) nothing changes and nothing is named.
`scripts/svcomp/formal_run.sh` gives `--recursion-stack=tabled` itself, and starts nothing
unless the first line of a small converted program names it and its other options.

`--mutual-recursion` was `refuse` and `--recursion-returns` was `forward` in what follows here.

What the new default changes, on the 2148 tasks with the termination property and with the
options of `formal_run.sh` (both converters on every task, not a formal run):

- 2100 tasks as before: for 2078 the inliner is given the same module, or the file was refused
  before that, and 22 are refused with either default;
- 47 are converted that were refused;
- 1 that was converted is now another file: in `afterrec-2` the inliner had dropped the
  recursive call as never reached, and now the function is given to the table before that.

Those 48 in a formal run, by `formal_run.sh` itself (4bab436; 900 s of CPU time and 15 GB a
task, 2 at a time):

| | proven | refuted | unknown | against the expected answer |
|---|---|---|---|---|
| the 47 that were refused | 33 | 1 (`NestedRecursion_2b`) | 13 | 0 |
| `afterrec-2`, proven before | 1 | | | 0 |

By verdict that is 69 points on these tasks where there were 2 (68 by the rule of SV-COMP, which
counts an answer false only with a confirmed witness). The proofs took 2 to 206 s of CPU time,
the 48 tasks together 3059 s, the longest 384 s without an answer. The 13 unknown:

- the rank search was out of queries: `Ackermann01-1`, `Ackermann02`, `Binomial`,
  `LogRecursive`, `MultCommutative-2`, `RecursiveMultiplication-1`, `TwoWay`;
- no rank was found: `McCarthy91-1`, `McCarthy91-2`, `McCarthy91_Recursion`,
  `NestedRecursion_2c`, `rec_counter3`;
- a proof under a condition: `recHanoi03-1`.

`LogRecursive`, `RecursiveMultiplication-1` and `TwoWay` are proven in the run further up that
was given `--recursion-returns=slice`. With `slice` the table changes nothing in these three:
the files are the same but for the first line, with `tabled` and with `refuse`.

UAutomizer 0.3.2 confirms 25 of the 34 witnesses for `true`. It ran out of its 7 GB on 5
(`Ackermann-2`, `Fibonacci01-2`, `Fibonacci03`, `Fibonacci04`, `Fibonacci05`) and says
"unknown" of 4 (`id_b2_o3`, `id_b3_o2-2`, `id_b3_o5-2`, `id_b5_o10-2`). On the one witness for
`false` it ran out of its 90 s of CPU time. It rejects none. `Parts` is among the 25: in the
run above UAutomizer had run out of memory on the same witness after 59 s, and here it was
done after 91 s with 2.4 GB at most, so what it says of a program can change from run to run.

### `inline` and `slice` as the default (2026-12-31)

As with the table: the first line of a converted file names the two wherever they are in force,
given or not; `--mutual-recursion=refuse` and `--recursion-returns=forward` (or `keep`) convert as
before; without `--recursion=loop` (this benchmark) nothing changes and nothing is named; and
`scripts/svcomp/formal_run.sh` gives them itself. The small program it converts before it starts
has three functions that are refused where one of the three options is off, one each.

What the two new defaults change, on the 2148 tasks with the termination property and with the
options of `formal_run.sh` (both converters on every task, not a formal run):

- 2116 tasks as before: for 2101 the inliner is given the same module, 9 were refused before
  that, and 6 are refused with either defaults;
- 28 are converted that were refused, 23 of them by `inline` and 5 by `slice`;
- 4 that were converted are other files now, by `slice`: `LogRecursive`,
  `RecursiveMultiplication-1`, `TerminatorRec02` and `TwoWay` were given to the table, and are
  loops without one.

Those 32 in a formal run, by `formal_run.sh` itself (f9edd27; 900 s of CPU time and 15 GB a
task, 2 at a time):

| | proven | refuted | unknown | against the expected answer |
|---|---|---|---|---|
| the 28 that were refused | 23 | 1 (`MutualRecursion_1a`) | 4 | 0 |
| the 4 that are other files | 4 | | | 0 |

One of the 32 had an answer before, `TerminatorRec02`: proven with the table in 206 s of CPU
time, and now in 1 s. By verdict that is 55 points on these tasks where there were 2. The proofs
took 1 to 120 s of CPU time, the 32 tasks together 2457 s, the longest 463 s without an answer.
The 4 unknown (`NestedRecursion_1a-2`, `NestedRecursion_1b`, `NestedRecursion_1d`, `id2_b3_o2`)
are rank searches out of queries.

UAutomizer 0.3.2 confirms the witness for `false` and 20 of the 27 for `true`. It ran out of its
7 GB on `MutualRecursion_1b` and says "unknown" of 6 (`LogRecursive`, `id2_b2_o3`, `id2_b3_o5`,
`id2_b5_o10`, `rec_strlen-alloca-1`, `rec_strlen-alloca-2`). It rejects none.

Against v0.5 the three options for recursion change 76 tasks: 62 have an answer where 1 had, and
none is against the expected one (this run and the one of the 48 above put together).

The three options together were also compared with the C programs themselves, on 526 random ones
(not a formal run; the script is not in this repository). Both were compiled and run on pairs of
inputs, 4208 runs, an overflow or a division by zero ending the run: what is made ends exactly
where the C program does. 82 of the programs were changed by `slice`. With one of the conditions
of `slice` or `forward` taken away on purpose, differences are found, for each of the three
conditions that were tried.

### Rows for small numbers, and a wider `slice` (2026-12-31)

Of the 32 tasks above 4 have no answer. They are converted; it is the analysis that stops:

- `NestedRecursion_1a-2` does not terminate, and a run that shows it calls `rec1(-1)`. The row of
  that call was 4294967295, and the replay looks at tables of up to 65536 cells. The row is 1 now.
- `id2_b3_o2`: two functions call each other and look at what came back (`if (ret > 3) return 3;`),
  and `main` stops with an error where the result is 2. `slice` did not take that, and the search
  for an invariant about the table used up the 2500 queries. Now it is a loop that counts down.
- `NestedRecursion_1b` and `NestedRecursion_1d` call themselves with what a call returned. That
  value is only in the table, and the search has no candidate about what a memory holds. They stay
  without an answer. With the bound `rec1(y) <= max(y, 0)` written into the C programs by hand both
  are proven, in 5 min 22 s and 5 min 58 s; nothing here finds that bound.

What the rows and the wider `slice` change, on the 2148 tasks with the termination property and
with the options of `formal_run.sh` (both converters on every task, not a formal run): 62 are other
files now. The other 2086 are as before, 5 with a table of a function of two arguments among them.

Those 62 in a formal run of 2027-01-01, by `formal_run.sh` itself (`convert.py` with the sha256
ff361f5d…f511a067; 900 s of CPU time and 15 GB a task, 2 at a time). What they had before is from
the two formal runs above:

| | tasks | had an answer | proven | refuted | unknown | against the expected answer | queries, over those that had an answer |
|---|---|---|---|---|---|---|---|
| a loop now, a table before | 23 | 22 | 23 | | | 0 | 5828, now 320 |
| a table still, with other rows | 39 | 29 | 27 | 3 | 9 | 0 | 14618, now 14630 |
| together | 62 | 51 | 50 | 3 | 9 | 0 | 20446, now 14950 |

53 have an answer where 51 had. New are `id2_b3_o2`, proven, and `NestedRecursion_1a-2`, refuted. No
answer is lost, and the 9 unknown were unknown before, for the same reasons. By verdict that is 103
points on these tasks where there were 100 (102 by the rule of SV-COMP, which counts an answer false
only with a confirmed witness). The 62 tasks took 3088 s of CPU time together, the longest 349 s
without an answer.

UAutomizer 0.3.2 confirms the witness for `NestedRecursion_1a-2`, and says "unknown" of the one for
`id2_b3_o2`. Of all 53 it confirms 37 of the 50 for `true` and 2 of the 3 for `false`. It says
"unknown" of 8, ran out of its 7 GB on 5, and out of its 90 s of CPU time on 1
(`NestedRecursion_2b`). It rejects none.

A function of two arguments keeps its rows. With such a row for each of the two, tried on three
tasks, `Ackermann-2` loses its proof (1152 queries; then none in 2512), `Ackermann02` gets one
(1360), and `Ackermann01-1` has none either way.

That a division stays (6fdc0b6) changes the file of no task.

Compared with the C programs themselves as above: 1079 random programs, 212 of which `slice` takes
by what is new, a branch by the value or a `main` that chooses its end by it, and no difference.
That does not show whether a condition of a proof got lost. For that: 728 random programs with
shifts and divisions, built with UBSan and run on 24 pairs of inputs. 253 were made a loop, and
none with an undefined run was answered `PROVEN_TERMINATING`; without the rules on shifts and
divisions 16 of 64 were. (The scripts are not in this repository.)
