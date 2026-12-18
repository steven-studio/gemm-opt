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

- `call`: an external call, as written. The analysis refuses external calls, so this is what
  the tool answers on the benchmark as it is.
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

To run again:

    python3 fetch.py
    python3 convert.py --clang-dir /usr/lib/llvm-18/bin --out mlir-call --nondet call src/*.c
    python3 run.py --driver <build>/generalized-gemm-termination-report --mlir mlir-call \
        --out results-call --wall 60 --jobs 1

`test/lit/term_cook_wdk.mlir` holds five small loops, one per cause of failure, and is run
a second time after `mlir-opt --mem2reg`, where the loop with its counter in a cell is proven. All five are
written by hand after testapp.c, cvsndrcv.c, filter.cpp.c and voice.cpp.c; none is the output
of `convert.py` on a benchmark file.
