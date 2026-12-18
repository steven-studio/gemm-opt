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

To run again:

    python3 fetch.py
    python3 convert.py --clang-dir /usr/lib/llvm-18/bin --out mlir-call --nondet call src/*.c
    python3 run.py --driver <build>/generalized-gemm-termination-report --mlir mlir-call \
        --out results-call --wall 60 --jobs 1

`test/lit/term_cook_wdk.mlir` holds five small loops, one per cause of failure. All five are
written by hand after testapp.c, cvsndrcv.c, filter.cpp.c and voice.cpp.c; none is the output
of `convert.py` on a benchmark file.
