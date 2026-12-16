# Budget measurement of the termination analysis on wrapping loops (2026-12-17)

Tree: `feat/p1-periodic-rank` at `048c8a8` plus `test/fuzz/termination_budget_measure.py`
(uncommitted when this ran). Driver: `build-p1/generalized-gemm-termination-report`
(Release), solver "z3 4.13.3" as the traces' first line says. 8 cores, other sessions
running (load about 3 before the start), 3 processes at a time.

Command, from the root of the worktree:

    nice python3 research/generalized-gemm/test/fuzz/termination_budget_measure.py \
      --driver build-p1/generalized-gemm-termination-report \
      --generator research/generalized-gemm/test/lit/Inputs/gen_loops.py \
      --out research/generalized-gemm/test/fuzz/data/periodic_budget \
      --widths 8,16,32,64 --budget-width 32 \
      --rlimits 20000,200000,2000000,20000000 --timeouts 10,100,1000,10000 \
      --wall 300 --total 2700 --jobs 3

Each run is one process, `generalized-gemm-termination-report <file> --function=<f>
--timeout-ms=<t> --rlimit=<r> --periodic-ranks=<true|false> --log=<trace>`; all 222 command
lines are in `commands.txt`.

Files: `summary.txt` (the tables the script prints), `per_function.txt` (one line per run),
`runs.csv`, `queries.csv` (one row per solver query: stage, answer, ms, size, the solver's
reason), `inputs/` (the MLIR the runs read).  The raw traces (`traces/`, the `--log` of
every run, gzip, 1.8 MB) are not in the repository; `queries.csv` is made from them, and
the command above writes them again.

222 runs in 1513 s. None was killed at the 300 s limit, none was skipped by the 2700 s
limit, none ended in an error. Every time is one sample under foreign load. A query that
Z3 ends with "canceled" is counted as a timeout where it ran at least nine tenths of the
timeout and as the resource limit otherwise: that split is this script's, not Z3's.

What the numbers say is in `summary.txt` and `per_function.txt`; nothing here is a claim
beyond them.
