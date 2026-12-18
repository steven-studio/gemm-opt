# T2p after the even step and the residue invariants: widths at the default budget

The run of `../periodic_budget` again (same script, same 15 functions and 3 class tables,
widths 8, 16, 32, 64), at the default budget only, after the changes of
`docs/GENERALIZED_GEMM_G2B_P1.md`, "The even common step" and "64 bits". 2026-12-17,
worktree `gemm-opt-p1`, build tree `build-p1` (Release), solver "z3 4.13.3", three jobs,
other sessions' load on the machine: the seconds are single samples.

    nice python3 research/generalized-gemm/test/fuzz/termination_budget_measure.py \
      --driver build-p1/generalized-gemm-termination-report \
      --generator research/generalized-gemm/test/lit/Inputs/gen_loops.py \
      --out research/generalized-gemm/test/fuzz/data/periodic_budget_p1b \
      --widths 8,16,32,64 --budget-width 32 --rlimits 20000000 --timeouts 10000 \
      --wall 300 --total 5400 --jobs 3

132 runs in 1779 s; none killed, skipped or failed. Files as in `../periodic_budget`
(`summary.txt`, `runs.csv`, `queries.csv`, `commands.txt`, `inputs/`); the raw traces are
not in the repository.

`offline/`: the strict descent query of the accepted rank of `c_wrap` at 64 bits as the
proposer asked it before the change (`c_wrap_i64_strict.smt2`), rewritings of its rank by
hand, and the two programs that timed them (`zt.cpp`: answer, milliseconds and Z3's
"rlimit count", no resource limit; `zp.cpp`: the goal after simplify, propagate-values,
solve-eqs, elim-uncnstr, simplify with som). `g++ -O1 zt.cpp -lz3`. The table of the
document is from `./zt 40000 <file>...`.
