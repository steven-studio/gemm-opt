# Witnesses for `replay_witness_test.py`

| files | what they are |
|---|---|
| `and-05-false`, `not-02`, `or-04`, `or-05`, `or-05-false` (`.c`, `.yml`) | five programs that can run for ever, and the violation witnesses that gemm-opt (b4d4f2d) wrote for them in the formal run of 2026-12-29, byte for byte |
| `not-03.wrong.yml`, `or-01.wrong.yml` with `not-03.c`, `or-01.c` | two witnesses **written wrong on purpose** on 2027-01-01, in the same form, for two programs that end on every input. No checker may accept them. CPAchecker 4.2.2 confirms both |

Why the two programs end, whatever the input:

- `not-03.c`: in a round `x > 0` and `y > 0`. If `x > y`, then `y = ~x` is negative and the next test
  ends the loop. Otherwise `x` falls by one, and it is never below zero.
- `or-01.c`: `b` starts at 30 and `b = b|a` takes no bit away, so `b >= 30` in every round and
  `x = x-b` falls by at least 30 each time until it is not positive.

The programs are those of the SV-COMP 2026 benchmark set (sv-benchmarks at commit 7efe28dd,
`c/termination-bwb/`), unchanged: copyright 2021 Y. Cyrus Liu, Apache License 2.0
(`LICENSE.Apache-2.0.txt`). A witness holds the SHA-256 of its program, so they cannot be edited.
