# Ablation: no limit on the invariant candidates (`GG_TERM_UNCAPPED`)

Branch `exp/houdini-uncapped`, cut from `exp/houdini-triples` (`cb751e9`). Measured 2026-12-12,
i8 probes, timeout 180 s a function. Status of every number: MEASURED.

## What is lifted

`GG_TERM_UNCAPPED=1` replaces `TerminationLimits::maxInvariantCandidates` (600) by 1000000 in
`lib/GeneralizedGemm/TerminationProposers.cpp` (`candidateLimit`), and with it every bound derived
from it: relations 1 to 5 (600), the orderings (300), the relations (150), relation 6 (150),
relation 7 (150), the triples (150). Unset, the driver is as `cb751e9`.

Not lifted, and so still in force in "uncapped": at most 8 loop-carried variables a cut for the
orderings and relations 6, 7 and the triples; at most 4 parameters as right-hand sides; at most 3
closed values a state; `maxProposerQueries` (2500, not reached: the most queries of a function
are 1020); `maxRankCandidates` (96).

## How it was measured

One binary, built from `8015df9` (the source of this branch; later commits change scripts and
data only) in a separate build directory; A = variable unset (capped), B = `GG_TERM_UNCAPPED=1`.
Every JSON records the driver's path, sha256 and mtime, the commit it was built from as the
caller stated it, the commit of the script, and every row the 1-minute load average before it.
`script_checkout_dirty` is true in all of them because the output files of the run itself were
untracked or modified; the scripts were committed (`ebe607d`) before the runs.

    M="python3 uncapped_measure.py --driver <driver> --driver-commit 8015df9"
    $M --mode capped   --out measure-capped.json
    $M --mode uncapped --out measure-uncapped.json
    $M --mode capped   --only stress --runs 3 --out stress3-capped.json
    $M --mode uncapped --only stress --runs 3 --out stress3-uncapped.json
    $M --mode capped   --only stress --runs 3 --out stress3-capped-after.json
    python3 uncapped_compare.py measure-capped.json measure-uncapped.json

A first repeat of the stress probes ran while something else loaded the machine (15-minute load
4.6 on 8 cores after it; capped `multi_var_6` took 33.2 s for 20.9 s): its counts were the same,
its seconds were discarded and it was run again, with the load recorded (0.65 to 1.13 in the
runs kept) and the capped runs both before and after the uncapped ones.

## Result, whole corpus, one run a function

| corpus | functions | candidates A -> B | queries A -> B | seconds A -> B | x seconds | verdict changes | timeouts B |
|---|---|---|---|---|---|---|---|
| stress | 3 | 2745 -> 5143 | 2573 -> 2396 | 75.2 -> 79.5 | 1.06 | 0 | 0 |
| pairs | 10 | 2051 -> 2051 | 1526 -> 1526 | 10.8 -> 11.1 | 1.02 | 0 | 0 |
| probes | 50 | 39901 -> 39901 | 3736 -> 3736 | 41.4 -> 41.6 | 1.00 | 0 | 0 |
| regression | 63 | 19006 -> 19006 | 3427 -> 3427 | 47.3 -> 47.3 | 1.00 | 0 | 0 |

Only the three stress probes differ in anything (verdict, queries, kept, ranks, or a count).

## Result, stress probes, three runs each

Counts, queries and kept are the same in every run of a mode. Seconds: all three, and the median.

| function | candidates A -> B | r6 | r7 | triples | queries | kept | A before | B | A after | x median (B / A before) |
|---|---|---|---|---|---|---|---|---|---|---|
| `multi_var_4` | 673 -> 691 | 108 -> 108 | 150 -> 168 | 32 -> 32 | 576 -> 575 | 53 -> 55 | 5.22 5.28 5.38 (5.28) | 5.93 5.98 6.08 (5.98) | 5.23 5.22 5.28 (5.23) | 1.13 |
| `multi_var_6` | 995 -> 1565 | 150 -> 270 | 150 -> 470 | 150 -> 160 | 978 -> 930 | 73 -> 113 | 20.76 20.65 20.70 (20.70) | 14.94 14.94 15.00 (14.94) | 20.81 20.71 20.76 (20.76) | 0.72 |
| `multi_var_8` | 1077 -> 2887 | 150 -> 504 | 150 -> 924 | 150 -> 448 | 1019 -> 891 | 91 -> 195 | 48.96 52.01 49.51 (49.51) | 58.63 58.93 58.62 (58.63) | 49.45 49.86 49.26 (49.45) | 1.18 |

All verdicts are `UNKNOWN` (`no rank for the SCC at L1`) in both modes.

## What it shows, and what it does not

- No bound is reached in any of the 123 functions of pairs, probes and regression: their counts,
  queries and kept invariants are the same in A and B. The bounds bind only in the three stress
  probes.
- No timeout, and no blow-up of time: at 8 variables 2.7 times the candidates cost 1.18 times the
  seconds and fewer queries. At 6 variables B is faster, 0.72 times the seconds, in all three
  runs and against the capped runs before and after it; why is not examined (UNKNOWN).
- The coverage-gap hypothesis is not confirmed on this corpus: no verdict changes. The 6 `UNKNOWN`
  of regression reach no bound, so their gap is not one of quota. The three stress probes need a
  sum of N variables, which is no candidate with or without a bound, so they cannot show a gap
  either; B does keep more invariants there (55 / 113 / 195 against 53 / 73 / 91).
- So this corpus gives no evidence that the bounds are necessary, and none that they cost a
  proof. UNKNOWN: functions of many cuts with 8 variables each, widths above i8, more than 8
  variables a cut (the cap of 8 was not lifted), and where the seconds go (no profile).
