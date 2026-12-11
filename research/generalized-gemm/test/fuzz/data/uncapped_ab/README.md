# Ablation: no limit on the invariant candidates (`GG_TERM_UNCAPPED`)

Branch `exp/houdini-uncapped`, cut from `exp/houdini-triples` (`cb751e9`). Measured 2026-12-12,
one run a function, i8 probes, timeout 180 s a function. Status of every number: MEASURED.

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

One binary, built from this branch in a separate build directory; A = variable unset (capped),
B = `GG_TERM_UNCAPPED=1`.

    python3 uncapped_measure.py --driver <driver> --mode capped   --out measure-capped.json
    python3 uncapped_measure.py --driver <driver> --mode uncapped --out measure-uncapped.json
    python3 uncapped_compare.py measure-capped.json measure-uncapped.json

Raw: `measure-capped.json`, `measure-uncapped.json`, and the `.log` of each.

## Result

| corpus | functions | candidates A -> B | queries A -> B | seconds A -> B | x seconds | verdict changes | timeouts B |
|---|---|---|---|---|---|---|---|
| stress | 3 | 2745 -> 5143 | 2573 -> 2396 | 76.0 -> 80.4 | 1.06 | 0 | 0 |
| pairs | 10 | 2051 -> 2051 | 1526 -> 1526 | 11.1 -> 11.2 | 1.00 | 0 | 0 |
| probes | 50 | 39901 -> 39901 | 3736 -> 3736 | 42.3 -> 44.1 | 1.04 | 0 | 0 |
| regression | 63 | 19006 -> 19006 | 3427 -> 3427 | 48.1 -> 48.7 | 1.01 | 0 | 0 |

The only functions in which anything differs (verdict, queries, kept, ranks, or a count):

| function | verdict A -> B | candidates | r6 | r7 | triples | queries | kept | seconds |
|---|---|---|---|---|---|---|---|---|
| `multi_var_4` | UNKNOWN -> UNKNOWN | 673 -> 691 | 108 -> 108 | 150 -> 168 | 32 -> 32 | 576 -> 575 | 53 -> 55 | 5.53 -> 6.03 |
| `multi_var_6` | UNKNOWN -> UNKNOWN | 995 -> 1565 | 150 -> 270 | 150 -> 470 | 150 -> 160 | 978 -> 930 | 73 -> 113 | 20.91 -> 15.05 |
| `multi_var_8` | UNKNOWN -> UNKNOWN | 1077 -> 2887 | 150 -> 504 | 150 -> 924 | 150 -> 448 | 1019 -> 891 | 91 -> 195 | 49.61 -> 59.28 |

## What it shows, and what it does not

- No bound is reached in any of the 123 functions of pairs, probes and regression: their counts,
  queries and kept invariants are the same in A and B. The bounds bind only in the three stress
  probes.
- No timeout, and no blow-up of time: at 8 variables 2.7 times the candidates cost 1.19 times the
  seconds and fewer queries; at 6 variables B is faster (one run each, no repeat).
- The coverage-gap hypothesis is not confirmed on this corpus: no verdict changes. The 6 `UNKNOWN`
  of regression reach no bound, so their gap is not one of quota. The three stress probes need a
  sum of N variables, which is no candidate with or without a bound, so they cannot show a gap
  either; B does keep more invariants there (55 / 113 / 195 against 53 / 73 / 91).
- So this corpus gives no evidence that the bounds are necessary, and none that they cost a
  proof. UNKNOWN: functions of many cuts with 8 variables each, widths above i8, more than 8
  variables a cut (the cap of 8 was not lifted), and the variance of the seconds.
