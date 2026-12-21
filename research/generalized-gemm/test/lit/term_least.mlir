// The programs that the affine rank by least coefficients (TerminationProposers.cpp,
// leastAffine) was written for, now proved by the search that replaced it: the linear rank
// by Farkas' lemma (farkasRank). The search that takes the template's coefficients and
// constant from the solver's models (cegis) finds a rank or not as the solver chooses its
// models: with Z3 4.13 it gave none for @t3_swap and @t3_low at 8 bits, with Z3 4.8 it gave
// one. Every command here runs with that search off (--max-cegis-rounds=0) but the last ones,
// so what is checked does not turn on it. The coefficients of the Farkas ranks are the
// solver's vertex of the relaxation (for @t3_swap at 8 bits 257 times a state that holds 1,
// plus x + y): they are not checked here; term_farkas.mlir checks ranks whose coefficients
// are fixed.
//
// The programs are the catalogue's (Inputs/gen_loops.py), and no other family has a rank for
// them: with both searches off there is none.

// RUN: python3 %S/Inputs/gen_loops.py 8 > %t8.mlir
// RUN: python3 %S/Inputs/gen_loops.py 4 > %t4.mlir
// RUN: python3 %S/Inputs/gen_loops.py 64 > %t64.mlir

// while (x > 0 && y > 0) (x, y) = (y - 1, x), at 8, 4 and 64 bits.
// RUN: %termreport %t8.mlir --function=t3_swap --max-cegis-rounds=0 | FileCheck %s --check-prefix=FARKAS
// RUN: %termreport %t4.mlir --function=t3_swap --max-cegis-rounds=0 | FileCheck %s --check-prefix=FARKAS
// RUN: %termreport %t64.mlir --function=t3_swap --max-cegis-rounds=0 --replay-fuel=1000 | FileCheck %s --check-prefix=FARKAS
// Two branches, (x - 1, y + 1) and (x + 1, y - 3): 2x + y descends on both.
// RUN: %termreport %t8.mlir --function=t3_two_step --max-cegis-rounds=0 | FileCheck %s --check-prefix=FARKAS
// The same loop continuing below zero (x + 42 > 0 && y + 42 > 0): 2x + y is negative there,
// and it is the constant that keeps the rank in range.
// RUN: %termreport %t8.mlir --function=t3_low --max-cegis-rounds=0 | FileCheck %s --check-prefix=FARKAS
// FARKAS:     "origin": "T3 linear, Farkas"
// FARKAS:     "rank": [
// FARKAS:     "strict":
// FARKAS:     "verdict": "PROVEN_TERMINATING"{{$}}

// With neither search of an affine rank, no rank: the other families have none for these.
// --max-least-rounds=0, kept for the earlier command lines, switches the Farkas search off
// as --farkas-ranks=false does.
// RUN: %termreport %t8.mlir --function=t3_swap --max-cegis-rounds=0 --max-least-rounds=0 | FileCheck %s --check-prefix=NEITHER
// RUN: %termreport %t8.mlir --function=t3_two_step --max-cegis-rounds=0 --max-least-rounds=0 | FileCheck %s --check-prefix=NEITHER
// RUN: %termreport %t8.mlir --function=t3_low --max-cegis-rounds=0 --farkas-ranks=false | FileCheck %s --check-prefix=NEITHER
// NEITHER: "reason": "no rank for the SCC at L{{[0-9]+}}"
// NEITHER: "verdict": "UNKNOWN"

// As the tool is run, both searches on: proved, whichever of the two finds the rank.
// RUN: %termreport %t8.mlir --function=t3_swap | FileCheck %s --check-prefix=PROVEN
// RUN: %termreport %t8.mlir --function=t3_two_step | FileCheck %s --check-prefix=PROVEN
// RUN: %termreport %t8.mlir --function=t3_low | FileCheck %s --check-prefix=PROVEN
// PROVEN: "verdict": "PROVEN_TERMINATING"{{$}}
func.func private @unused()
