// The invariants whose coefficients the solver chooses from counterexamples
// (TerminationProposers.cpp, synthesizeInvariants and invariantCegis), on by default and run
// only where the rank search found no rank. Each function below has a branch that makes no
// progress (^stall), dead only under a linear invariant of the loop head with a coefficient
// outside {-1, 0, 1}, which the candidates of Houdini (relations 6 and 7) do not hold.
// scaled_budget_stall, half_budget_stall and unit_budget_stall are copied from
// test/fuzz/data/houdini_cegis/nonunit/nonunit_probes.mlir, where run_nonunit.py measures them
// and the exhaustive oracle at i8 says every entry returns; scaled_budget_stall_64 (its width
// changed) and scaled_budget_broken (a control that does not terminate) are written here.
//
// a + 2*b == n (mod 2^8) is conserved. The candidate is found over several rounds of
// counterexamples (samples of states reached, steps, and the state of the stall to exclude).
// RUN: %termreport %s --function=scaled_budget_stall | FileCheck %s --check-prefix=SCALED
// SCALED: "function": "scaled_budget_stall"
// SCALED: "failure": "",
// SCALED: "verdict": "PROVEN_TERMINATING"{{$}}
// RUN: env GG_TERM_CANDIDATE_COUNTS=1 %termreport %s --function=scaled_budget_stall \
// RUN:   2> %t.scaled.err > /dev/null
// RUN: FileCheck %s --check-prefix=SCALED-LOG --input-file=%t.scaled.err
// SCALED-LOG: [inv-cegis] cut L{{[0-9]+}} path {{[0-9]+}} equality: kept after {{[2-9]|[1-9][0-9]}} rounds: {{.*[2-4]\*.*}} == 0 (mod 2^8)
// SCALED-LOG-NEXT: [inv-cegis] cut L{{[0-9]+}} path {{[0-9]+}} equality: the stall is not enabled
//
// Switched off (the environment, or 0 rounds): UNKNOWN, as before it.
// RUN: env GG_TERM_INV_CEGIS=0 %termreport %s --function=scaled_budget_stall \
// RUN:   | FileCheck %s --check-prefix=OFF
// RUN: %termreport %s --function=scaled_budget_stall --max-invariant-cegis-rounds=0 \
// RUN:   | FileCheck %s --check-prefix=OFF
// OFF: "function": "scaled_budget_stall"
// OFF: "verdict": "UNKNOWN"
//
// Its limits end it with what was kept, never with a verdict: one round, or three queries.
// RUN: env GG_TERM_CANDIDATE_COUNTS=1 %termreport %s --function=scaled_budget_stall \
// RUN:   --max-invariant-cegis-rounds=1 2> %t.rounds.err | FileCheck %s --check-prefix=OFF
// RUN: FileCheck %s --check-prefix=ROUNDS --input-file=%t.rounds.err
// ROUNDS: equality: gave up after 1 rounds
// RUN: env GG_TERM_CANDIDATE_COUNTS=1 %termreport %s --function=scaled_budget_stall \
// RUN:   --max-invariant-cegis-queries=3 2> %t.queries.err | FileCheck %s --check-prefix=OFF
// RUN: FileCheck %s --check-prefix=QUERIES --input-file=%t.queries.err
// QUERIES: its queries are spent
//
// The same at 64 bits: 2^64 is not an int64_t, and the congruence is still written.
// RUN: %termreport %s --function=scaled_budget_stall_64 | FileCheck %s --check-prefix=WIDE
// WIDE: "function": "scaled_budget_stall_64"
// WIDE: "verdict": "PROVEN_TERMINATING"{{$}}
//
// A bound, a + 2*b >= n: no equality holds, the template of bounds is asked after it.
// RUN: %termreport %s --function=half_budget_stall | FileCheck %s --check-prefix=HALF
// HALF: "function": "half_budget_stall"
// HALF: "verdict": "PROVEN_TERMINATING"{{$}}
//
// Control: a + b == h is a candidate of relation 6, a rank is found without the synthesis,
// and it is not run.
// RUN: env GG_TERM_CANDIDATE_COUNTS=1 %termreport %s --function=unit_budget_stall \
// RUN:   2> %t.unit.err | FileCheck %s --check-prefix=UNIT
// RUN: FileCheck %s --check-prefix=UNIT-LOG --input-file=%t.unit.err
// UNIT: "verdict": "PROVEN_TERMINATING"{{$}}
// UNIT-LOG-NOT: [inv-cegis]
//
// Control: b starts at h - 1, the stall is reached and kept for ever. Nothing the synthesis
// keeps can exclude it, and the cycle is found by replay as before.
// RUN: %termreport %s --function=scaled_budget_broken | FileCheck %s --check-prefix=BROKEN
// BROKEN: "function": "scaled_budget_broken"
// BROKEN: "verdict": "REFUTED_NONTERMINATING"

// a rises by 2 to n = h + h and b falls by 1 from h, for h >= 0. The stall is taken when
// b <= 0.
func.func @scaled_budget_stall(%h: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %ok = arith.cmpi sge, %h, %c0 : i8
  cf.cond_br %ok, ^pre, ^x
^pre:
  %n = arith.addi %h, %h : i8
  cf.br ^h(%c0, %h : i8, i8)
^h(%a: i8, %b: i8):
  %g = arith.cmpi slt, %a, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi sgt, %b, %c0 : i8
  cf.cond_br %p, ^step, ^stall
^step:
  %a1 = arith.addi %a, %c2 : i8
  %b1 = arith.subi %b, %c1 : i8
  cf.br ^h(%a1, %b1 : i8, i8)
^stall:
  cf.br ^h(%a, %b : i8, i8)
^x:
  return
}

// scaled_budget_stall at i64.
func.func @scaled_budget_stall_64(%h: i64) {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %c2 = arith.constant 2 : i64
  %ok = arith.cmpi sge, %h, %c0 : i64
  cf.cond_br %ok, ^pre, ^x
^pre:
  %n = arith.addi %h, %h : i64
  cf.br ^h(%c0, %h : i64, i64)
^h(%a: i64, %b: i64):
  %g = arith.cmpi slt, %a, %n : i64
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi sgt, %b, %c0 : i64
  cf.cond_br %p, ^step, ^stall
^step:
  %a1 = arith.addi %a, %c2 : i64
  %b1 = arith.subi %b, %c1 : i64
  cf.br ^h(%a1, %b1 : i64, i64)
^stall:
  cf.br ^h(%a, %b : i64, i64)
^x:
  return
}

// a rises by 2 to n = h + h and b falls by 1 from h only where a & 2 is set, for h >= 0. No
// equality holds; the stall is taken when b <= 0.
func.func @half_budget_stall(%h: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %ok = arith.cmpi sge, %h, %c0 : i8
  cf.cond_br %ok, ^pre, ^x
^pre:
  %n = arith.addi %h, %h : i8
  cf.br ^h(%c0, %h : i8, i8)
^h(%a: i8, %b: i8):
  %g = arith.cmpi slt, %a, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi sgt, %b, %c0 : i8
  cf.cond_br %p, ^go, ^stall
^go:
  %a1 = arith.addi %a, %c2 : i8
  %low = arith.andi %a, %c2 : i8
  %odd = arith.cmpi ne, %low, %c0 : i8
  cf.cond_br %odd, ^move, ^keep
^move:
  %b1 = arith.subi %b, %c1 : i8
  cf.br ^h(%a1, %b1 : i8, i8)
^keep:
  cf.br ^h(%a1, %b : i8, i8)
^stall:
  cf.br ^h(%a, %b : i8, i8)
^x:
  return
}

// a rises by 1 to h and b falls by 1 from h, for h >= 0. The stall is taken when b <= 0.
func.func @unit_budget_stall(%h: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %ok = arith.cmpi sge, %h, %c0 : i8
  cf.cond_br %ok, ^pre, ^x
^pre:
  cf.br ^h(%c0, %h : i8, i8)
^h(%a: i8, %b: i8):
  %g = arith.cmpi slt, %a, %h : i8
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi sgt, %b, %c0 : i8
  cf.cond_br %p, ^step, ^stall
^step:
  %a1 = arith.addi %a, %c1 : i8
  %b1 = arith.subi %b, %c1 : i8
  cf.br ^h(%a1, %b1 : i8, i8)
^stall:
  cf.br ^h(%a, %b : i8, i8)
^x:
  return
}

// scaled_budget_stall with b from h - 1: at a = n - 2, b = 0 and a < n, the stall for ever.
func.func @scaled_budget_broken(%h: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %ok = arith.cmpi sge, %h, %c0 : i8
  cf.cond_br %ok, ^pre, ^x
^pre:
  %n = arith.addi %h, %h : i8
  %b0 = arith.subi %h, %c1 : i8
  cf.br ^h(%c0, %b0 : i8, i8)
^h(%a: i8, %b: i8):
  %g = arith.cmpi slt, %a, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi sgt, %b, %c0 : i8
  cf.cond_br %p, ^step, ^stall
^step:
  %a1 = arith.addi %a, %c2 : i8
  %b1 = arith.subi %b, %c1 : i8
  cf.br ^h(%a1, %b1 : i8, i8)
^stall:
  cf.br ^h(%a, %b : i8, i8)
^x:
  return
}
