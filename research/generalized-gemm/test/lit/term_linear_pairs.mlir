// Linear relations of two loop-carried variables, among the relations that the termination
// certificate's proposer makes (TerminationProposers.cpp, the sixth relation): x + y == v,
// x - y == v and y - x == v, where v is a parameter, zero, or a closed value that x or y takes.
// The orderings and bounds above them are of one variable against another or against a value,
// never of a combination, so a loop whose progress rests on a conserved sum or difference had
// no rank. They are candidates like the others: kept only where the solver shows them on every
// path into a cut, and the certificate made of them is checked again by itself.
//
// Measured with test/fuzz/linear_pairs_measure.py; held to the exhaustive oracle at a small
// width by test/fuzz/linear_pairs_oracle.py (which rewrites the width of this file).
//
// a + b == n is conserved; the stall branch (b <= 0) is dead only under it, with a >= 0.
// RUN: %termreport %s --function=sum_stall | FileCheck %s --check-prefix=SUM
// SUM: "function": "sum_stall"
// SUM: "failure": "",
// SUM: "verdict": "PROVEN_TERMINATING"{{$}}
//
// The same, unsigned: a <u n and a + b == n give b != 0 with no sign fact.
// RUN: %termreport %s --function=sum_stall_unsigned | FileCheck %s --check-prefix=UNSIGNED
// UNSIGNED: "function": "sum_stall_unsigned"
// UNSIGNED: "verdict": "PROVEN_TERMINATING"{{$}}
//
// y - x == m is conserved, m > 0 by the entry guard, and the step of x is y - x.
// RUN: %termreport %s --function=diff_step | FileCheck %s --check-prefix=DIFF
// DIFF: "function": "diff_step"
// DIFF: "verdict": "PROVEN_TERMINATING_IF_DEFINED"
//
// Control: b falls by 2, the sum is not conserved and the stall is reached (n = 3). The
// candidate is made and dropped; the cycle is found as before.
// RUN: %termreport %s --function=sum_broken | FileCheck %s --check-prefix=BROKEN
// BROKEN: "function": "sum_broken"
// BROKEN: "verdict": "REFUTED_NONTERMINATING"
//
// A limit, pinned: three variables, a + b + c == n + k. It terminates; the relations are of
// pairs, so there is no rank.
// RUN: %termreport %s --function=sum3_stall | FileCheck %s --check-prefix=THREE
// THREE: "function": "sum3_stall"
// THREE: "verdict": "UNKNOWN"

func.func @sum_stall(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^h(%c0, %n : i8, i8)
^h(%a: i8, %b: i8):
  %g = arith.cmpi slt, %a, %n : i8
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
func.func @sum_stall_unsigned(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^h(%c0, %n : i8, i8)
^h(%a: i8, %b: i8):
  %g = arith.cmpi ult, %a, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi ne, %b, %c0 : i8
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
func.func @diff_step(%n: i8, %m: i8) {
  %c0 = arith.constant 0 : i8
  %pos = arith.cmpi sgt, %m, %c0 : i8
  cf.cond_br %pos, ^pre, ^x
^pre:
  cf.br ^h(%c0, %m : i8, i8)
^h(%x: i8, %y: i8):
  %g = arith.cmpi slt, %x, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %d = arith.subi %y, %x : i8
  %x1 = arith.addi %x, %d overflow<nsw> : i8
  %y1 = arith.addi %y, %d : i8
  cf.br ^h(%x1, %y1 : i8, i8)
^x:
  return
}
func.func @sum_broken(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  cf.br ^h(%c0, %n : i8, i8)
^h(%a: i8, %b: i8):
  %g = arith.cmpi slt, %a, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi sgt, %b, %c0 : i8
  cf.cond_br %p, ^step, ^stall
^step:
  %a1 = arith.addi %a, %c1 : i8
  %b1 = arith.subi %b, %c2 : i8
  cf.br ^h(%a1, %b1 : i8, i8)
^stall:
  cf.br ^h(%a, %b : i8, i8)
^x:
  return
}
func.func @sum3_stall(%n: i8, %k: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %t = arith.addi %n, %k : i8
  cf.br ^h(%c0, %k, %n : i8, i8, i8)
^h(%a: i8, %b: i8, %c: i8):
  %g = arith.cmpi ult, %a, %t : i8
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi ne, %b, %c0 : i8
  cf.cond_br %p, ^stepb, ^tryc
^stepb:
  %a1 = arith.addi %a, %c1 : i8
  %b1 = arith.subi %b, %c1 : i8
  cf.br ^h(%a1, %b1, %c : i8, i8, i8)
^tryc:
  %q = arith.cmpi ne, %c, %c0 : i8
  cf.cond_br %q, ^stepc, ^stall
^stepc:
  %a2 = arith.addi %a, %c1 : i8
  %c3 = arith.subi %c, %c1 : i8
  cf.br ^h(%a2, %b, %c3 : i8, i8, i8)
^stall:
  cf.br ^h(%a, %b, %c : i8, i8, i8)
^x:
  return
}
