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
// Three variables, a + b + c == n + k. The relations of pairs give no rank (UNKNOWN at
// c47c787); relation 6 at k = 3 makes x + y + z == v for three variables that one
// block carries, v also the closed value of a state that no loop carries (%t = n + k).
// RUN: %termreport %s --function=sum3_stall | FileCheck %s --check-prefix=THREE
// THREE: "function": "sum3_stall"
// THREE: "verdict": "PROVEN_TERMINATING"{{$}}
// With the pairs alone (k = 2) and no invariant CEGIS, it stays UNKNOWN.
// RUN: env GG_TERM_LINEAR_MAX_ARITY=2 GG_TERM_INV_CEGIS=0 %termreport %s --function=sum3_stall | FileCheck %s --check-prefix=THREE-PAIRS
// THREE-PAIRS: "verdict": "UNKNOWN"
// With the pairs alone and the invariant CEGIS (on by default; term_invariant_cegis.mlir), the
// solver's equality closes the stall and the certificate is checked as any other.
// RUN: env GG_TERM_LINEAR_MAX_ARITY=2 %termreport %s --function=sum3_stall | FileCheck %s --check-prefix=THREE-PAIRS-CEGIS
// THREE-PAIRS-CEGIS: "failure": "",
// THREE-PAIRS-CEGIS: "verdict": "PROVEN_TERMINATING"{{$}}
//
// The seventh relation: bounds on the sum and on the difference of the same pairs, x + y <= v,
// x + y >= v, y - x <= v and x - y <= v, of the integers the variables stand for (both sides
// extended by two bits, so nothing wraps), read as signed or as unsigned as the path
// conditions compare the pair, and made only for two variables that one block carries.
//
// a + b >= n and no equality: b falls only at an odd a. The stall (b <= 0) is dead under it.
// RUN: %termreport %s --function=sum_lower_stall | FileCheck %s --check-prefix=LOWER
// LOWER: "function": "sum_lower_stall"
// LOWER: "failure": "",
// LOWER: "verdict": "PROVEN_TERMINATING"{{$}}
//
// a + b <= n: a falls from n, b rises only at an odd a. The stall (b >= n) is dead under it.
// RUN: %termreport %s --function=sum_upper_stall | FileCheck %s --check-prefix=UPPER
// UPPER: "function": "sum_upper_stall"
// UPPER: "verdict": "PROVEN_TERMINATING"{{$}}
//
// The inner loop is reset to j = i + 1 with a budget r = n - i, one more than it needs:
// j + r == n + 1 is no candidate (n + 1 is no parameter), j + r >= n is, and it holds at the
// reset only because 0 <= i < n there.
// RUN: %termreport %s --function=nest_reset_budget | FileCheck %s --check-prefix=RESET
// RESET: "function": "nest_reset_budget"
// RESET: "verdict": "PROVEN_TERMINATING"{{$}}
//
// Control, signedness: the guard is unsigned and the stall's test signed. At n = 200 the
// budget is -56 and the loop stalls at once. Both readings of the bound are made, neither is
// kept in a proof, and the cycle is found.
// RUN: %termreport %s --function=sum_lower_wrap | FileCheck %s --check-prefix=WRAP
// WRAP: "function": "sum_lower_wrap"
// WRAP: "verdict": "REFUTED_NONTERMINATING"
//
// Control: b falls by 3, the bound is not kept, and the stall is reached (n = 6).
// RUN: %termreport %s --function=sum_lower_broken | FileCheck %s --check-prefix=LOWBROKEN
// LOWBROKEN: "function": "sum_lower_broken"
// LOWBROKEN: "verdict": "REFUTED_NONTERMINATING"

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
func.func @sum_lower_stall(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c3 = arith.constant 3 : i8
  cf.br ^h(%c0, %n : i8, i8)
^h(%a: i8, %b: i8):
  %g = arith.cmpi slt, %a, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi sgt, %b, %c0 : i8
  cf.cond_br %p, ^go, ^stall
^go:
  %a1 = arith.addi %a, %c1 : i8
  %low = arith.andi %a, %c1 : i8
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

func.func @sum_upper_stall(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c3 = arith.constant 3 : i8
  cf.br ^h(%n, %c0 : i8, i8)
^h(%a: i8, %b: i8):
  %g = arith.cmpi sgt, %a, %c0 : i8
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi slt, %b, %n : i8
  cf.cond_br %p, ^go, ^stall
^go:
  %a1 = arith.subi %a, %c1 : i8
  %low = arith.andi %a, %c1 : i8
  %odd = arith.cmpi ne, %low, %c0 : i8
  cf.cond_br %odd, ^move, ^keep
^move:
  %b1 = arith.addi %b, %c1 : i8
  cf.br ^h(%a1, %b1 : i8, i8)
^keep:
  cf.br ^h(%a1, %b : i8, i8)
^stall:
  cf.br ^h(%a, %b : i8, i8)
^x:
  return
}

func.func @sum_lower_wrap(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c3 = arith.constant 3 : i8
  cf.br ^h(%c0, %n : i8, i8)
^h(%a: i8, %b: i8):
  %g = arith.cmpi ult, %a, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi sgt, %b, %c0 : i8
  cf.cond_br %p, ^go, ^stall
^go:
  %a1 = arith.addi %a, %c1 : i8
  %low = arith.andi %a, %c1 : i8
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

func.func @sum_lower_broken(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c3 = arith.constant 3 : i8
  cf.br ^h(%c0, %n : i8, i8)
^h(%a: i8, %b: i8):
  %g = arith.cmpi slt, %a, %n : i8
  cf.cond_br %g, ^body, ^x
^body:
  %p = arith.cmpi sgt, %b, %c0 : i8
  cf.cond_br %p, ^go, ^stall
^go:
  %a1 = arith.addi %a, %c1 : i8
  %low = arith.andi %a, %c1 : i8
  %odd = arith.cmpi ne, %low, %c0 : i8
  cf.cond_br %odd, ^move, ^keep
^move:
  %b1 = arith.subi %b, %c3 : i8
  cf.br ^h(%a1, %b1 : i8, i8)
^keep:
  cf.br ^h(%a1, %b : i8, i8)
^stall:
  cf.br ^h(%a, %b : i8, i8)
^x:
  return
}

func.func @nest_reset_budget(%n: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^o(%c0 : i8)
^o(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^pre, ^x
^pre:
  %j0 = arith.addi %i, %c1 : i8
  %r0 = arith.subi %n, %i : i8
  cf.br ^in(%j0, %r0 : i8, i8)
^in(%j: i8, %r: i8):
  %h = arith.cmpi slt, %j, %n : i8
  cf.cond_br %h, ^b, ^l
^b:
  %p = arith.cmpi sgt, %r, %c0 : i8
  cf.cond_br %p, ^go, ^stall
^go:
  %j1 = arith.addi %j, %c1 : i8
  %r1 = arith.subi %r, %c1 : i8
  cf.br ^in(%j1, %r1 : i8, i8)
^stall:
  cf.br ^in(%j, %r : i8, i8)
^l:
  %v = arith.addi %i, %c1 : i8
  cf.br ^o(%v : i8)
^x:
  return
}
