// The equality of a state with its one definition, among the relations that the termination
// certificate's proposer makes (TerminationProposers.cpp, the fourth relation; CutPaths.h,
// onceAssignedDefinitions). A value computed in the outer loop's body and used by the inner
// loop as its step is held in a state that no loop carries. The proposer's signs, bounds and
// orderings are of loop-carried variables and its equalities are to values that read no
// state, so nothing was said of such a state, and the inner loop had no rank: its counter
// moves by a step of unknown sign. The equality s == i + 1 holds at the inner loop's cut
// (the outer counter stands still there), and with i >= 0, kept as before, the step is
// positive. It is a candidate like the others: kept only where the solver shows it on every
// path into a cut, and the certificate made of it is checked again by itself.
//
// The step is the outer counter plus one.
// RUN: %termreport %s --function=step_next | FileCheck %s --check-prefix=NEXT
// NEXT: "function": "step_next"
// NEXT: "failure": "",
// NEXT: "verdict": "PROVEN_TERMINATING_IF_DEFINED"
//
// The step is what is left of the outer bound, positive by the outer guard.
// RUN: %termreport %s --function=step_left | FileCheck %s --check-prefix=LEFT
// LEFT: "function": "step_left"
// LEFT: "verdict": "PROVEN_TERMINATING_IF_DEFINED"
//
// The step has no overflow flag: (i & 3) + 1 is positive whatever i is.
// RUN: %termreport %s --function=step_masked | FileCheck %s --check-prefix=MASKED
// MASKED: "function": "step_masked"
// MASKED: "verdict": "PROVEN_TERMINATING_IF_DEFINED"
//
// The inner loop counts down by the step: every run returns.
// RUN: %termreport %s --function=step_down | FileCheck %s --check-prefix=DOWN
// DOWN: "function": "step_down"
// DOWN: "verdict": "PROVEN_TERMINATING"{{$}}
//
// Three loops, the step of the innermost computed in the body of the outermost: the equality
// is kept at the two cuts inside.
// RUN: %termreport %s --function=step_two_levels | FileCheck %s --check-prefix=LEVELS
// LEVELS: "function": "step_two_levels"
// LEVELS: "verdict": "PROVEN_TERMINATING_IF_DEFINED"
//
// No equality for a state that no guard and no step of a loop reads. Here %t is read by a
// store inside the inner loop, and by nothing else: it bounds no loop. The
// invariants kept are the ones kept before this relation was made.
// RUN: %termreport %s --function=unread --index-bit-width=64 | FileCheck %s --check-prefix=UNREAD
// UNREAD: "function": "unread"
// UNREAD: "invariants_kept": 54,
// UNREAD: "verdict": "PROVEN_TERMINATING"{{$}}
//
// The equality does not order a counter against such a state, and the fifth relation does:
// the orderings of a loop-carried variable and a state of the fourth relation that a guard or
// a step relates to it. The inner counter starts at %d = 2 * i and steps by j - d + 1,
// positive only because j >= d. (Before the fifth relation this was UNKNOWN, "no rank for the
// SCC at L3": the equality d == 2 * i was kept and did not say so.)
// RUN: %termreport %s --function=start_scaled | FileCheck %s --check-prefix=SCALED
// SCALED: "function": "start_scaled"
// SCALED: "failure": "",
// SCALED: "verdict": "PROVEN_TERMINATING_IF_DEFINED"

func.func @step_next(%n: i8, %m: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^o(%c0 : i8)
^o(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^pre, ^x
^pre:
  %s = arith.addi %i, %c1 overflow<nsw> : i8
  cf.br ^in(%c0 : i8)
^in(%j: i8):
  %h = arith.cmpi slt, %j, %m : i8
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %s overflow<nsw> : i8
  cf.br ^in(%u : i8)
^l:
  %v = arith.addi %i, %c1 : i8
  cf.br ^o(%v : i8)
^x:
  return
}

func.func @step_left(%n: i8, %m: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^o(%c0 : i8)
^o(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^pre, ^x
^pre:
  %s = arith.subi %n, %i overflow<nsw> : i8
  cf.br ^in(%c0 : i8)
^in(%j: i8):
  %h = arith.cmpi slt, %j, %m : i8
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %s overflow<nsw> : i8
  cf.br ^in(%u : i8)
^l:
  %v = arith.addi %i, %c1 : i8
  cf.br ^o(%v : i8)
^x:
  return
}

func.func @step_masked(%n: i8, %m: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c3 = arith.constant 3 : i8
  cf.br ^o(%c0 : i8)
^o(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^pre, ^x
^pre:
  %k = arith.andi %i, %c3 : i8
  %s = arith.addi %k, %c1 : i8
  cf.br ^in(%c0 : i8)
^in(%j: i8):
  %h = arith.cmpi slt, %j, %m : i8
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %s overflow<nsw> : i8
  cf.br ^in(%u : i8)
^l:
  %v = arith.addi %i, %c1 : i8
  cf.br ^o(%v : i8)
^x:
  return
}

func.func @step_down(%n: i8, %m: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^o(%c0 : i8)
^o(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^pre, ^x
^pre:
  %s = arith.addi %i, %c1 overflow<nsw> : i8
  cf.br ^in(%m : i8)
^in(%j: i8):
  %h = arith.cmpi sgt, %j, %c0 : i8
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.subi %j, %s overflow<nsw> : i8
  cf.br ^in(%u : i8)
^l:
  %v = arith.addi %i, %c1 : i8
  cf.br ^o(%v : i8)
^x:
  return
}

func.func @step_two_levels(%n: i8, %m: i8, %p: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  cf.br ^a(%c0 : i8)
^a(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^ap, ^x
^ap:
  %s = arith.addi %i, %c1 overflow<nsw> : i8
  cf.br ^bh(%c0 : i8)
^bh(%j: i8):
  %h = arith.cmpi slt, %j, %m : i8
  cf.cond_br %h, ^bp, ^al
^bp:
  cf.br ^ch(%c0 : i8)
^ch(%k: i8):
  %f = arith.cmpi slt, %k, %p : i8
  cf.cond_br %f, ^cb, ^bl
^cb:
  %u = arith.addi %k, %s overflow<nsw> : i8
  cf.br ^ch(%u : i8)
^bl:
  %v = arith.addi %j, %c1 : i8
  cf.br ^bh(%v : i8)
^al:
  %w = arith.addi %i, %c1 : i8
  cf.br ^a(%w : i8)
^x:
  return
}

func.func @unread(%n: i8, %m: i8, %a: memref<1xi8>) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %z = arith.constant 0 : index
  cf.br ^o(%c0 : i8)
^o(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^pre, ^x
^pre:
  %t = arith.addi %i, %c1 overflow<nsw> : i8
  cf.br ^in(%c0 : i8)
^in(%j: i8):
  %h = arith.cmpi slt, %j, %m : i8
  cf.cond_br %h, ^b, ^l
^b:
  memref.store %t, %a[%z] : memref<1xi8>
  %u = arith.addi %j, %c1 : i8
  cf.br ^in(%u : i8)
^l:
  %v = arith.addi %i, %c1 : i8
  cf.br ^o(%v : i8)
^x:
  return
}

func.func @start_scaled(%n: i8, %m: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  cf.br ^o(%c0 : i8)
^o(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^pre, ^x
^pre:
  %d = arith.muli %i, %c2 overflow<nsw> : i8
  cf.br ^in(%d : i8)
^in(%j: i8):
  %h = arith.cmpi slt, %j, %m : i8
  cf.cond_br %h, ^b, ^l
^b:
  %e = arith.subi %j, %d overflow<nsw> : i8
  %s = arith.addi %e, %c1 overflow<nsw> : i8
  %u = arith.addi %j, %s overflow<nsw> : i8
  cf.br ^in(%u : i8)
^l:
  %v = arith.addi %i, %c1 : i8
  cf.br ^o(%v : i8)
^x:
  return
}
