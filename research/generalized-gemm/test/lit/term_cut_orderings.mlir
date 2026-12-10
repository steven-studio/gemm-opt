// The orderings among the proposer's invariant candidates, made for each cut by itself
// (TerminationProposers.cpp, cutOrderings): between the loop-carried variables that belong to
// the cut and the parameters. A variable belongs to a cut where it is live (something reads it
// after the cut) or where it is a variable of the nest the cut stands in. Before, one list was
// made for all cuts from the first eight loop-carried variables of the function, under the
// limit of all candidates: a function of four nests of two has eight such variables and a
// fifth nest got no ordering, and the limit cut the orderings before that. They are
// candidates like the others: kept only where the solver shows them on every path into a cut,
// and the certificate made of them is checked again by itself.
//
// One nest whose inner loop starts at the outer counter and whose exit gives the outer counter
// the inner one plus one. At the inner loop's cut nothing reads the outer counter again, and
// the outer loop's rank needs the inner counter at or above it: the nest's variables belong
// to the cut though they are not live there.
// RUN: %termreport %s --function=jump | FileCheck %s --check-prefix=JUMP
// JUMP: "function": "jump"
// JUMP: "failure": "",
// JUMP: "verdict": "PROVEN_TERMINATING_IF_DEFINED"
//
// Five such nests, one after another: ten loop-carried variables. Each cut gets the orderings
// of its own nest's two.
// RUN: %termreport %s --function=jump_x5 | FileCheck %s --check-prefix=FIVE
// FIVE: "function": "jump_x5"
// FIVE: "failure": "",
// FIVE: "verdict": "PROVEN_TERMINATING_IF_DEFINED"

func.func @jump(%n: i8, %m: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  cf.br ^o(%c0 : i8)
^o(%i: i8):
  %g = arith.cmpi slt, %i, %n : i8
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%i : i8)
^in(%j: i8):
  %h = arith.cmpi slt, %j, %m : i8
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %c1 : i8
  cf.br ^in(%u : i8)
^l:
  %v = arith.addi %j, %c1 overflow<nsw> : i8
  cf.br ^o(%v : i8)
^x:
  return
}

func.func @jump_x5(%n: i8, %m: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %c2 = arith.constant 2 : i8
  %c3 = arith.constant 3 : i8
  cf.br ^o0(%c0 : i8)
^o0(%i0: i8):
  %g0 = arith.cmpi slt, %i0, %n : i8
  cf.cond_br %g0, ^p0, ^o1(%c0 : i8)
^p0:
  cf.br ^in0(%i0 : i8)
^in0(%j0: i8):
  %h0 = arith.cmpi slt, %j0, %m : i8
  cf.cond_br %h0, ^b0, ^l0
^b0:
  %u0 = arith.addi %j0, %c1 : i8
  cf.br ^in0(%u0 : i8)
^l0:
  %v0 = arith.addi %j0, %c1 overflow<nsw> : i8
  cf.br ^o0(%v0 : i8)
^o1(%i1: i8):
  %g1 = arith.cmpi slt, %i1, %n : i8
  cf.cond_br %g1, ^p1, ^o2(%c0 : i8)
^p1:
  cf.br ^in1(%i1 : i8)
^in1(%j1: i8):
  %h1 = arith.cmpi slt, %j1, %m : i8
  cf.cond_br %h1, ^b1, ^l1
^b1:
  %u1 = arith.addi %j1, %c1 : i8
  cf.br ^in1(%u1 : i8)
^l1:
  %v1 = arith.addi %j1, %c1 overflow<nsw> : i8
  cf.br ^o1(%v1 : i8)
^o2(%i2: i8):
  %g2 = arith.cmpi slt, %i2, %n : i8
  cf.cond_br %g2, ^p2, ^o3(%c0 : i8)
^p2:
  cf.br ^in2(%i2 : i8)
^in2(%j2: i8):
  %h2 = arith.cmpi slt, %j2, %m : i8
  cf.cond_br %h2, ^b2, ^l2
^b2:
  %u2 = arith.addi %j2, %c1 : i8
  cf.br ^in2(%u2 : i8)
^l2:
  %v2 = arith.addi %j2, %c1 overflow<nsw> : i8
  cf.br ^o2(%v2 : i8)
^o3(%i3: i8):
  %g3 = arith.cmpi slt, %i3, %n : i8
  cf.cond_br %g3, ^p3, ^o4(%c0 : i8)
^p3:
  cf.br ^in3(%i3 : i8)
^in3(%j3: i8):
  %h3 = arith.cmpi slt, %j3, %m : i8
  cf.cond_br %h3, ^b3, ^l3
^b3:
  %u3 = arith.addi %j3, %c1 : i8
  cf.br ^in3(%u3 : i8)
^l3:
  %v3 = arith.addi %j3, %c1 overflow<nsw> : i8
  cf.br ^o3(%v3 : i8)
^o4(%i4: i8):
  %g4 = arith.cmpi slt, %i4, %n : i8
  cf.cond_br %g4, ^p4, ^x
^p4:
  cf.br ^in4(%i4 : i8)
^in4(%j4: i8):
  %h4 = arith.cmpi slt, %j4, %m : i8
  cf.cond_br %h4, ^b4, ^l4
^b4:
  %u4 = arith.addi %j4, %c1 : i8
  cf.br ^in4(%u4 : i8)
^l4:
  %v4 = arith.addi %j4, %c1 overflow<nsw> : i8
  cf.br ^o4(%v4 : i8)
^x:
  return
}
