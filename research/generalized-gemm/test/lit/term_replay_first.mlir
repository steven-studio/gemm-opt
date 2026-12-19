// A run that comes back to a configuration within a few steps is refuted by the short
// replay before any search for a proof: no query is made of the solver but the one on
// the domain. With the replay after the search the verdict is the same and the search is
// made first. A loop with a rank is proven as before.
// RUN: %termreport %s --function=up_and_down | FileCheck %s --check-prefix=FIRST
// RUN: %termreport %s --function=up_and_down --replay-first=false | FileCheck %s --check-prefix=AFTER
// RUN: %termreport %s --function=up_and_down --log=- | FileCheck %s --check-prefix=LOG
// RUN: %termreport %s --function=count_up | FileCheck %s --check-prefix=PROVEN

// FIRST: "function": "up_and_down"
// FIRST: "queries": 0
// FIRST: "reason": "exact replay repeats a complete configuration
// FIRST: "verdict": "REFUTED_NONTERMINATING"

// AFTER: "function": "up_and_down"
// AFTER-NOT: "queries": 0,
// AFTER: "reason": "exact replay repeats a complete configuration
// AFTER: "verdict": "REFUTED_NONTERMINATING"

// LOG: stage="domain"
// LOG-NOT: stage="proposal"
// LOG: "verdict": "REFUTED_NONTERMINATING"

// PROVEN: "function": "count_up"
// PROVEN: "verdict": "PROVEN_TERMINATING"{{$}}

// i goes up to 10 and down to 0, for ever, from any i in [0, 10].
func.func @up_and_down(%start: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c10 = arith.constant 10 : i32
  cf.br ^head(%start, %c0 : i32, i32)
^head(%i: i32, %up: i32):
  %low = arith.cmpi sle, %c0, %i : i32
  %high = arith.cmpi sle, %i, %c10 : i32
  %in = arith.andi %low, %high : i1
  cf.cond_br %in, ^body, ^exit
^body:
  %top = arith.cmpi eq, %i, %c10 : i32
  %u1 = arith.select %top, %c0, %up : i32
  %bottom = arith.cmpi eq, %i, %c0 : i32
  %u2 = arith.select %bottom, %c1, %u1 : i32
  %rising = arith.cmpi eq, %u2, %c1 : i32
  %more = arith.addi %i, %c1 : i32
  %less = arith.subi %i, %c1 : i32
  %next = arith.select %rising, %more, %less : i32
  cf.br ^head(%next, %u2 : i32, i32)
^exit:
  return
}

func.func @count_up(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^head(%c0 : i32)
^head(%i: i32):
  %c = arith.cmpi slt, %i, %n : i32
  cf.cond_br %c, ^body, ^exit
^body:
  %next = arith.addi %i, %c1 : i32
  cf.br ^head(%next : i32)
^exit:
  return
}
