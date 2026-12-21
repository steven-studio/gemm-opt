// The linear rank by Farkas' lemma (TerminationProposers.cpp, farkasRank), with coefficients
// beyond [-4, 4], the bound that the rank searches had. Each loop has two paths, A: (x - 1,
// y + u) while y < d, and B: (x + 1, y - d) otherwise, with d = u + 2, under x >= 0 && y >= 0.
// A linear rank a x + b y needs a - u b >= 1 and d b - a >= 1, so b >= 1 and a = (u + 1) b:
// the least is (u + 1) x + y, coefficient 8 for u = 7, 10 for u = 9, 100 for u = 99. Every
// coefficient vector that is a rank is a multiple of that one, and the search divides by the
// gcd, so the rank's coefficients are fixed: (u + 1, 1). Each path raises x or y, so no
// counter or order of counters descends (no rank of T1, T2, or T4 over them).
//
// With the model-driven search off (--max-cegis-rounds=0), the rank is the Farkas search's,
// in the form 1 + (u + 1) x + y (the constant is the one the relaxation leaves, rounded up).
// RUN: %termreport %s --function=farkas_8x --max-cegis-rounds=0 | FileCheck %s --check-prefix=EIGHT
// EIGHT:     "origin": "T3 linear, Farkas"
// EIGHT:     "rank": [
// EIGHT:     "value": "{{[0-9]+}}"
// EIGHT-NOT: "value":
// EIGHT:     "value": "8"
// EIGHT-NOT: "value":
// EIGHT:     "value": "1"
// EIGHT-NOT: "value":
// EIGHT:     "strict":
// EIGHT:     "verdict": "PROVEN_TERMINATING"{{$}}
// RUN: %termreport %s --function=farkas_10x --max-cegis-rounds=0 | FileCheck %s --check-prefix=TEN
// TEN:     "origin": "T3 linear, Farkas"
// TEN:     "rank": [
// TEN:     "value": "{{[0-9]+}}"
// TEN-NOT: "value":
// TEN:     "value": "10"
// TEN-NOT: "value":
// TEN:     "value": "1"
// TEN-NOT: "value":
// TEN:     "strict":
// TEN:     "verdict": "PROVEN_TERMINATING"{{$}}
// At 16 bits (at 32 the solver's bit-vector checks of the same rank did not finish within
// their limits: UNKNOWN, measured, and not written here as a test).
// RUN: %termreport %s --function=farkas_100x_i16 --max-cegis-rounds=0 | FileCheck %s --check-prefix=HUNDRED
// HUNDRED:     "origin": "T3 linear, Farkas"
// HUNDRED:     "rank": [
// HUNDRED:     "value": "{{[0-9]+}}"
// HUNDRED-NOT: "value":
// HUNDRED:     "value": "100"
// HUNDRED-NOT: "value":
// HUNDRED:     "value": "1"
// HUNDRED-NOT: "value":
// HUNDRED:     "strict":
// HUNDRED:     "verdict": "PROVEN_TERMINATING"{{$}}
//
// With the Farkas search off as well, no rank.
// RUN: %termreport %s --function=farkas_8x --max-cegis-rounds=0 --farkas-ranks=false | FileCheck %s --check-prefix=NONE
// RUN: %termreport %s --function=farkas_100x_i16 --max-cegis-rounds=0 --farkas-ranks=false | FileCheck %s --check-prefix=NONE
// NONE: "reason": "no rank for the SCC at L{{[0-9]+}}"
// NONE: "verdict": "UNKNOWN"
//
// As the tool runs (the CEGIS search first, its coefficients no longer bounded): proved.
// RUN: %termreport %s --function=farkas_8x | FileCheck %s --check-prefix=PROVEN
// RUN: %termreport %s --function=farkas_10x | FileCheck %s --check-prefix=PROVEN
// PROVEN: "verdict": "PROVEN_TERMINATING"{{$}}

func.func @farkas_8x(%x0: i8, %y0: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %up = arith.constant 7 : i8
  %down = arith.constant 9 : i8
  cf.br ^h(%x0, %y0 : i8, i8)
^h(%x: i8, %y: i8):
  %gx = arith.cmpi sge, %x, %c0 : i8
  %gy = arith.cmpi sge, %y, %c0 : i8
  %g = arith.andi %gx, %gy : i1
  cf.cond_br %g, ^body, ^exit
^body:
  %low = arith.cmpi slt, %y, %down : i8
  cf.cond_br %low, ^a, ^b
^a:
  %xa = arith.subi %x, %c1 : i8
  %ya = arith.addi %y, %up : i8
  cf.br ^h(%xa, %ya : i8, i8)
^b:
  %xb = arith.addi %x, %c1 : i8
  %yb = arith.subi %y, %down : i8
  cf.br ^h(%xb, %yb : i8, i8)
^exit:
  return
}

func.func @farkas_10x(%x0: i8, %y0: i8) {
  %c0 = arith.constant 0 : i8
  %c1 = arith.constant 1 : i8
  %up = arith.constant 9 : i8
  %down = arith.constant 11 : i8
  cf.br ^h(%x0, %y0 : i8, i8)
^h(%x: i8, %y: i8):
  %gx = arith.cmpi sge, %x, %c0 : i8
  %gy = arith.cmpi sge, %y, %c0 : i8
  %g = arith.andi %gx, %gy : i1
  cf.cond_br %g, ^body, ^exit
^body:
  %low = arith.cmpi slt, %y, %down : i8
  cf.cond_br %low, ^a, ^b
^a:
  %xa = arith.subi %x, %c1 : i8
  %ya = arith.addi %y, %up : i8
  cf.br ^h(%xa, %ya : i8, i8)
^b:
  %xb = arith.addi %x, %c1 : i8
  %yb = arith.subi %y, %down : i8
  cf.br ^h(%xb, %yb : i8, i8)
^exit:
  return
}


func.func @farkas_100x_i16(%x0: i16, %y0: i16) {
  %c0 = arith.constant 0 : i16
  %c1 = arith.constant 1 : i16
  %up = arith.constant 99 : i16
  %down = arith.constant 101 : i16
  cf.br ^h(%x0, %y0 : i16, i16)
^h(%x: i16, %y: i16):
  %gx = arith.cmpi sge, %x, %c0 : i16
  %gy = arith.cmpi sge, %y, %c0 : i16
  %g = arith.andi %gx, %gy : i1
  cf.cond_br %g, ^body, ^exit
^body:
  %low = arith.cmpi slt, %y, %down : i16
  cf.cond_br %low, ^a, ^b
^a:
  %xa = arith.subi %x, %c1 : i16
  %ya = arith.addi %y, %up : i16
  cf.br ^h(%xa, %ya : i16, i16)
^b:
  %xb = arith.addi %x, %c1 : i16
  %yb = arith.subi %y, %down : i16
  cf.br ^h(%xb, %yb : i16, i16)
^exit:
  return
}
