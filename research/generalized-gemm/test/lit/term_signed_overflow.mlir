// Signed overflow in a C program, two ways (benchmarks/cook_wdk/convert.py
// --signed-overflow): `wrap`, where the arithmetic wraps as -fwrapv says, and `stop`,
// where a run ends at the add, sub or mul that overflows, which C leaves undefined.
// The functions below are convert.py's output for two programs written for this test:
//
//   count_to: int k = nondet(); int c = 0; while (c <= k) { c++; }
//   square:   int k = nondet(); int t = 1; while (t * t - k <= 0) { t = t + 2; }
//
// With k = INT_MAX count_to never ends when c++ wraps, and is refuted; where the run ends
// at the overflow it is proven. The checker is the same in both: the difference is in the
// program it is given.
// RUN: %termreport %s --function=count_to_wrap | FileCheck %s --check-prefix=WRAP
// RUN: %termreport %s --function=count_to_stop | FileCheck %s --check-prefix=STOP
// RUN: %termreport %s --function=square_stop | FileCheck %s --check-prefix=SQUARE

// WRAP: "function": "count_to_wrap"
// WRAP: "reason": "N0-N4 discharged: a recurrent set
// WRAP-SAME: parameters 2147483647
// WRAP: "verdict": "REFUTED_NONTERMINATING"

// STOP: "function": "count_to_stop"
// STOP: "reason": "O0-O7 discharged"
// STOP: "verdict": "PROVEN_TERMINATING"

// SQUARE: "function": "square_stop"
// SQUARE: "reason": "O0-O7 discharged"
// SQUARE: "verdict": "PROVEN_TERMINATING"

module {
  func.func @count_to_wrap(%arg0: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    cf.br ^bb1(%c0_i32 : i32)
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb2
    %1 = arith.cmpi sle, %0, %arg0 : i32
    cf.cond_br %1, ^bb2, ^bb3
  ^bb2:  // pred: ^bb1
    %2 = arith.addi %0, %c1_i32 : i32
    cf.br ^bb1(%2 : i32)
  ^bb3:  // pred: ^bb1
    return
  }

  func.func @count_to_stop(%arg0: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    cf.br ^bb1(%c0_i32 : i32)
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb3
    %1 = arith.cmpi sle, %0, %arg0 : i32
    cf.cond_br %1, ^bb2, ^bb4
  ^bb2:  // pred: ^bb1
    %2 = arith.addi %0, %c1_i32 : i32
    %3 = arith.xori %0, %2 : i32
    %4 = arith.xori %c1_i32, %2 : i32
    %5 = arith.andi %3, %4 : i32
    %6 = arith.cmpi slt, %5, %c0_i32 : i32
    cf.cond_br %6, ^bb5, ^bb3
  ^bb3:  // pred: ^bb2
    cf.br ^bb1(%2 : i32)
  ^bb4:  // pred: ^bb1
    return
  ^bb5:  // pred: ^bb2
    return
  }

  func.func @square_stop(%arg0: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %c2_i32 = arith.constant 2 : i32
    cf.br ^bb1(%c1_i32 : i32)
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb5
    %1 = arith.muli %0, %0 : i32
    %2 = arith.extsi %0 : i32 to i64
    %3 = arith.extsi %0 : i32 to i64
    %4 = arith.muli %2, %3 : i64
    %5 = arith.extsi %1 : i32 to i64
    %6 = arith.cmpi ne, %4, %5 : i64
    cf.cond_br %6, ^bb7, ^bb2
  ^bb2:  // pred: ^bb1
    %7 = arith.subi %1, %arg0 : i32
    %8 = arith.xori %1, %arg0 : i32
    %9 = arith.xori %1, %7 : i32
    %10 = arith.andi %8, %9 : i32
    %11 = arith.cmpi slt, %10, %c0_i32 : i32
    cf.cond_br %11, ^bb7, ^bb3
  ^bb3:  // pred: ^bb2
    %12 = arith.cmpi sle, %7, %c0_i32 : i32
    cf.cond_br %12, ^bb4, ^bb6
  ^bb4:  // pred: ^bb3
    %13 = arith.addi %0, %c2_i32 : i32
    %14 = arith.xori %0, %13 : i32
    %15 = arith.xori %c2_i32, %13 : i32
    %16 = arith.andi %14, %15 : i32
    %17 = arith.cmpi slt, %16, %c0_i32 : i32
    cf.cond_br %17, ^bb7, ^bb5
  ^bb5:  // pred: ^bb4
    cf.br ^bb1(%13 : i32)
  ^bb6:  // pred: ^bb3
    return
  ^bb7:  // 3 preds: ^bb1, ^bb2, ^bb4
    return
  }
}
