// T6, ranks that are piecewise (TerminationProposers.cpp, piecewiseRanks; --piecewise-ranks,
// off by default): a variable, its negation, its absolute value, the minimum, the maximum
// and the distance of two, and a constant, each put to the same questions as every other
// candidate and, in a certificate, to the same checker. The functions below are
// convert.py's output (--nondet=call --pure-input=__VERIFIER_nondet_*
// --signed-overflow=stop, then mlir-opt --mem2reg) for two programs written for this test.
//
//   to_zero_from_both_sides: x = nondet; while (x != 0) { if (x > 0) x--; else x++; }
//                            |x| goes down; no linear rank does on both branches.
//   never_entered:           while (0) { }
//                            nothing varies, and a constant is a rank where no path of
//                            the loop can be taken.
//
// Without the option both are UNKNOWN, as before it.
// RUN: %termreport %s --function=wdk_to_zero_from_both_sides | FileCheck %s --check-prefix=ZERO-OFF
// RUN: %termreport %s --function=wdk_to_zero_from_both_sides --piecewise-ranks | FileCheck %s --check-prefix=ZERO
// RUN: %termreport %s --function=wdk_never_entered | FileCheck %s --check-prefix=NEVER-OFF
// RUN: %termreport %s --function=wdk_never_entered --piecewise-ranks | FileCheck %s --check-prefix=NEVER

// ZERO-OFF: "reason": "no rank for the SCC at L1"
// ZERO-OFF: "verdict": "UNKNOWN"

// ZERO: "origin": "T6 piecewise, an absolute value"
// ZERO: "function": "wdk_to_zero_from_both_sides"
// ZERO: "reason": "O0-O7 discharged"
// ZERO: "verdict": "PROVEN_TERMINATING"

// NEVER-OFF: "reason": "no rank for the SCC at L1"
// NEVER-OFF: "verdict": "UNKNOWN"

// NEVER: "origin": "T6 piecewise, a constant"
// NEVER: "function": "wdk_never_entered"
// NEVER: "reason": "O0-O7 discharged"
// NEVER: "verdict": "PROVEN_TERMINATING"

// to_zero_from_both_sides.c: made by convert.py --nondet=call --pure-input=__VERIFIER_nondet_* --signed-overflow=stop, then mlir-opt --mem2reg
  func.func @wdk_to_zero_from_both_sides(%arg0: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    cf.br ^bb1(%arg0 : i32)
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb7
    %1 = arith.cmpi ne, %0, %c0_i32 : i32
    cf.cond_br %1, ^bb2, ^bb8
  ^bb2:  // pred: ^bb1
    %2 = arith.cmpi sgt, %0, %c0_i32 : i32
    cf.cond_br %2, ^bb3, ^bb5
  ^bb3:  // pred: ^bb2
    %3 = arith.subi %0, %c1_i32 : i32
    %4 = arith.xori %0, %c1_i32 : i32
    %5 = arith.xori %0, %3 : i32
    %6 = arith.andi %4, %5 : i32
    %7 = arith.cmpi slt, %6, %c0_i32 : i32
    cf.cond_br %7, ^bb9, ^bb4
  ^bb4:  // pred: ^bb3
    cf.br ^bb7(%3 : i32)
  ^bb5:  // pred: ^bb2
    %8 = arith.addi %0, %c1_i32 : i32
    %9 = arith.xori %0, %8 : i32
    %10 = arith.xori %c1_i32, %8 : i32
    %11 = arith.andi %9, %10 : i32
    %12 = arith.cmpi slt, %11, %c0_i32 : i32
    cf.cond_br %12, ^bb9, ^bb6
  ^bb6:  // pred: ^bb5
    cf.br ^bb7(%8 : i32)
  ^bb7(%13: i32):  // 2 preds: ^bb4, ^bb6
    cf.br ^bb1(%13 : i32)
  ^bb8:  // pred: ^bb1
    return
  ^bb9:  // 2 preds: ^bb3, ^bb5
    return
  }


// never_entered.c: made by convert.py --nondet=call --pure-input=__VERIFIER_nondet_* --signed-overflow=stop, then mlir-opt --mem2reg
  func.func @wdk_never_entered() {
    %false = arith.constant false
    cf.br ^bb1
  ^bb1:  // 2 preds: ^bb0, ^bb2
    cf.cond_br %false, ^bb2, ^bb3
  ^bb2:  // pred: ^bb1
    cf.br ^bb1
  ^bb3:  // pred: ^bb1
    return
  }


