// Calls to functions the C file defines (benchmarks/cook_wdk/convert.py --calls=inline):
// the body is put in place of the call, and a call that ends the run (abort, exit,
// __assert_fail, and reach_error() which only calls one) is main's return. The functions
// below are convert.py's output (--nondet=call --calls=inline, then mlir-opt --mem2reg)
// for three programs written for this test; without --calls=inline each is refused.
//
//   step_down:    int step(int x) { return x - 1; }
//                 int k = nondet(); while (k > 0) { k = step(k); }
//   assert_ends:  void reach_error() { __assert_fail(...); }
//                 void __VERIFIER_assert(int cond) { if (!cond) { reach_error(); abort(); } }
//                 int k = nondet(); int c = 0; while (1) { __VERIFIER_assert(c < k); c++; }
//   assert_holds: the same two functions, and
//                 int k = nondet(); int c = 0;
//                 while (1) { __VERIFIER_assert(c <= k); if (c < k) c++; }
//
// assert_ends leaves its loop through the failed assertion only: were that call not a
// return there would be no way out. assert_holds never fails its assertion from k >= 0 on,
// and is refuted by a run. The checker is the same as ever: it is given the inlined program.
// RUN: %termreport %s --function=wdk_step_down | FileCheck %s --check-prefix=STEP
// RUN: %termreport %s --function=wdk_assert_ends | FileCheck %s --check-prefix=ENDS
// RUN: %termreport %s --function=wdk_assert_holds | FileCheck %s --check-prefix=HOLDS

// STEP: "function": "wdk_step_down"
// STEP: "reason": "O0-O7 discharged"
// STEP: "verdict": "PROVEN_TERMINATING"

// ENDS: "function": "wdk_assert_ends"
// ENDS: "reason": "O0-O7 discharged"
// ENDS: "verdict": "PROVEN_TERMINATING"

// HOLDS: "function": "wdk_assert_holds"
// HOLDS: "reason": "exact replay repeats a complete configuration
// HOLDS: "verdict": "REFUTED_NONTERMINATING"

module {
  func.func @wdk_step_down(%arg0: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    cf.br ^bb1(%arg0 : i32)
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb2
    %1 = arith.cmpi sgt, %0, %c0_i32 : i32
    cf.cond_br %1, ^bb2, ^bb3
  ^bb2:  // pred: ^bb1
    %2 = arith.subi %0, %c1_i32 : i32
    cf.br ^bb1(%2 : i32)
  ^bb3:  // pred: ^bb1
    return
  }
  func.func @wdk_assert_ends(%arg0: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    cf.br ^bb1(%c0_i32 : i32)
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb3
    %1 = arith.cmpi slt, %0, %arg0 : i32
    %2 = arith.extui %1 : i1 to i32
    %3 = arith.cmpi ne, %2, %c0_i32 : i32
    cf.cond_br %3, ^bb3, ^bb2
  ^bb2:  // pred: ^bb1
    return
  ^bb3:  // pred: ^bb1
    %4 = arith.addi %0, %c1_i32 : i32
    cf.br ^bb1(%4 : i32)
  }
  func.func @wdk_assert_holds(%arg0: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    cf.br ^bb1(%c0_i32 : i32)
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb5
    %1 = arith.cmpi sle, %0, %arg0 : i32
    %2 = arith.extui %1 : i1 to i32
    %3 = arith.cmpi ne, %2, %c0_i32 : i32
    cf.cond_br %3, ^bb3, ^bb2
  ^bb2:  // pred: ^bb1
    return
  ^bb3:  // pred: ^bb1
    %4 = arith.cmpi slt, %0, %arg0 : i32
    cf.cond_br %4, ^bb4, ^bb5(%0 : i32)
  ^bb4:  // pred: ^bb3
    %5 = arith.addi %0, %c1_i32 : i32
    cf.br ^bb5(%5 : i32)
  ^bb5(%6: i32):  // 2 preds: ^bb3, ^bb4
    cf.br ^bb1(%6 : i32)
  }
}
