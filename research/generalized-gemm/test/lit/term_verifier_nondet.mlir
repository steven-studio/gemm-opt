// __VERIFIER_nondet_X() in a loop as a pure input (benchmarks/cook_wdk/convert.py
// --pure-input='__VERIFIER_nondet_*'): any value at each call and nothing else, which is
// what the rules of SV-COMP say of these functions. The functions below are convert.py's
// output (--nondet=call --pure-input=__VERIFIER_nondet_*, then mlir-opt --mem2reg) for
// two programs written for this test; without the option the call in the loop is an
// external call and the answer is UNKNOWN.
//
//   count_down_any_step: x = nondet; while (x > 0) { d = nondet; if (d <= 0) d = 1;
//                                                    if (d > x) d = x; x = x - d; }
//   may_stay:            x = nondet; while (x > 0) { if (nondet > 0) x = x - 1; }
//
// The checker is the same as ever, and so is what it asks of a pure input.
// RUN: %termreport %s --function=wdk_count_down_any_step | FileCheck %s --check-prefix=DOWN
// RUN: %termreport %s --function=wdk_may_stay | FileCheck %s --check-prefix=STAY

// DOWN: "function": "wdk_count_down_any_step"
// DOWN: "reason": "O0-O7 discharged"
// DOWN: "verdict": "PROVEN_TERMINATING"

// STAY: "function": "wdk_may_stay"
// STAY: "reason": "exact replay repeats a complete configuration
// STAY: "verdict": "REFUTED_NONTERMINATING"

// count_down_any_step.c: made by convert.py --nondet=call --pure-input=__VERIFIER_nondet_*, then mlir-opt --mem2reg
  func.func private @input___VERIFIER_nondet_int_i32() -> i32 attributes {gg.pure_input}
  func.func @wdk_count_down_any_step(%arg0: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    cf.br ^bb1(%arg0 : i32)
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb6
    %1 = arith.cmpi sgt, %0, %c0_i32 : i32
    cf.cond_br %1, ^bb2, ^bb7
  ^bb2:  // pred: ^bb1
    %2 = call @input___VERIFIER_nondet_int_i32() : () -> i32
    %3 = arith.cmpi sle, %2, %c0_i32 : i32
    cf.cond_br %3, ^bb3, ^bb4(%2 : i32)
  ^bb3:  // pred: ^bb2
    cf.br ^bb4(%c1_i32 : i32)
  ^bb4(%4: i32):  // 2 preds: ^bb2, ^bb3
    %5 = arith.cmpi sgt, %4, %0 : i32
    cf.cond_br %5, ^bb5, ^bb6(%4 : i32)
  ^bb5:  // pred: ^bb4
    cf.br ^bb6(%0 : i32)
  ^bb6(%6: i32):  // 2 preds: ^bb4, ^bb5
    %7 = arith.subi %0, %6 : i32
    cf.br ^bb1(%7 : i32)
  ^bb7:  // pred: ^bb1
    return
  }


// may_stay.c: made by convert.py --nondet=call --pure-input=__VERIFIER_nondet_*, then mlir-opt --mem2reg
  func.func @wdk_may_stay(%arg0: i32) {
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    cf.br ^bb1(%arg0 : i32)
  ^bb1(%0: i32):  // 2 preds: ^bb0, ^bb4
    %1 = arith.cmpi sgt, %0, %c0_i32 : i32
    cf.cond_br %1, ^bb2, ^bb5
  ^bb2:  // pred: ^bb1
    %2 = call @input___VERIFIER_nondet_int_i32() : () -> i32
    %3 = arith.cmpi sgt, %2, %c0_i32 : i32
    cf.cond_br %3, ^bb3, ^bb4(%0 : i32)
  ^bb3:  // pred: ^bb2
    %4 = arith.subi %0, %c1_i32 : i32
    cf.br ^bb4(%4 : i32)
  ^bb4(%5: i32):  // 2 preds: ^bb2, ^bb3
    cf.br ^bb1(%5 : i32)
  ^bb5:  // pred: ^bb1
    return
  }


