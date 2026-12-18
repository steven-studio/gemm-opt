// A call to a function without a body refuses the function, unless the declaration says
// what the function is: `gg.pure_input` on a declaration with no argument and one integer
// result is the claim that each call returns any value and does nothing else. The
// termination analysis then proves or refutes over every sequence of values; no other
// analysis reads the attribute. The claim is the declaration's: nothing here checks it.
// RUN: %termreport %s --index-bit-width=64 | FileCheck %s
// The attribute is still there after mlir-opt --mem2reg (benchmarks/cook_wdk/convert.py).
// RUN: %mlir_opt --mem2reg %s | %termreport - --index-bit-width=64 | FileCheck %s
// RUN: %termreport %s --index-bit-width=64 --pure-input-calls=false | FileCheck %s --check-prefix=OFF
// A scope cannot bound an input (parameter 1 of @count; parameter 0 is %n).
// RUN: %termreport %s --function=count --scope=0:0:9 | FileCheck %s --check-prefix=SCALAR
// RUN: %termreport %s --function=count --scope=1:0:0 | FileCheck %s --check-prefix=SCOPE
// The model, the other analyses: an external call as before.
// RUN: %report %s --index-bit-width=64 | FileCheck %s --check-prefix=MODEL
// RUN: %synthreport %s --index-bit-width=64 | FileCheck %s --check-prefix=SYNTH

// OFF-NOT: PROVEN
// OFF-NOT: REFUTED
// MODEL-NOT: "transitions"
// SCALAR: "verdict": "PROVEN_TERMINATING"{{$}}
// SCOPE: a range names a pure input
// SCOPE: "verdict": "UNKNOWN"
func.func private @in32() -> i32 attributes {gg.pure_input}
func.func private @undeclared() -> i32
func.func private @takes(i32) -> i32 attributes {gg.pure_input}

// Counts up to n; the input only chooses when to leave early. As nondet() is used in most
// of the benchmarks of benchmarks/cook_wdk.
// CHECK: "function": "count"
// CHECK: "verdict": "PROVEN_TERMINATING"{{$}}
// OFF: "function": "count"
// OFF: "reason": "unsupported: ExternalCall: in32"
// MODEL: "function": "count"
// MODEL: ExternalCall
// SYNTH: "function": "count"
// SYNTH: "gate": "UNSUPPORTED"
// SYNTH: "reason": "the program is unsupported: in32"
func.func @count(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^h(%c0 : i32)
^h(%x: i32):
  %go = arith.cmpi slt, %x, %n : i32
  cf.cond_br %go, ^b, ^e
^b:
  %v = call @in32() : () -> i32
  %z = arith.cmpi eq, %v, %c0 : i32
  %x1 = arith.addi %x, %c1 : i32
  cf.cond_br %z, ^h(%x1 : i32), ^e
^e:
  return
}

// The input is where an inner countdown starts.
// CHECK: "function": "inner_bound"
// CHECK: "verdict": "PROVEN_TERMINATING"{{$}}
func.func @inner_bound(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^o(%c0 : i32)
^o(%i: i32):
  %go = arith.cmpi slt, %i, %n : i32
  cf.cond_br %go, ^ob, ^e
^ob:
  %v = call @in32() : () -> i32
  cf.br ^in(%v : i32)
^in(%k: i32):
  %pos = arith.cmpi sgt, %k, %c0 : i32
  %k1 = arith.subi %k, %c1 : i32
  cf.cond_br %pos, ^in(%k1 : i32), ^oe
^oe:
  %i1 = arith.addi %i, %c1 : i32
  cf.br ^o(%i1 : i32)
^e:
  return
}

// Stays while the input is not zero: the input that is 1 at every call never leaves, and
// that run is replayed.
// CHECK: "function": "while_input"
// CHECK: "verdict": "REFUTED_NONTERMINATING"
func.func @while_input() {
  cf.br ^h
^h:
  %v = call @in32() : () -> i32
  %c0 = arith.constant 0 : i32
  %go = arith.cmpi ne, %v, %c0 : i32
  cf.cond_br %go, ^h, ^e
^e:
  return
}

// Stays while the input equals the counter. Inputs that follow the counter never leave; no
// one value does that, so no run is replayed, and there is no rank: neither verdict.
// CHECK: "function": "follow"
// CHECK: "verdict": "UNKNOWN"
func.func @follow() {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^h(%c0 : i32)
^h(%x: i32):
  %v = call @in32() : () -> i32
  %same = arith.cmpi eq, %v, %x : i32
  %x1 = arith.addi %x, %c1 : i32
  cf.cond_br %same, ^h(%x1 : i32), ^e
^e:
  return
}

// Leaves when two successive inputs are equal. Were every call the same value it would
// leave at the second call; inputs that alternate never leave. Not proven.
// CHECK: "function": "until_same"
// CHECK: "verdict": "UNKNOWN"
func.func @until_same(%a: i32) {
  cf.br ^b(%a : i32)
^b(%last: i32):
  %v = call @in32() : () -> i32
  %same = arith.cmpi eq, %v, %last : i32
  cf.cond_br %same, ^e, ^h(%v : i32)
^h(%x: i32):
  cf.br ^b(%x : i32)
^e:
  return
}

// A declaration without the attribute: a black box, though the loop ends whatever it
// returns.
// CHECK: "function": "black_box"
// CHECK: "reason": "unsupported: ExternalCall: undeclared"
// CHECK: "verdict": "UNKNOWN"
func.func @black_box(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^h(%c0 : i32)
^h(%x: i32):
  %v = call @undeclared() : () -> i32
  %x1 = arith.addi %x, %c1 : i32
  %go = arith.cmpi slt, %x1, %n : i32
  cf.cond_br %go, ^h(%x1 : i32), ^e
^e:
  return
}

// The attribute on a function that takes an argument is not the claim above: refused.
// CHECK: "function": "with_argument"
// CHECK: "reason": "unsupported: ExternalCall: takes: a pure input takes no argument and returns one integer"
// CHECK: "verdict": "UNKNOWN"
func.func @with_argument(%n: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  cf.br ^h(%c0 : i32)
^h(%x: i32):
  %v = call @takes(%x) : (i32) -> i32
  %x1 = arith.addi %x, %c1 : i32
  %go = arith.cmpi slt, %x1, %n : i32
  cf.cond_br %go, ^h(%x1 : i32), ^e
^e:
  return
}
