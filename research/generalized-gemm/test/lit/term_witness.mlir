// SV-COMP witnesses from the report, by scripts/svcomp/witness.py: a correctness witness
// for a proof, a violation witness with one cycle waypoint for a refutation where the C
// program leaves one loop that can repeat without end, and none otherwise. The
// functions below are the programs of Inputs/witness/*.c written by hand as MLIR. The
// report and its verdict are the driver's, made before the exporter runs.
// RUN: %termreport %s --function=count_up > %t.up.json
// RUN: FileCheck %s --check-prefix=PROVEN < %t.up.json
// RUN: python3 %S/../../scripts/svcomp/witness.py export --report %t.up.json --program %S/Inputs/witness/count_up.c --program-name count_up.c --data-model LP64 --witness-out %t.up.yml --evidence-out %t.up.evidence.json --uuid 00000000-0000-4000-8000-000000000001 --creation-time 2026-12-19T00:00:00Z --producer-version test | FileCheck %s --check-prefix=TRUE-STATUS
// RUN: FileCheck %s --check-prefix=TRUE < %t.up.yml
// RUN: FileCheck %s --check-prefix=TRUE-EVIDENCE < %t.up.evidence.json
// RUN: python3 %S/../../scripts/svcomp/witness.py check %t.up.yml --program %S/Inputs/witness/count_up.c | FileCheck %s --check-prefix=TRUE-OK
//
// RUN: %termreport %s --function=up_and_down > %t.down.json
// RUN: FileCheck %s --check-prefix=REFUTED < %t.down.json
// RUN: python3 %S/../../scripts/svcomp/witness.py export --report %t.down.json --program %S/Inputs/witness/up_and_down.c --program-name up_and_down.c --data-model LP64 --witness-out %t.down.yml --evidence-out %t.down.evidence.json --uuid 00000000-0000-4000-8000-000000000002 --creation-time 2026-12-19T00:00:00Z --producer-version test | FileCheck %s --check-prefix=FALSE-STATUS
// RUN: FileCheck %s --check-prefix=FALSE < %t.down.yml
// RUN: FileCheck %s --check-prefix=FALSE-EVIDENCE < %t.down.evidence.json
// RUN: python3 %S/../../scripts/svcomp/witness.py check %t.down.yml --program %S/Inputs/witness/up_and_down.c | FileCheck %s --check-prefix=FALSE-OK
//
// A witness is checked against its program: another program has another hash.
// RUN: not python3 %S/../../scripts/svcomp/witness.py check %t.down.yml --program %S/Inputs/witness/count_up.c | FileCheck %s --check-prefix=OTHER
//
// Two loops, the first of which counts up to 3: the waypoint is in the second. Its condition is a
// constant, so it is the first statement of its body, as an assumption.
// RUN: %termreport %s --function=two_loops > %t.two.json
// RUN: FileCheck %s --check-prefix=REFUTED < %t.two.json
// RUN: python3 %S/../../scripts/svcomp/witness.py export --report %t.two.json --program %S/Inputs/witness/two_loops.c --program-name two_loops.c --data-model LP64 --witness-out %t.two.yml --uuid 00000000-0000-4000-8000-000000000003 --creation-time 2026-12-25T00:00:00Z --producer-version test | FileCheck %s --check-prefix=TWO-STATUS
// RUN: FileCheck %s --check-prefix=TWO < %t.two.yml
// RUN: python3 %S/../../scripts/svcomp/witness.py check %t.two.yml --program %S/Inputs/witness/two_loops.c | FileCheck %s --check-prefix=FALSE-OK
//
// Two loops of which neither is seen to end: no witness. (The report is that of two_loops: the
// exporter reads the verdict from it and the loops from the C program.)
// RUN: rm -f %t.open.yml
// RUN: python3 %S/../../scripts/svcomp/witness.py export --report %t.two.json --program %S/Inputs/witness/two_open_loops.c --data-model LP64 --witness-out %t.open.yml | FileCheck %s --check-prefix=NONE
// RUN: not ls %t.open.yml

// PROVEN: "verdict": "PROVEN_TERMINATING"{{$}}
// REFUTED: "verdict": "REFUTED_NONTERMINATING"

// TRUE-STATUS: "verdict": "PROVEN_TERMINATING", "witness": "correctness"
// TRUE: - entry_type: "invariant_set"
// TRUE: format_version: "2.1"
// TRUE: uuid: "00000000-0000-4000-8000-000000000001"
// TRUE: name: "gemm-opt"
// TRUE: - "count_up.c"
// TRUE: "count_up.c": "{{[0-9a-f]+}}"
// TRUE: specification: "CHECK( init(main()), LTL(F end) )"
// TRUE: data_model: "LP64"
// TRUE: language: "C"
// TRUE: content: []
// TRUE-EVIDENCE: "verdict": "PROVEN_TERMINATING"
// TRUE-EVIDENCE: "termination"
// TRUE-EVIDENCE: "origin"
// TRUE-OK: OK: a correctness witness, 1 entry

// FALSE-STATUS: "verdict": "REFUTED_NONTERMINATING", "witness": "violation"
// FALSE-STATUS-SAME: "location": "8:3"
// FALSE: - entry_type: "violation_sequence"
// FALSE: specification: "CHECK( init(main()), LTL(F end) )"
// FALSE: content:
// FALSE-NEXT: - segment:
// FALSE-NEXT: - waypoint:
// FALSE-NEXT: type: "branching"
// FALSE-NEXT: constraint:
// FALSE-NEXT: value: "true"
// FALSE-NEXT: location:
// FALSE-NEXT: file_name: "up_and_down.c"
// FALSE-NEXT: line: 8
// FALSE-NEXT: column: 3
// FALSE-NEXT: action: "cycle"
// FALSE-EVIDENCE: "kind": "replayed cycle"
// FALSE-EVIDENCE: "period_steps"
// FALSE-OK: OK: a violation witness, 1 entry
// OTHER: FAULTY: entry 0: no input file has the hash of the program given

// TWO-STATUS: "verdict": "REFUTED_NONTERMINATING", "witness": "violation"
// TWO-STATUS-SAME: "location": "9:5", "waypoint": "assumption"
// TWO-STATUS-SAME: 2 loops in the 1 functions main reaches, 1 of them counted
// TWO: - waypoint:
// TWO-NEXT: type: "assumption"
// TWO-NEXT: constraint:
// TWO-NEXT: value: "1"
// TWO-NEXT: format: "c_expression"
// TWO-NEXT: location:
// TWO-NEXT: file_name: "two_loops.c"
// TWO-NEXT: line: 9
// TWO-NEXT: column: 5
// TWO-NEXT: action: "cycle"

// NONE: "witness": "none"
// NONE-SAME: 2 loops in the 1 functions main reaches, 0 of them counted: 2 are left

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

func.func @two_loops() {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c3 = arith.constant 3 : i32
  cf.br ^first(%c0 : i32)
^first(%i: i32):
  %c = arith.cmpi slt, %i, %c3 : i32
  cf.cond_br %c, ^more, ^second(%i : i32)
^more:
  %next = arith.addi %i, %c1 : i32
  cf.br ^first(%next : i32)
^second(%j: i32):
  %flip = arith.subi %c1, %j : i32
  cf.br ^second(%flip : i32)
}
