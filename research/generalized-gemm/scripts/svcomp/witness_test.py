#!/usr/bin/env python3
"""Unit tests of witness.py. Standard library only, but for the tests of the runner (class Runner: yaml)."""
import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import witness  # noqa: E402

LOOP = """/* while (1) in a comment */
int main(void) {
  int i = 0;
  char *s = "while";
\twhile (i < 3) {
    i = i + 1;
  }
  return 0;
}
"""
PROVEN = {"function": "f", "verdict": "PROVEN_TERMINATING", "reason": "O0-O7 discharged",
          "fingerprint": "ab", "solver": "z3",
          "certificate": {"cuts": [1], "invariants": [{"cut": 1, "term": None}],
                          "levels": [{"cuts": [1], "origin": "T1 guard distance",
                                      "rank": [{"cut": 1, "term": None}], "paths": [[[1, 0, 1]]],
                                      "strict": [[[1, 0, 1]]], "children": []}]},
          "obligations": [{"id": "O1", "discharged": True}, {"id": "O5.1", "discharged": True}]}
REFUTED = {"function": "f", "verdict": "REFUTED_NONTERMINATING", "reason": "exact replay",
           "witness": {"entry": {"parameters": ["5"], "memory": []}, "prefix": 1, "period": 40}}
SET = {"function": "f", "verdict": "REFUTED_NONTERMINATING", "reason": "N0-N4 discharged",
       "recurrent_set": {"parameters": ["1"], "fill": [], "cuts": [1], "entry_path": [],
                         "sets": [], "origin": "x"},
       "obligations": [{"id": "N2", "discharged": True}]}


class Subset(unittest.TestCase):
    def test_round_trip(self):
        data = [{"a": "x: \"y\"\n", "b": 3, "c": [], "d": {"e": ["p", "q"], "f": {"g": 1}},
                 "h": [{"i": [{"j": "k"}]}, {"i": []}]}]
        self.assertEqual(witness.parse("\n".join(witness.dump(data))), data)

    def test_refused(self):
        for text in ("a: yes", "a:\n", "a: 1\n  b: 2", "a: 1\na: 2", "- \n", "a: [1]"):
            with self.assertRaises(ValueError, msg=text):
                witness.parse(text)
        with self.assertRaises(ValueError):
            witness.dump([{"a": True}])


class Program(unittest.TestCase):
    def test_blank_keeps_positions(self):
        code = witness.blank(LOOP)
        self.assertEqual(len(code), len(LOOP))
        self.assertEqual(code.count("\n"), LOOP.count("\n"))
        self.assertEqual(code.count("while"), 1)

    def test_single_while(self):
        self.assertEqual(witness.single_while(LOOP), ((5, 2), ""))
        for other in ("int main(){ for(;;){} }", "int main(){ do {} while (1); }",
                      "int main(){ l: goto l; }", "int main(){ while(1){} while(1){} }",
                      "int main(){ return 0; }"):
            where, why = witness.single_while(other)
            self.assertIsNone(where, other)
            self.assertIn("`while`", why)
        self.assertEqual(witness.single_while("int main(){\n  while\n (1) {}\n}")[0], (2, 3))
        self.assertEqual(witness.single_while("int awhile; int main(){ while(1){} }")[0], (1, 25))


class Export(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.program = os.path.join(self.dir.name, "p.c")
        with open(self.program, "w") as f:
            f.write(LOOP)

    def run_export(self, report, program=None, **more):
        path = os.path.join(self.dir.name, "r.json")
        with open(path, "w") as f:
            json.dump(report if isinstance(report, list) else [report], f)
        a = types.SimpleNamespace(
            report=path, function=None, program=program or self.program, program_name="p.c",
            property=None, data_model="LP64", witness_out=os.path.join(self.dir.name, "w.yml"),
            evidence_out=os.path.join(self.dir.name, "e.json"), format_version="2.1",
            uuid="00000000-0000-4000-8000-000000000000", creation_time="2026-12-19T00:00:00Z",
            producer_version="t", clang_dir=None, work=None, events=1 << 20, seconds=20, conversion_note="")
        for key, value in more.items():
            setattr(a, key, value)
        if os.path.exists(a.witness_out):
            os.remove(a.witness_out)
        return witness.export(a), a

    def checked(self, a):
        data = open(a.program, "rb").read()
        return witness.check(witness.load(a.witness_out), data.decode(), hashlib.sha256(data).hexdigest())

    def test_proven(self):
        status, a = self.run_export(PROVEN)
        self.assertEqual(status["witness"], "correctness")
        document = witness.load(a.witness_out)
        self.assertEqual(document[0]["entry_type"], "invariant_set")
        self.assertEqual(document[0]["content"], [])
        task = document[0]["metadata"]["task"]
        self.assertEqual(task["input_file_hashes"], {"p.c": hashlib.sha256(LOOP.encode()).hexdigest()})
        self.assertEqual(task["specification"], witness.TERMINATION)
        self.assertEqual(self.checked(a), ([], "correctness"))
        evidence = json.load(open(a.evidence_out))
        self.assertEqual(evidence["termination"]["levels"][0]["origin"], "T1 guard distance")
        self.assertEqual(evidence["termination"]["obligations"],
                         {"O1": {"records": 1, "discharged": 1}, "O5": {"records": 1, "discharged": 1}})

    def test_refuted(self):
        for report, kind in ((REFUTED, "replayed cycle"), (SET, "recurrent set")):
            status, a = self.run_export(report)
            self.assertEqual((status["witness"], status["location"]), ("violation", "5:2"))
            waypoint = witness.load(a.witness_out)[0]["content"][0]["segment"][0]["waypoint"]
            self.assertEqual(waypoint, {"type": "branching", "constraint": {"value": "true"},
                                        "location": {"file_name": "p.c", "line": 5, "column": 2},
                                        "action": "cycle"})
            self.assertEqual(self.checked(a), ([], "violation"))
            self.assertEqual(json.load(open(a.evidence_out))["nontermination"]["kind"], kind)

    def test_none(self):
        two = os.path.join(self.dir.name, "two.c")
        with open(two, "w") as f:
            f.write("int main(){ while(1){} while(1){} }")
        cases = [(dict(REFUTED), two), ({"function": "f", "verdict": "UNKNOWN"}, None),
                 ({"function": "f", "verdict": "PROVEN_TERMINATING_IF_DEFINED"}, None),
                 ([PROVEN, PROVEN], None), ([], None)]
        for report, program in cases:
            status, a = self.run_export(report, program)
            self.assertEqual(status["witness"], "none")
            self.assertFalse(os.path.exists(a.witness_out))
        prp = os.path.join(self.dir.name, "x.prp")
        with open(prp, "w") as f:
            f.write("CHECK( init(main()), LTL(G ! call(reach_error())) )")
        self.assertEqual(self.run_export(PROVEN, property=prp)[0]["witness"], "none")

    def test_deep_term(self):
        # A term nested deeper than a pretty-printer follows: written compactly.
        report = copy.deepcopy(PROVEN)
        term = None
        for _ in range(400):
            term = {"op": "Add", "args": [term]}
        report["certificate"]["invariants"][0]["term"] = term
        status, a = self.run_export(report)
        self.assertEqual(status["witness"], "correctness")
        self.assertEqual(self.checked(a), ([], "correctness"))
        self.assertEqual(json.load(open(a.evidence_out))["termination"]["invariants"][0]["term"], term)
        # Deeper than the encoder follows at all: the term is left out, the rest is kept.
        plain, calls = json.dumps, []

        def once(value, *more, **named):
            calls.append(1)
            if len(calls) == 1:
                raise RecursionError
            return plain(value, *more, **named)
        witness.json.dumps = once
        try:
            evidence = json.loads(witness.evidence_text(report))
        finally:
            witness.json.dumps = plain
        self.assertIn("left out", evidence["termination"]["invariants"][0]["term"])
        self.assertEqual(evidence["termination"]["levels"][0]["origin"], "T1 guard distance")

    def test_report_is_not_changed(self):
        before = copy.deepcopy(REFUTED)
        _, a = self.run_export(REFUTED)
        self.assertEqual(json.load(open(a.report)), [before])


class Check(unittest.TestCase):
    def setUp(self):
        export = Export("test_refuted")
        export.setUp()
        self.addCleanup(export.dir.cleanup)
        _, a = export.run_export(REFUTED)
        self.violation = witness.load(a.witness_out)
        _, a = export.run_export(PROVEN)
        self.correctness = witness.load(a.witness_out)
        self.digest = hashlib.sha256(LOOP.encode()).hexdigest()

    def faults(self, base, change, program=LOOP):
        document = copy.deepcopy(base)
        change(document)
        return witness.check(document, program, self.digest)[0]

    def waypoint(self, document):
        return document[0]["content"][0]["segment"][0]["waypoint"]

    def test_accepted(self):
        self.assertEqual(self.faults(self.violation, lambda d: None), [])
        self.assertEqual(self.faults(self.correctness, lambda d: None), [])

        def invariant(d):
            d[0]["content"].append({"invariant": {
                "type": "loop_transition_invariant", "format": "ext_c_expression",
                "value": "\\at(i, AnyPrev) < i",
                "location": {"file_name": "p.c", "line": 5, "column": 2, "function": "main"}}})
        self.assertEqual(self.faults(self.correctness, invariant), [])

        def stem(d):
            d[0]["content"].insert(0, {"segment": [{"waypoint": {
                "type": "assumption", "action": "follow",
                "constraint": {"value": "i == 0", "format": "c_expression"},
                "location": {"file_name": "p.c", "line": 5, "column": 2}}}]})
        self.assertEqual(self.faults(self.violation, stem), [])

    def test_refused(self):
        w = self.waypoint
        changes = {
            "unknown key": lambda d: d[0].update(extra=1),
            "missing": lambda d: d[0]["metadata"].pop("uuid"),
            "uuid": lambda d: d[0]["metadata"].update(uuid="x"),
            "time": lambda d: d[0]["metadata"].update(creation_time="yesterday"),
            "version": lambda d: d[0]["metadata"].update(format_version="1.0"),
            "producer": lambda d: d[0]["metadata"]["producer"].pop("version"),
            "data model": lambda d: d[0]["metadata"]["task"].pop("data_model"),
            "hash": lambda d: d[0]["metadata"]["task"].update(input_file_hashes={"p.c": "0" * 64}),
            "hash name": lambda d: d[0]["metadata"]["task"].update(input_files=["q.c"]),
            "no cycle, no target": lambda d: w(d).update(action="follow"),
            "format on branching": lambda d: w(d)["constraint"].update(format="c_expression"),
            "branching value": lambda d: w(d)["constraint"].update(value="maybe"),
            "no constraint": lambda d: w(d).pop("constraint"),
            "column": lambda d: w(d)["location"].update(column=3),
            "outside": lambda d: w(d)["location"].update(line=99),
            "line zero": lambda d: w(d)["location"].update(line=0),
            "action": lambda d: w(d).update(action="loop"),
            "type": lambda d: w(d).update(type="jump"),
            "follow after cycle": lambda d: d[0]["content"].append({"segment": [{"waypoint": {
                "type": "assumption", "action": "follow",
                "constraint": {"value": "1", "format": "c_expression"},
                "location": {"file_name": "p.c", "line": 5, "column": 2}}}]}),
            "two cycles in a segment": lambda d: d[0]["content"][0]["segment"].append(
                copy.deepcopy(d[0]["content"][0]["segment"][0])),
            "empty": lambda d: d[0].update(content=[]),
            "mixed": lambda d: d.append(copy.deepcopy(self.correctness[0])),
        }
        for name, change in changes.items():
            self.assertTrue(self.faults(self.violation, change), name)
        self.assertTrue(self.faults(self.correctness, lambda d: d[0]["content"].append(
            {"invariant": {"type": "loop_invariant", "format": "c_expression", "value": "1",
                           "location": {"file_name": "p.c", "line": 3, "column": 3}}})))
        self.assertTrue(self.faults(self.correctness, lambda d: d[0]["content"].append(
            {"invariant": {"type": "loop_invariant", "value": "1",
                           "location": {"file_name": "p.c", "line": 5, "column": 2}}})))
        self.assertTrue(witness.check([], None, None)[0])


CLANG = os.environ.get("GG_CLANG_DIR", "/usr/lib/llvm-18/bin")
TWO_LOOPS = """extern int __VERIFIER_nondet_int(void);
int main(void) {
  int i = 0, n = 0, x;
  while (i < 3) { i = i + 1; }
  do { i = i - 1; } while (i > 0);
  x = __VERIFIER_nondet_int();
again:
  if (n < 2) { n = n + 1; }
  if (x > 0) { goto again; }
  return 0;
}
"""


CALLS_ITSELF = """extern int __VERIFIER_nondet_int(void);
int f(int x) {
  if (x <= 0) return 0;
  return f(x == 2 ? x : x - 1) + 1;
}
int main(void) { return f(__VERIFIER_nondet_int()); }
"""


def replayed(prefix, period, kinds=("input",), parameters=("5",), memory=()):
    return {"function": "f", "verdict": "REFUTED_NONTERMINATING", "reason": "exact replay",
            "witness": {"entry": {"parameters": list(parameters), "memory": list(memory)}, "prefix": 1,
                        "period": 1, "parameter_kinds": list(kinds),
                        "inputs": {"prefix": list(prefix), "period": list(period)}}}


class Cycle(unittest.TestCase):
    """cycle.py: the branches of a run of the C program, and the witness witness.py writes from them."""

    def setUp(self):
        import cycle
        self.cycle = cycle
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.program = os.path.join(self.dir.name, "p.c")
        with open(self.program, "w") as f:
            f.write(TWO_LOOPS)

    def export(self, report, **more):
        path = os.path.join(self.dir.name, "r.json")
        with open(path, "w") as f:
            json.dump([report], f)
        work = tempfile.mkdtemp(dir=self.dir.name)
        a = types.SimpleNamespace(
            report=path, function=None, program=self.program, program_name="p.c", property=None,
            data_model="LP64", witness_out=os.path.join(work, "w.yml"), evidence_out=None,
            format_version="2.1", uuid="00000000-0000-4000-8000-000000000000",
            creation_time="2026-12-19T00:00:00Z", producer_version="t", clang_dir=CLANG,
            work=os.path.join(work, "replay"), events=1 << 14, seconds=5, conversion_note="")
        for key, value in more.items():
            setattr(a, key, value)
        return witness.export(a), a

    def test_what_is_recorded(self):
        text, sites = self.cycle.instrument(TWO_LOOPS + "#define X if (y) z\nvoid f(void) { while (1) { for (;;) {} } "
                                                        "for (int k = 0; k < 2; k++) {} }\n")
        self.assertEqual([(s["keyword"], TWO_LOOPS[s["offset"]:s["offset"] + 2]) for s in sites[:4]],
                         [("while", "wh"), ("do", "do"), ("if", "if"), ("if", "if")])
        self.assertEqual([s["keyword"] for s in sites[4:]], ["for"])       # no literal, no directive, no empty condition
        self.assertEqual(text.count("\n"), TWO_LOOPS.count("\n") + 2)       # no line added
        self.assertIn("while (__gg_b(0,(i < 3)!=0))", text)
        self.assertIn("while (__gg_b(1,(i > 0)!=0));", text)
        self.assertIn("for (int k = 0;__gg_b(4,( k < 2)!=0); k++)", text)
        self.assertIn("#define X if (y) z", text)

    def test_the_period_and_the_statement(self):
        # site 1 is evaluated 1, 1, 0 and then 0 for ever; site 0 is true for ever: the simplest is site 0
        events = self.cycle.array.array("i", [5, 3, 3, 1] + [2, 1] * 5000)
        sites = [{"id": 0, "keyword": "if", "offset": 5, "usable": True},
                 {"id": 1, "keyword": "if", "offset": 0, "usable": True},
                 {"id": 2, "keyword": "while", "offset": 8, "usable": True}]
        result = {"end": "EVENTS", "events": events, "calls": 0, "sites": sites, "text": "if\n  if  while"}
        chosen = self.cycle.choose(result)
        self.assertEqual((chosen["line"], chosen["column"], chosen["stem"], chosen["cycle"]), (2, 3, [], [1]))
        self.assertEqual((chosen["run_prefix"], chosen["run_period"]), (3, 2))
        sites[0]["usable"] = False                                         # then site 1, with its two values before
        chosen = self.cycle.choose(result)
        self.assertEqual((chosen["line"], chosen["stem"], chosen["cycle"]), (1, [1, 1], [0]))
        self.assertIn("no period seen", self.cycle.choose(dict(result, events=events[:9] + self.cycle.array.array(
            "i", range(100, 300))))["reason"])
        self.assertIn("the program ended", self.cycle.choose(dict(result, end="ENDED"))["reason"])
        self.assertIn("still going", self.cycle.choose(dict(result, end="SECONDS"))["reason"])

    @unittest.skipUnless(os.path.exists(os.path.join(CLANG, "clang")), "no clang at " + CLANG)
    def test_a_program_of_several_loops_and_a_goto(self):
        status, a = self.export(replayed(["5"], []))
        self.assertEqual((status["witness"], status["location"], status["statement"]), ("violation", "9:3", "if"))
        self.assertEqual((status["stem_segments"], status["cycle_segments"]), (0, 1))
        data = open(a.program, "rb").read()
        self.assertEqual(witness.check(witness.load(a.witness_out), data.decode(), hashlib.sha256(data).hexdigest()),
                         ([], "violation"))
        waypoint = witness.load(a.witness_out)[0]["content"][0]["segment"][0]["waypoint"]
        self.assertEqual((waypoint["constraint"], waypoint["action"]), ({"value": "true"}, "cycle"))
        self.assertTrue(os.path.exists(os.path.join(a.work, "events.bin")))   # the run is kept
        # the run with another input ends: no witness, and why
        status, a = self.export(replayed(["0"], []))
        self.assertEqual(status["witness"], "none")
        self.assertIn("the program ended after 9 recorded conditions and 1 input calls", status["reason"])
        # more calls than the replay has values
        status, a = self.export(replayed([], []))
        self.assertIn("asked for more input values", status["reason"])
        # memory in the entry: not started
        status, a = self.export(replayed(["5"], [], memory=[{"shape": [1], "cells": ["0"]}]))
        self.assertIn("1 memory roots", status["reason"])
        # no --clang-dir: as before 2026-12-29
        status, a = self.export(replayed(["5"], []), clang_dir=None)
        self.assertIn("was not done again", status["reason"])

    @unittest.skipUnless(os.path.exists(os.path.join(CLANG, "clang")), "no clang at " + CLANG)
    def test_the_scalars_of_the_entry(self):
        note = "__VERIFIER_nondet_int() outside every cycle: parameter %nd.__VERIFIER_nondet_int1"
        report = replayed([], [], kinds=("scalar",), parameters=("7",))
        status, a = self.export(report, conversion_note=note)       # the scalar is the first input
        self.assertEqual((status["witness"], status["location"]), ("violation", "9:3"))
        self.assertIn("taken as the first values the input calls return", status["note"])
        status, a = self.export(report)                             # a local: the call has no value
        self.assertIn("asked for more input values", status["reason"])
        report = replayed([], [], kinds=("scalar", "scalar"), parameters=("7", "1"))
        status, a = self.export(report, conversion_note=note)       # one of each: not known which
        self.assertIn("which is which is not in the report", status["reason"])
        set_ = {"function": "f", "verdict": "REFUTED_NONTERMINATING", "reason": "a recurrent set",
                "recurrent_set": {"parameters": ["3", "3"], "parameter_kinds": ["input", "input"], "fill": []}}
        status, a = self.export(set_)                               # a recurrent set, every input the same value
        self.assertEqual((status["witness"], status["location"]), ("violation", "9:3"))
        set_["recurrent_set"]["parameters"] = ["3", "4"]
        self.assertIn("return different values", self.export(set_)[0]["reason"])

    @unittest.skipUnless(os.path.exists(os.path.join(CLANG, "clang")), "no clang at " + CLANG)
    def test_a_relative_folder_for_the_run(self):
        # the program is started in that folder: no path to it may depend on where the exporter was called
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.dir.name)
        status, a = self.export(replayed(["5"], []), work=os.path.join("some", "replay"))
        self.assertEqual((status["witness"], status["location"]), ("violation", "9:3"))
        kept = os.listdir(os.path.join(self.dir.name, "some", "replay"))
        self.assertIn("events.bin", kept)
        self.assertNotIn("some", kept)                               # and nothing beside the place it was given

    @unittest.skipUnless(os.path.exists(os.path.join(CLANG, "clang")), "no clang at " + CLANG)
    def test_the_table_of_a_stack_is_nothing_of_the_program(self):
        # convert.py --recursion-stack=tabled: the entry has the table the calls are kept in, and its rows
        with open(self.program, "w") as f:
            f.write(CALLS_ITSELF)
        table = [{"shape": [7, 6], "cells": ["0"] * 42}]
        note = ("__VERIFIER_nondet_int() outside every cycle: parameter %nd.__VERIFIER_nondet_int1; tabled stack: f made one "
                "loop; tables: 1 memory arguments are the tables of a tabled stack")
        report = replayed([], [], kinds=("scalar", "dimension"), parameters=("3", "7"), memory=table)
        status, a = self.export(report, conversion_note=note)       # f(3), f(2), f(2), ...: until the stack is full
        self.assertEqual((status["witness"], status["location"], status["statement"]), ("violation", "3:3", "if"))
        self.assertEqual((status["stem_segments"], status["cycle_segments"]), (0, 1))
        for told in ("", note.replace("tables: 1 ", "tables: 2 ")):  # a memory the notes do not explain
            self.assertIn("1 memory roots and 1 dimensions", self.export(report, conversion_note=told)[0]["reason"])
        report["witness"]["entry"]["memory"] = table * 2            # and one more than they do
        self.assertIn("2 memory roots", self.export(report, conversion_note=note)[0]["reason"])
        # a table whose rows have two numbers has two dimensions, and the notes say so
        two = replayed([], [], kinds=("scalar", "dimension", "dimension"), parameters=("3", "7", "2"),
                       memory=[{"shape": [7, 2, 6], "cells": ["0"] * 84}])
        self.assertIn("1 memory roots and 2 dimensions", self.export(two, conversion_note=note)[0]["reason"])
        status, a = self.export(two, conversion_note=note.replace("arguments are", "arguments with 2 dimensions of rows are"))
        self.assertEqual((status["witness"], status["location"], status["statement"]), ("violation", "3:3", "if"))


# A converter with the interface of benchmarks/cook_wdk/convert.py, and nothing of its work.
CONVERTER = """import os, sys
def run(command):
    return command
def main():
    out = sys.argv[sys.argv.index("--out") + 1]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "conversion.tsv"), "w") as log:
        log.write("file\\tfunction\\tstatus\\tparameters\\tnotes\\n")
        for path in sys.argv:
            if path.endswith(".c"):
                base = os.path.splitext(os.path.basename(path))[0]
                open(os.path.join(out, base + ".mlir"), "w").write("//\\n")
                log.write(base + "\\tf\\tconverted\\t0\\t\\n")
"""
# A clang that writes down what it is asked for, and makes nothing.
STUB_CLANG = """#!/bin/sh
[ "$1" = --version ] && { echo stub; exit 0; }
echo "$@" >> "$(dirname "$0")/asked.txt"
echo "error: a stub" >&2
exit 1
"""


@unittest.skipUnless(importlib.util.find_spec("yaml"), "run_termination.py needs yaml")
class Runner(unittest.TestCase):
    """run_termination.py --witness from start to end on one task, an answer false of a program with two loops.
    The converter and the driver are stand-ins; the exporter and the run of the C program are the real ones."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        d = self.dir.name
        tree = os.path.join(d, "gemm", "research", "generalized-gemm")
        cook = os.path.join(tree, "benchmarks", "cook_wdk")
        for folder in (cook, os.path.join(tree, "scripts"), os.path.join(d, "tasks"), os.path.join(d, "stub")):
            os.makedirs(folder)
        os.symlink(os.path.join(HERE, "../../benchmarks/cook_wdk/run.py"), os.path.join(cook, "run.py"))
        os.symlink(HERE, os.path.join(tree, "scripts", "svcomp"))
        report = json.dumps([replayed(["5"], [])])
        for path, text in ((os.path.join(cook, "convert.py"), CONVERTER),
                           (os.path.join(d, "driver"), f"#!/bin/sh\necho '{report}'\n"),
                           (os.path.join(d, "stub", "clang"), STUB_CLANG),
                           (os.path.join(d, "tasks", "p.c"), TWO_LOOPS),
                           (os.path.join(d, "tasks", "termination.prp"), "CHECK( init(main()), LTL(F end) )\n"),
                           (os.path.join(d, "tasks", "p.yml"),
                            "input_files: p.c\nproperties:\n  - property_file: termination.prp\n"
                            "    expected_verdict: false\noptions:\n  data_model: LP64\n")):
            with open(path, "w") as f:
                f.write(text)
            os.chmod(path, 0o755)

    def run_it(self, out, *more, clang=CLANG):
        """(exit code, what it printed as errors, the line of the task, the manifest)"""
        d = self.dir.name
        done = subprocess.run([sys.executable, os.path.join(HERE, "run_termination.py"), "--gemm", os.path.join(d, "gemm"),
                               "--driver", os.path.join(d, "driver"), "--mlir-opt", "none", "--clang-dir", clang,
                               "--jobs", "1", "--out", out, *more, "A=" + os.path.join(d, "tasks", "*.yml")],
                              cwd=d, capture_output=True, text=True)
        out = os.path.join(d, out)
        if not os.path.exists(os.path.join(out, "scored.tsv")):
            return done.returncode, done.stderr, None, None
        with open(os.path.join(out, "scored.tsv")) as f:
            head, line = (l.rstrip("\n").split("\t") for l in f)
        with open(os.path.join(out, "provenance", "manifest.json")) as f:
            return done.returncode, done.stderr, dict(zip(head, line)), json.load(f)

    @unittest.skipUnless(os.path.exists(os.path.join(CLANG, "clang")), "no clang at " + CLANG)
    def test_a_relative_output_folder_gives_the_same_witness(self):
        lines = []
        for out in (os.path.join(self.dir.name, "full"), "relative"):
            code, errors, line, manifest = self.run_it(out, "--witness")
            self.assertEqual((code, line["answer"], line["witness"], line["own_check"]), (0, "false", "violation", "ok"), errors)
            self.assertTrue(os.path.exists(os.path.join(self.dir.name, out, "A", "witnesses", "p.replay", "events.bin")))
            self.assertEqual(manifest["witnesses"], {"written": True, "c_programs_run": True})
            self.assertIn("cycle.py", manifest["scripts"])
            lines.append({k: v for k, v in line.items() if "seconds" not in k})
        self.assertEqual(*lines)

    def test_no_c_program_is_compiled_or_run_where_that_is_asked(self):
        stub = os.path.join(self.dir.name, "stub")
        asked = os.path.join(stub, "asked.txt")
        code, errors, line, manifest = self.run_it("without", "--witness", "--witness-no-run", clang=stub)
        self.assertEqual((code, line["answer"], line["witness"]), (0, "false", "none"), errors)   # the answer stays
        self.assertIn("was not done again on the C program", line["witness_note"])
        self.assertFalse(os.path.exists(asked))
        self.assertFalse(os.path.exists(os.path.join(self.dir.name, "without", "A", "witnesses", "p.replay")))
        self.assertEqual(manifest["witnesses"], {"written": True, "c_programs_run": False})
        self.assertNotIn("cycle.py", manifest["scripts"])
        code, errors, line, manifest = self.run_it("with", "--witness", clang=stub)               # the stub does see it
        self.assertIn("is not compiled and linked", line["witness_note"])
        self.assertTrue(os.path.exists(asked))
        code, errors, line, manifest = self.run_it("alone", "--witness-no-run")                   # nothing to leave out
        self.assertEqual((code, line), (2, None))
        self.assertIn("--witness-no-run: needs --witness", errors)


if __name__ == "__main__":
    unittest.main()
