#!/usr/bin/env python3
"""Unit tests of witness.py. Standard library only."""
import copy
import hashlib
import json
import os
import sys
import tempfile
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import witness  # noqa: E402

LOOP = """/* while (1) in a comment */
int main(void) {
  int i = 0;
  char *s = "while";
\twhile (i < 3) {
    i = i - 1;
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

    def test_cycle_waypoint_one_loop(self):
        def at(text):
            found, note = witness.cycle_waypoint(text)
            return found and (found["type"], found["value"], found["where"])
        self.assertEqual(at(LOOP), ("branching", "true", (5, 2)))
        self.assertEqual(at("int main(){\n  while\n (x) {}\n}"), ("branching", "true", (2, 3)))
        self.assertEqual(at("int awhile; int main(){ while(x){} }"), ("branching", "true", (1, 25)))
        self.assertEqual(at("int main(){ for(;x;){} }"), ("branching", "true", (1, 13)))
        # A constant condition is no branch for a validator: the `if` that only leaves, else a statement.
        self.assertEqual(at("int main(){ while(1){ if (x) break; y(); } }"), ("branching", "false", (1, 23)))
        self.assertEqual(at("int main(){ while(1){ l: ; { if (x) { } else { goto e; } } y(); } e: ; }"),
                         ("branching", "true", (1, 30)))
        self.assertEqual(at("int main(){ while(1){ if (x) return 0; else y(); } }"), ("branching", "false", (1, 23)))
        self.assertEqual(at("int main(){ while(1){ if (x) { y(); } z(); } }"), ("assumption", "1", (1, 23)))
        self.assertEqual(at("int main(){ while(1){ if (x) break; else break; } }"), ("assumption", "1", (1, 23)))
        self.assertEqual(at("int main(){ while(1){ if (x) goto in; y(); in: ; } }"), ("assumption", "1", (1, 23)))
        self.assertEqual(at("int main(){ for(;;){ l: x = 1; } }"), ("assumption", "1", (1, 25)))
        self.assertEqual(at("int main(){ while(1) x = 1; }"), ("assumption", "1", (1, 22)))
        self.assertEqual(at("int main(){ while(1){} }"), ("branching", "true", (1, 13)))  # as before
        # Functions main does not reach do not count; those it reaches do.
        self.assertEqual(at("void f(){ while(1){} } int main(){ while(x){} }"), ("branching", "true", (1, 36)))
        self.assertEqual(at("void f(){ while(x){} } int main(){ f(); }"), ("branching", "true", (1, 11)))
        self.assertEqual(at("int main(){ if (x) goto e; while(y){} e: ; }"), ("branching", "true", (1, 28)))

    def test_cycle_waypoint_none(self):
        for other, why in (("int main(){ for(;;){} }", "empty body"),
                           ("int main(){ do {} while (1); }", "`do`"),
                           ("int main(){ l: goto l; }", "label before"),
                           ("int main(){ while(1){} while(1){} }", "2 are left"),
                           ("void f(){ while(x){} } int main(){ f(); while(y){} }", "2 are left"),
                           ("void f(){ while(x){} } int main(){ void (*p)(void) = f; while(y){} }", "2 are left"),
                           ("int main(){ return 0; }", "0 are left"),
                           ("int f(){ return f(); } int main(){ f(); while(1){} }", "recursion"),
                           ("int f(){ while(1){} }", "no main"),
                           ("int main(){ do x(); while (1); }", "not a block")):
            found, note = witness.cycle_waypoint(other)
            self.assertIsNone(found, other)
            self.assertIn(why, note, other)

    def test_counted(self):
        def left(text):
            found, note = witness.cycle_waypoint(text)
            return (found and found["where"][1]), note
        tail = " while(x){} }"
        for counted in ("int main(){ int i = 0; while (i < 3) { y(); i = i + 1; }",
                        "int n = 4;\nint main(){ int i; int t; i = 0; while (1) { l: ; { t = n - 1; if (i < t) { } "
                        "else { goto e; } } { y(); i++; } } e: ;",
                        "int main(){ int i; for (i = 0; i <= 9; i++) { if (y()) continue; }",
                        "#pragma p(0,\"a\")\nint n = 4;\nint main(){ unsigned int i = 0; while (i < n) { ++i; }",
                        "int main(){ int i = 0; int n; while (i < 2 * n + 1) { i += 1; }"):
            column, note = left(counted + tail)
            self.assertIsNotNone(column, counted)
            self.assertIn("1 of them counted", note, counted)
        for other in ("int main(){ int i = 0; while (i < 3) { if (y()) i = i + 1; }",          # under a condition
                      "int main(){ int i = 0; while (i < 3) { if (y()) { i = i + 1; } }",
                      "int main(){ int i = 0; while (i < 3) { if (y()) continue; i = i + 1; }",  # skipped
                      "int main(){ int i = 0; while (i < 3) { if (y()) goto s; i = i + 1; s: ; }",
                      "int main(){ int i = 0; while (i < 3) { i = i + 1; i = 0; }",              # written twice
                      "int main(){ int i = 0; while (i < 3) { i = i + 2 - 2; }",                 # not a step
                      "int main(){ int i = 0; while (i < 3) { i = i - 1; }",
                      "int main(){ int i = 0; while (i > 3) { i = i + 1; }",                     # not `<`
                      "int main(){ int i = 0; while (i < 3 && z) { i = i + 1; }".replace("&& z", "|| z"),
                      "int main(){ int i = 0; int *p = &i; while (i < 3) { *p = 0; i = i + 1; }",  # address taken
                      "int i;\nint main(){ while (i < 3) { y(); i = i + 1; }",                     # not a local
                      "int main(){ static int i; while (i < 3) { y(); i = i + 1; }",
                      "int main(){ int i = 0; int n = 3; while (i < n) { i = i + 1; n = n + 1; }",  # the bound moves
                      "int n;\nvoid g(){ n = n + 1; }\nint main(){ int i = 0; while (i < n) { g(); i = i + 1; }",
                      "int n;\nint main(){ int i = 0; int *p = &n; while (i < n) { i = i + 1; }",
                      "int main(){ int i = 0; while (i < y()) { i = i + 1; }",                     # a call in the bound
                      "int main(){ int i = 0; while (i < a[0]) { i = i + 1; }",
                      "int main(){ int i = 0; int t; while (1) { t = t + 1; if (i < t) { } else { break; } i++; }",
                      "int main(){ int i = 0; do { i = i + 1; } while (i < 3);"):
            column, note = left(other + tail)
            self.assertIsNone(column, other)
            self.assertIn("0 of them counted: 2 are left", note, other)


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
            producer_version="t")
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

    def test_refuted_constant_condition(self):
        program = os.path.join(self.dir.name, "c.c")
        with open(program, "w") as f:
            f.write("int main(){\n  while (1) {\n    x = x + 1;\n  }\n}\n")
        status, a = self.run_export(REFUTED, program)
        self.assertEqual((status["witness"], status["location"], status["waypoint"]), ("violation", "3:5", "assumption"))
        waypoint = witness.load(a.witness_out)[0]["content"][0]["segment"][0]["waypoint"]
        self.assertEqual(waypoint["constraint"], {"value": "1", "format": "c_expression"})
        self.assertEqual(witness.check(witness.load(a.witness_out), open(program).read())[0], [])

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


if __name__ == "__main__":
    unittest.main()
