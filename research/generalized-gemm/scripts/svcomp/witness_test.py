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
            evidence_out=os.path.join(self.dir.name, "e.json"), format_version="2.4",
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
