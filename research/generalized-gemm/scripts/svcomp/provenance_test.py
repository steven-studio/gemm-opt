#!/usr/bin/env python3
"""Tests of provenance.py and of the time measurement of benchmarks/cook_wdk/run.py.
No driver, no solver and no benchmark is needed: python3 provenance_test.py"""
import importlib.util, json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, HERE)
import provenance  # noqa: E402
import score  # noqa: E402

spec = importlib.util.spec_from_file_location("run", os.path.join(HERE, "../../benchmarks/cook_wdk/run.py"))
run = importlib.util.module_from_spec(spec); spec.loader.exec_module(run)


class Provenance(unittest.TestCase):
    def test_a_run_directory_is_new(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                provenance.new_directory(d)                       # it exists: refused
            provenance.new_directory(os.path.join(d, "run"))
            with self.assertRaises(SystemExit):
                provenance.new_directory(os.path.join(d, "run"))  # and a second run into it too

    def test_a_record_is_written_once(self):
        with tempfile.TemporaryDirectory() as d:
            provenance.write(os.path.join(d, "a.txt"), "first")
            with self.assertRaises(FileExistsError):
                provenance.write(os.path.join(d, "a.txt"), "second")
            self.assertEqual(open(os.path.join(d, "a.txt")).read(), "first")

    def test_every_driver_option_is_read_with_its_default(self):
        source = os.path.join(ROOT, "research/generalized-gemm/TerminationReport.cpp")
        header = os.path.join(ROOT, "include/GeneralizedGemm/TerminationCertificate.h")
        c = provenance.driver_configuration(
            source, header, ["--index-bit-width=64", "--piecewise-ranks", "--no-such-flag=1"], "/no/such/driver")
        self.assertEqual(c["declarations_not_read"], [])
        self.assertEqual(len(c["options"]), open(source).read().count("static cl::opt<"))
        self.assertEqual(c["options"]["max-proposer-queries"]["default"], "2500")
        self.assertEqual(c["options"]["max-proposer-queries"]["effective"], "2500")   # not given: the default
        self.assertEqual(c["options"]["index-bit-width"]["effective"], "64")
        self.assertEqual(c["options"]["piecewise-ranks"]["default"], "false")
        self.assertEqual(c["options"]["piecewise-ranks"]["effective"], "true")
        self.assertEqual(c["flags_not_matched"], ["--no-such-flag=1"])            # said, not dropped
        self.assertIn("maxInvariantCandidates", c["limits_not_set_by_an_option"]["text"])

    def test_git_state_keeps_the_patch_of_what_is_not_committed(self):
        with tempfile.TemporaryDirectory() as d:
            repo, dest = os.path.join(d, "repo"), os.path.join(d, "out")
            os.makedirs(repo); os.makedirs(dest)
            git = lambda *a: subprocess.run(["git", "-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", *a],
                                            check=True, capture_output=True)
            git("init", "-q"); open(os.path.join(repo, "f"), "w").write("one\n"); git("add", "f"); git("commit", "-qm", "c")
            clean = provenance.git_state(repo, dest, "a")
            self.assertTrue(clean["clean"]); self.assertEqual(clean["patch_bytes"], 0); self.assertEqual(len(clean["commit"]), 40)
            open(os.path.join(repo, "f"), "w").write("two\n"); open(os.path.join(repo, "new"), "w").write("n\n")
            dirty = provenance.git_state(repo, dest, "b")
            self.assertFalse(dirty["clean"])
            self.assertIn("+two", open(os.path.join(dest, "b.working-tree.patch")).read())
            self.assertIn("  new", open(os.path.join(dest, "b.untracked.sha256")).read())
            self.assertIn("unknown", provenance.git_state(d, dest, "c"))  # not a checkout: said, not guessed

    def test_a_directory_without_records_is_not_formal(self):
        with tempfile.TemporaryDirectory() as d:
            formal, text = provenance.verify(d)
            self.assertFalse(formal)
            self.assertEqual(text.count("UNKNOWN"), 12)
            os.makedirs(os.path.join(d, "provenance"))
            json.dump({"started": "t"}, open(os.path.join(d, "provenance", "manifest.json"), "w"))
            formal, text = provenance.verify(d)
            self.assertFalse(formal)
            self.assertNotIn("PRESENT     git", text)
            check = json.load(open(os.path.join(d, "provenance", "CHECK.json")))
            self.assertEqual(len(check["items"]), 12)
            self.assertEqual(check["items"]["11"]["status"], "INCOMPLETE")  # started, and no end


class Times(unittest.TestCase):
    def go(self, code, wall, cpu):
        with tempfile.TemporaryDirectory() as d:
            return run.measured([sys.executable, "-c", code], wall, cpu, os.path.join(d, "o"), os.path.join(d, "e"))

    def test_cpu_time_and_wall_time_are_two_numbers(self):
        code, wall, cpu, hit = self.go("import time; time.sleep(1.0)", 30, 0)
        self.assertEqual((code, hit), (0, ""))
        self.assertGreaterEqual(wall, 1.0)
        self.assertLess(cpu, 0.9)      # asleep: wall time passes, CPU time does not

    def test_the_wall_limit(self):
        code, wall, cpu, hit = self.go("import time; time.sleep(30)", 0.5, 0)
        self.assertEqual(hit, "wall"); self.assertLess(wall, 10)

    def test_the_cpu_limit(self):
        code, wall, cpu, hit = self.go("while True: pass", 60, 1)
        self.assertEqual(hit, "cpu"); self.assertGreaterEqual(cpu, 0.9); self.assertLess(wall, 30)


class Score(unittest.TestCase):
    def run_directory(self, d, finished):
        """Two tasks of one subset, as run_termination.py leaves them; `finished`: the second was done."""
        sub = os.path.join(d, "A"); os.makedirs(os.path.join(sub, "done"))
        open(os.path.join(d, "subsets.txt"), "w").write("A\n")
        open(os.path.join(sub, "tasks.tsv"), "w").write(
            "base\ttask\texpected\tdata_model\tsource\nt1\tx/t1.c\ttrue\tLP64\t/s/x/t1.c\nt2\tx/t2.c\tfalse\tLP64\t/s/x/t2.c\n")
        w = dict.fromkeys(score.WITNESS, ""); w["validation"] = "TRUE (exit 0)"
        json.dump({"result": {"outcome": "PROVEN_TERMINATING", "seconds": "1.00", "reason": "r"}, "witness": w},
                  open(os.path.join(sub, "done", "t1.json"), "w"))
        open(os.path.join(sub, "results.partial.tsv"), "w").write(
            "name\toutcome\tseconds\treason\nt1\tPROVEN_TERMINATING\t1.00\tr\n"
            + ("t2\tREFUTED_NONTERMINATING\t2.00\tq\n" if finished else ""))

    def test_an_interrupted_run_keeps_what_was_analysed(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_directory(d, True)
            rows, not_run, no_witness_step = score.rebuild(d)
            self.assertEqual([(r["answer"], r["kind"]) for r in rows], [("true", "correct true"), ("false", "correct false")])
            self.assertEqual((not_run, no_witness_step), ([], ["x/t2.c"]))
        with tempfile.TemporaryDirectory() as d:
            self.run_directory(d, False)
            rows, not_run, _ = score.rebuild(d)
            self.assertEqual((rows[1]["outcome"], rows[1]["answer"], not_run), ("NOT_RUN", "unknown", ["x/t2.c"]))
            self.assertEqual(score.main(["score.py", "rebuild", d, os.path.join(d, "new.tsv")]), 1)
            with self.assertRaises(FileExistsError):       # and it writes over nothing
                score.main(["score.py", "rebuild", d, os.path.join(d, "new.tsv")])

    def test_which_answers_count_under_which_rule(self):
        with tempfile.TemporaryDirectory() as d:
            rows = [score.row_of("A", f"x/t{i}.c", e, {"outcome": o, "seconds": "1", "reason": ""},
                                 {**dict.fromkeys(score.WITNESS, ""), "validation": v})
                    for i, (e, o, v) in enumerate([
                        ("true", "PROVEN_TERMINATING", "TRUE (exit 0)"), ("true", "PROVEN_TERMINATING", "UNKNOWN (exit 0)"),
                        ("false", "REFUTED_NONTERMINATING", "FALSE(TERM) (exit 0)"), ("false", "REFUTED_NONTERMINATING", ""),
                        ("true", "REFUTED_NONTERMINATING", "")])]
            scored = os.path.join(d, "scored.tsv")
            open(scored, "w").write("\t".join(score.COLUMNS) + "\n" + "".join(score.line(r) for r in rows))
            score.derive(scored, os.path.join(d, "t"))
            answers = lambda name: [r["answer"] for r in score.table(os.path.join(d, "t", name + ".tsv"))[1]]
            self.assertEqual(answers("by-verdict"), ["true", "true", "false", "false", "false"])
            # SV-COMP 2026, termination: a true needs no witness, a false a confirmed one
            self.assertEqual(answers("official-rule"), ["true", "true", "false", "unknown", "false"])   # the wrong one stays
            self.assertEqual(answers("all-validated"), ["true", "unknown", "false", "unknown", "false"])
            with self.assertRaises(FileExistsError):
                score.derive(scored, os.path.join(d, "t"))


if __name__ == "__main__":
    unittest.main()
