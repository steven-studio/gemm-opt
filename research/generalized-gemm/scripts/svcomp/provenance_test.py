#!/usr/bin/env python3
"""Tests of provenance.py and of the time measurement of benchmarks/cook_wdk/run.py.
No driver, no solver and no benchmark is needed: python3 provenance_test.py"""
import importlib.util, json, os, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, HERE)
import provenance  # noqa: E402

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
        self.assertEqual(hit, "cpu"); self.assertGreaterEqual(cpu, 1.0); self.assertLess(wall, 30)


if __name__ == "__main__":
    unittest.main()
