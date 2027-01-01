#!/usr/bin/env python3
"""Tests of provenance.py and of the time measurement of benchmarks/cook_wdk/run.py.
No driver, no solver and no benchmark is needed: python3 provenance_test.py"""
import bz2, hashlib, importlib.util, json, os, shutil, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../../../.."))
CLANG = "/usr/lib/llvm-18/bin"
sys.path.insert(0, HERE)
import provenance  # noqa: E402
import score  # noqa: E402
import validate_cpachecker as cpachecker  # noqa: E402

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

    def test_a_validation_that_did_not_run_is_not_a_validation(self):
        for said, complete in (("TRUE (exit 0)", True), ("UNKNOWN (exit 0)", True), ("TIMEOUT (CPU limit) (exit 0)", True),
                               ("NOT_LIMITED (exit 0)", False), ("no output (exit 2)", False), ("NOT_RUN (x) (exit 0)", False), ("", False)):
            with tempfile.TemporaryDirectory() as d:
                os.makedirs(os.path.join(d, "provenance"))
                json.dump({"started": "t"}, open(os.path.join(d, "provenance", "manifest.json"), "w"))
                open(os.path.join(d, "provenance", "tasks.tsv"), "w").write(
                    "subset\ttask\tanswer\tchecker_status\twitness\tvalidation\nA\tx/t.c\ttrue\tverified\tcorrectness\t" + said + "\n")
                provenance.verify(d)
                item = json.load(open(os.path.join(d, "provenance", "CHECK.json")))["items"]["9"]
                self.assertEqual("validat" not in str(item.get("missing", "")), complete, (said, item))

    def test_a_run_with_a_budget_of_the_task_has_what_each_conversion_used(self):
        head = "subset\ttask\toutcome\tcpu_seconds\twall_seconds\twall_limit\ttimed_out\tconversion_cpu_seconds\tconversion_wall_seconds\ttask_cpu_seconds\ttask_cpu_limit\n"
        for budget, line, missing in (
                (True, "A\tx/t.c\tUNKNOWN\t1.00\t1.10\t50\tno\t3.00\t3.20\t4.00\t900\n", ""),
                (True, "A\tx/t.c\tNOT_CONVERTED\t\t0.00\t\t\t3.00\t3.20\t3.00\t900\n", ""),          # refused: its time is there
                (True, "A\tx/t.c\tUNKNOWN\t1.00\t1.10\t50\tno\t\t\t\t\n", "without conversion_cpu_seconds"),
                (True, "A\tx/t.c\tUNKNOWN\t1.00\t1.10\t50\tno\t500.00\t510.00\t902.00\t900\n", "more CPU time than the limit"),
                (False, "A\tx/t.c\tUNKNOWN\t1.00\t1.10\t50\tno\t\t\t\t\n", "")):                          # a run without: not asked for
            with tempfile.TemporaryDirectory() as d:
                os.makedirs(os.path.join(d, "provenance"))
                json.dump({"started": "t", "task_limits": {"conversion_in_the_budget": budget}}, open(os.path.join(d, "provenance", "manifest.json"), "w"))
                open(os.path.join(d, "provenance", "tasks.tsv"), "w").write(head + line)
                provenance.verify(d)
                item = json.load(open(os.path.join(d, "provenance", "CHECK.json")))["items"]["8"]
                self.assertEqual(missing in str(item.get("missing", "")) if missing else "conversion" not in str(item.get("missing", "")) and "more CPU" not in str(item.get("missing", "")), True, (line, item))


class Launch(unittest.TestCase):
    """What formal_run.sh and run_termination.py refuse before anything is run or written."""

    def test_a_variable_of_the_proposers_that_was_not_set_by_the_run(self):
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run(["bash", os.path.join(HERE, "formal_run.sh"), d, os.path.join(d, "out")], capture_output=True, text=True,
                               env=dict(os.environ, GG_TERM_UNCAPPED="1"))
            self.assertEqual(p.returncode, 2)
            self.assertIn("GG_TERM_UNCAPPED", p.stdout)
            self.assertEqual(os.listdir(d), [])

    def test_a_property_file_that_is_not_the_one_named(self):
        with tempfile.TemporaryDirectory() as d:
            repo, bench = os.path.join(d, "repo"), os.path.join(d, "bench")
            for r in (repo, bench):
                os.makedirs(r)
                subprocess.run("git init -q . && git -c user.name=t -c user.email=t@t commit -q --allow-empty -m m", shell=True, cwd=r, check=True)
            os.makedirs(os.path.join(bench, "c", "properties"))
            open(os.path.join(bench, "c", "properties", "termination.prp"), "w").write("another property\n")
            head = subprocess.run(["git", "-C", bench, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
            env = {k: v for k, v in os.environ.items() if not k.startswith("GG_")}
            env.update(SV_BENCHMARKS=bench, BENCHMARK_COMMIT=head, OFFICIAL_RESULTS=d, MLIR_OPT="x", ULTIMATE_DIR=d, JAVA_BIN=d)
            p = subprocess.run(["bash", os.path.join(HERE, "formal_run.sh"), repo, os.path.join(d, "out")], capture_output=True, text=True, env=env)
            self.assertEqual(p.returncode, 2)
            self.assertIn("termination.prp has SHA-256", p.stdout)
            self.assertFalse(os.path.exists(os.path.join(d, "out")) or os.path.exists(os.path.join(d, "out.launch")))

    def formal_run(self, d, *arguments, converter=lambda text: text, stubs={}):
        """formal_run.sh on a checkout with the converter of this one, its text through converter, and mlir-opt a program that
        gives back what it reads. stubs: other files of the two checkouts and of the validator, by their paths in d."""
        svcomp, cook = ("repo/research/generalized-gemm/" + x for x in ("scripts/svcomp", "benchmarks/cook_wdk"))
        read = lambda path: open(os.path.join(HERE, path)).read()
        files = {f"{cook}/convert.py": converter(read("../../benchmarks/cook_wdk/convert.py")), f"{cook}/prelude.h": read("../../benchmarks/cook_wdk/prelude.h"),
                 f"{svcomp}/conversion.py": read("conversion.py"), "bench/c/properties/termination.prp": "the property\n", "mlir-opt": "#!/bin/sh\nexec cat\n",
                 **{path.replace("SVCOMP", svcomp): text for path, text in stubs.items()}}
        for path, text in files.items():
            path = os.path.join(d, path)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "w").write(text)
            os.chmod(path, 0o755)
        for r in ("repo", "bench"):
            subprocess.run("git init -q . && git add . && git -c user.name=t -c user.email=t@t commit -q -m m", shell=True, cwd=os.path.join(d, r), check=True)
        head = subprocess.run(["git", "-C", os.path.join(d, "bench"), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        env = {k: v for k, v in os.environ.items() if not k.startswith("GG_") and k not in ("CLANG_DIR", "SUBSETS", "TASK_MEMORY", "TASK_BUDGET")}
        env.update(SV_BENCHMARKS=os.path.join(d, "bench"), BENCHMARK_COMMIT=head, PROPERTY_SHA256=hashlib.sha256(b"the property\n").hexdigest(),
                   OFFICIAL_RESULTS=d, MLIR_OPT=os.path.join(d, "mlir-opt"), ULTIMATE_DIR=os.path.join(d, "ultimate"), JAVA_BIN=os.path.join(d, "java"))
        return subprocess.run(["bash", os.path.join(HERE, "formal_run.sh"), os.path.join(d, "repo"), os.path.join(d, "out"), *arguments],
                              capture_output=True, text=True, env=env)

    @unittest.skipUnless(os.path.exists(os.path.join(CLANG, "clang")), "no clang at " + CLANG)
    def test_the_first_line_of_a_converted_file_names_the_options_of_the_run(self):
        line = "// first.c: made by convert.py --nondet=call --pure-input=__VERIFIER_nondet_* --signed-overflow=stop --calls=inline --recursion=loop " \
               "--mutual-recursion=inline --recursion-returns=slice --recursion-stack=tabled --arrays=scalars --cells=typed --allocas=arguments, then mlir-opt --mem2reg\n"
        no_line, not_named = "is not converted with the options of the run", "the first line of a converted file does not name "
        unknown = lambda name: lambda text: text.replace(f'"--{name}"', f'"--another-{name}"')
        unnamed = lambda name: lambda text: text.replace(f'made += f" --{name}=', f'made += f" --no-{name}=')
        for arguments, converter, said, then in (
                ([], None, line, "Ultimate.py is not there"),                                     # the next thing that is looked at
                (["--limit", "1", "--convert-flag=--recursion-returns=slice"], None, line, "Ultimate.py is not there"),
                ([], unknown("mutual-recursion"), no_line, "unrecognized arguments: --mutual-recursion=inline"),      # a checkout from before the option
                ([], unknown("recursion-returns"), no_line, "unrecognized arguments: --recursion-returns=slice"),
                ([], unknown("recursion-stack"), no_line, "unrecognized arguments: --recursion-stack=tabled"),
                ([], unnamed("mutual-recursion"), not_named + "--mutual-recursion=inline", ""),
                ([], unnamed("recursion-returns"), not_named + "--recursion-returns=slice", ""),
                ([], unnamed("recursion-stack"), not_named + "--recursion-stack=tabled", ""),
                (["--convert-flag=--mutual-recursion=refuse"], None, no_line, "refused first: call i32 @even("),
                (["--convert-flag", "--recursion-returns=forward"], None, no_line, "refused first: call i32 @minus("),
                (["--convert-flag=--recursion-stack=refuse"], None, no_line, "refused first: call i32 @fib("),
                (["--convert-flag", "--recursion-stack=explicit"], None, not_named + "--recursion-stack=tabled", "--recursion-stack=explicit"),
                (["--cells", "memory"], None, not_named + "--cells=typed", ""),
                (["--limit", "1", "--signed-overflow=wrap"], None, not_named + "--signed-overflow=stop", "")):
            with self.subTest(arguments=arguments, said=said), tempfile.TemporaryDirectory() as d:
                p = self.formal_run(d, *arguments, converter=converter or (lambda text: text))
                self.assertEqual(p.returncode, 2, p.stderr)
                self.assertIn(said, p.stdout)
                self.assertIn(then, p.stdout)
                self.assertEqual(sorted(os.listdir(d)), ["bench", "mlir-opt", "repo"])            # nothing of the run was made

    @unittest.skipUnless(os.path.exists(os.path.join(CLANG, "clang")), "no clang at " + CLANG)
    def test_the_options_that_were_looked_at_are_those_of_the_run(self):
        stub = "#!/bin/sh\nexit 0\n"
        runner = "import json, os, sys\nout = sys.argv[sys.argv.index('--out') + 1]\nos.mkdir(out)\njson.dump(sys.argv, open(os.path.join(out, 'argv.json'), 'w'))\n"
        with tempfile.TemporaryDirectory() as d:
            p = self.formal_run(d, "--limit", "1", stubs={"ultimate/Ultimate.py": stub, "java/java": stub, "SVCOMP/limited.py": "", "SVCOMP/validate_uautomizer.py": "",
                                                          "SVCOMP/run_termination.py": runner})
            argv = json.load(open(os.path.join(d, "out", "argv.json")))
            first = next(l for l in p.stdout.splitlines() if "first line of a converted file: " in l).split("made by convert.py ")[1]
            for option in ("--mutual-recursion=inline", "--recursion-returns=slice", "--recursion-stack=tabled"):
                self.assertIn("--convert-flag=" + option, argv)
            for option in first.split(",")[0].split():
                if option != "--nondet=call":                                                     # run_termination.py's own
                    self.assertTrue(option in argv or "--convert-flag=" + option in argv, option)
            self.assertIn("first line of a converted file, before the start: // first.c: made by convert.py " + first + "\n",
                          open(os.path.join(d, "out.launch", "command.txt")).read())

    def test_a_validation_again_with_another_property_file(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir, new = os.path.join(d, "run"), os.path.join(d, "new")
            os.makedirs(os.path.join(run_dir, "provenance"))
            files = {"scored.tsv": "subset\ttask\n", "provenance/tasks.tsv": "subset\ttask\n", "the.prp": "the property\n", "other.prp": "another\n"}
            for name, text in files.items():
                open(os.path.join(run_dir, name), "w").write(text)
            sha = lambda name: hashlib.sha256(files[name].encode()).hexdigest()
            open(os.path.join(run_dir, "SHA256SUMS"), "w").write("".join(f"{sha(n)}  {n}\n" for n in ("scored.tsv", "provenance/tasks.tsv")))
            json.dump({"hashed_files": {"/somewhere/termination.prp": sha("the.prp")}}, open(os.path.join(run_dir, "provenance", "manifest.json"), "w"))
            p = subprocess.run([sys.executable, os.path.join(HERE, "revalidate.py"), run_dir, new, "--property", os.path.join(run_dir, "other.prp"),
                                "--validator", "true"], capture_output=True, text=True)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("not the property file the run read", p.stderr)
            self.assertFalse(os.path.exists(new))

    def test_more_memory_for_the_jobs_than_the_machine_has(self):
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.run([sys.executable, os.path.join(HERE, "run_termination.py"), "--driver", "x", "--mlir-opt", "x", "--out", os.path.join(d, "out"),
                                "--jobs", "1", "--task-memory", "100000GB", "A=" + os.path.join(d, "*.yml")], capture_output=True, text=True)
            self.assertEqual(p.returncode, 2)
            self.assertIn("the machine has", p.stderr)


# A validator with the interface of validate_uautomizer.py: says what the witness file has for its NAME.
STAND_IN = """import json, os, sys
name, witness, program, prp, model, kind, out = sys.argv[1:]
open(os.path.join(out, "limits.json"), "x").write(json.dumps({"terminated_by": "", "cpu_seconds": 1.5, "wall_seconds": 2.5, "peak_memory_bytes": 7}))
print(name, model, kind, os.path.basename(program))
print(json.load(open(witness))[name])
"""


class SecondValidator(unittest.TestCase):
    """revalidate.py --second-validator and --task, with stand-ins for both validators."""
    TASKS = {  # expected, our answer, the result in the run, what the first and the second say now
        "a": ("false", "REFUTED_NONTERMINATING", "UNKNOWN (exit 0)", "UNKNOWN", "FALSE(TERM)"),
        "b": ("false", "REFUTED_NONTERMINATING", "FALSE(TERM) (exit 0)", "FALSE(TERM)", "never asked"),
        "c": ("false", "REFUTED_NONTERMINATING", "UNKNOWN (exit 0)", "TIMEOUT (CPU limit)", "UNKNOWN"),
        "d": ("true", "PROVEN_TERMINATING", "TRUE (exit 0)", "UNKNOWN", "NOT_RUN (violation witnesses only)"),
        "e": ("true", "REFUTED_NONTERMINATING", "UNKNOWN (exit 0)", "UNKNOWN", "FALSE(TERM)"),   # our answer is wrong
        "f": ("true", "UNKNOWN", "", None, None)}

    def finished(self, d):
        """A finished run as revalidate.py reads it: one subset, six tasks, five witnesses."""
        run_dir = os.path.join(d, "run"); os.makedirs(os.path.join(run_dir, "provenance")); os.makedirs(os.path.join(run_dir, "A"))
        put = lambda path, text: open(path, "x").write(text)
        rows, tasks = [], ["\t".join(("subset", "task", "source", "source_sha256", "data_model", "witness_file"))]
        for name, (expected, outcome, before, first, second) in self.TASKS.items():
            source, witness = os.path.join(d, name + ".c"), os.path.join("A", name + ".yml") if first else ""
            put(source, name)
            kind = "" if not first else "violation" if "REFUTED" in outcome else "correctness"
            if first:
                put(os.path.join(run_dir, witness), json.dumps({"first": first, "second": second}))
            rows.append(score.row_of("A", f"x/{name}.c", expected, {"outcome": outcome, "seconds": "1", "reason": ""},
                                     {**dict.fromkeys(score.WITNESS, ""), "witness": kind, "validation": before}))
            tasks.append("\t".join(("A", f"x/{name}.c", source, provenance.sha256(source), "LP64", witness)))
        put(os.path.join(run_dir, "scored.tsv"), "\t".join(score.COLUMNS + score.WITNESS) + "\n" + "".join(score.line(r) for r in rows))
        put(os.path.join(run_dir, "provenance", "tasks.tsv"), "\n".join(tasks) + "\n")
        put(os.path.join(run_dir, "provenance", "manifest.json"), json.dumps({"git": {"repository": {"commit": "the commit of the run"}}}))
        put(os.path.join(run_dir, "SHA256SUMS"), "".join(f"{provenance.sha256(os.path.join(run_dir, f))}  {f}\n" for f in provenance.files_of(run_dir)))
        put(os.path.join(d, "the.prp"), "the property"); put(os.path.join(d, "stand_in.py"), STAND_IN)
        return run_dir

    def again(self, d, run_dir, *flags, second=True):
        new, asks = os.path.join(d, "new"), f"{sys.executable} {os.path.join(d, 'stand_in.py')} "
        before = {f: provenance.sha256(os.path.join(run_dir, f)) for f in provenance.files_of(run_dir)}
        p = subprocess.run([sys.executable, os.path.join(HERE, "revalidate.py"), run_dir, new, "--property", os.path.join(d, "the.prp"), "--jobs", "1", "--cores", "1",
                            "--validator", asks + "first", *(["--second-validator", asks + "second"] if second else []), *flags], capture_output=True, text=True)
        self.assertEqual({f: provenance.sha256(os.path.join(run_dir, f)) for f in provenance.files_of(run_dir)}, before)   # the run is only read
        return new, p

    def test_the_second_is_asked_where_the_first_does_not_confirm(self):
        with tempfile.TemporaryDirectory() as d:
            new, p = self.again(d, self.finished(d))
            self.assertEqual(p.returncode, 0, p.stderr)
            head, rows = score.table(os.path.join(new, "validations.tsv"))
            self.assertEqual([(r["task"][2], r["in_the_run"], r["now"], r["second_now"], r["confirmed_by"]) for r in rows], [
                ("a", "UNKNOWN (exit 0)", "UNKNOWN (exit 0)", "FALSE(TERM) (exit 0)", "the second"), ("b", "FALSE(TERM) (exit 0)", "FALSE(TERM) (exit 0)", "", "the first"),
                ("c", "UNKNOWN (exit 0)", "TIMEOUT (CPU limit) (exit 0)", "UNKNOWN (exit 0)", "none"),
                ("d", "TRUE (exit 0)", "UNKNOWN (exit 0)", "NOT_RUN (violation witnesses only) (exit 0)", "none"), ("e", "UNKNOWN (exit 0)", "UNKNOWN (exit 0)", "FALSE(TERM) (exit 0)", "the second")])
            self.assertEqual([(r["cpu_seconds"], r["second_cpu_seconds"]) for r in rows], [("1.5", "1.5"), ("1.5", "")] + [("1.5", "1.5")] * 3)
            self.assertEqual(sorted(n for n in os.listdir(os.path.join(new, "A")) if n.endswith(".second-validation")), [n + ".second-validation" for n in "acde"])
            said = open(os.path.join(new, "A", "a.second-validation.txt")).read()
            self.assertIn("second LP64 violation a.c\nFALSE(TERM)\n", said)
            head, rows = score.table(os.path.join(new, "scored.tsv"))
            self.assertEqual(head, score.COLUMNS + score.WITNESS + ["second_validation"])
            self.assertEqual([r["second_validation"] for r in rows], ["FALSE(TERM) (exit 0)", "", "UNKNOWN (exit 0)", "NOT_RUN (violation witnesses only) (exit 0)", "FALSE(TERM) (exit 0)", ""])
            record = json.load(open(os.path.join(new, "revalidation.json")))
            self.assertEqual((record["validator"][-1], record["second_validator"][-1], record["tasks"], record["witnesses"]), ("first", "second", None, 5))
            self.assertEqual(provenance.check_sums(new)[1], [])
            # one confirmation is enough, and it takes no penalty away: a is counted, c is not, and the wrong answer e stays
            score.derive(os.path.join(new, "scored.tsv"), os.path.join(d, "t"))
            answers = [r["answer"] for r in score.table(os.path.join(d, "t", "official-rule.tsv"))[1]]
            self.assertEqual(answers, ["false", "false", "unknown", "true", "false", "unknown"])
            self.assertIn("witnesses the second validator confirmed and the first did not: {'correct false': 1, 'wrong false': 1}\n",
                          open(os.path.join(d, "t", "summary.txt")).read())

    def test_without_a_second_validator_the_tables_are_as_they_were(self):
        with tempfile.TemporaryDirectory() as d:
            new, p = self.again(d, self.finished(d), second=False)
            self.assertEqual(p.returncode, 0, p.stderr)
            head, rows = score.table(os.path.join(new, "validations.tsv"))
            self.assertEqual(head, ["subset", "task", "witness", "in_the_run", "now", "ended_by", "cpu_seconds", "wall_seconds", "peak_memory_bytes", "cpus"])
            head, rows = score.table(os.path.join(new, "scored.tsv"))
            self.assertEqual(head, score.COLUMNS + score.WITNESS)
            self.assertEqual([r["validation"] for r in rows], ["UNKNOWN (exit 0)", "FALSE(TERM) (exit 0)", "TIMEOUT (CPU limit) (exit 0)", "UNKNOWN (exit 0)", "UNKNOWN (exit 0)", ""])

    def test_the_witnesses_of_some_tasks(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir = self.finished(d)
            new, p = self.again(d, run_dir, "--task", "x/a.c", "--task", "x/c.c")
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual([r["task"] for r in score.table(os.path.join(new, "validations.tsv"))[1]], ["x/a.c", "x/c.c"])
            rows, old = score.table(os.path.join(new, "scored.tsv"))[1], score.table(os.path.join(run_dir, "scored.tsv"))[1]
            self.assertEqual([r["validation"] for r in rows], ["UNKNOWN (exit 0)", "FALSE(TERM) (exit 0)", "TIMEOUT (CPU limit) (exit 0)", "TRUE (exit 0)", "UNKNOWN (exit 0)", ""])
            self.assertEqual([r["second_validation"] for r in rows], ["FALSE(TERM) (exit 0)", "", "UNKNOWN (exit 0)", "", "", ""])
            for r, o in zip(rows, old):
                if r["task"] not in ("x/a.c", "x/c.c"):
                    self.assertEqual({k: r[k] for k in o}, o)                     # the rows of the others are those of the run
            self.assertEqual(json.load(open(os.path.join(new, "revalidation.json")))["tasks"], ["x/a.c", "x/c.c"])

    def test_what_it_refuses_before_it_makes_a_directory(self):
        with tempfile.TemporaryDirectory() as d:
            run_dir = self.finished(d)
            os.makedirs(os.path.join(d, "other")); shutil.copy(os.path.join(d, "stand_in.py"), os.path.join(d, "other"))
            for flags, why in ((["--task", "x/no-such.c"], "has no witness for: x/no-such.c"), (["--task", "x/f.c"], "has no witness for: x/f.c"),
                               (["--task", "x/a.c", "--limit", "1"], "--limit or --task, not both"),
                               (["--second-validator", f"{sys.executable} {os.path.join(d, 'other', 'stand_in.py')} second"], "two scripts of one name")):
                new, p = self.again(d, run_dir, *flags)
                self.assertNotEqual(p.returncode, 0); self.assertIn(why, p.stderr)
                self.assertFalse(os.path.exists(new))

    def test_what_cpachecker_prints(self):   # lines of CPAchecker 4.2.2, 2027-01-01, the paths shortened
        loads = "Loading analysis {} from file /c/config/components/violationWitnessValidation-termination-{}.properties ... (RestartAlgorithm.run, INFO)\n"
        result = "\nVerification result: FALSE. Property violation (termination) found by chosen configuration.\n"
        text = loads.format(1, "to-reachability") + loads.format(2, "inspection") + loads.format(3, "replay")
        self.assertEqual((cpachecker.result_of(text + result), cpachecker.step_of(text + result)), ("FALSE(TERM)", "step 3, violationWitnessValidation-termination-replay"))
        self.assertEqual((cpachecker.result_of(text), cpachecker.step_of("")), ("NO_RESULT", "no step named"))
        self.assertEqual(cpachecker.result_of("a line that says Verification result: FALSE. Property violation (termination)\n"), "NO_RESULT")

    def test_the_hash_of_an_installation_is_of_every_file_and_its_name(self):
        with tempfile.TemporaryDirectory() as outside:
            d = os.path.join(outside, "tree"); os.makedirs(os.path.join(d, "lib"))
            for name in ("a", "../same-as-a", "lib/b"):
                open(os.path.join(d, name), "w").write("2" if name == "lib/b" else "1")
            lines = "".join(f"{hashlib.sha256(text).hexdigest()}  {name}\n" for text, name in ((b"1", "a"), (b"2", "lib/b")))
            files, first = cpachecker.tree(d)
            self.assertEqual((files, first), (2, hashlib.sha256(lines.encode()).hexdigest()))
            by_hand = subprocess.run("find . -type f -printf '%P\\n' | LC_ALL=C sort | xargs -d '\\n' sha256sum | sha256sum", shell=True, cwd=d, capture_output=True, text=True)
            self.assertEqual(by_hand.stdout.split()[0], first)                       # the command its head gives
            seen = {first}
            for change in (lambda: (os.remove(os.path.join(d, "a")), os.symlink("../same-as-a", os.path.join(d, "a"))),  # a link is not the file it points to
                           lambda: os.rename(os.path.join(d, "a"), os.path.join(d, "c")), lambda: open(os.path.join(d, "lib", "b"), "w").write("3"),
                           lambda: os.remove(os.path.join(d, "lib", "b"))):
                change(); seen.add(cpachecker.tree(d)[1])
            self.assertEqual(len(seen), 5)


class Sums(unittest.TestCase):
    def run_directory(self, d):
        os.makedirs(os.path.join(d, "provenance")); os.makedirs(os.path.join(d, "A"))
        for rel, text in (("scored.tsv", "s\n"), ("A/results.tsv", "r\n"), ("provenance/manifest.json", "{}\n")):
            open(os.path.join(d, rel), "w").write(text)
        lines = [f"{provenance.sha256(os.path.join(d, rel))}  {rel}\n" for rel in provenance.files_of(d)]
        open(os.path.join(d, "SHA256SUMS"), "w").write("".join(lines))

    def item10(self, d, record=True):
        formal, text = provenance.verify(d, record)
        return text.split("\n11 ")[0].split("\n10 ")[1]

    def test_every_listed_file_is_hashed_again(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_directory(d)
            self.assertEqual(provenance.check_sums(d), (3, []))
            self.assertIn("SHA256SUMS: 3 files hashed again, all as listed", provenance.verify(d)[1])
            open(os.path.join(d, "A/results.tsv"), "w").write("R\n")          # same length, another content
            self.assertIn("1 files differ from SHA256SUMS: A/results.tsv", self.item10(d))
            self.assertNotIn("all as listed", provenance.verify(d)[1])
            self.assertFalse(provenance.verify(d)[0])

    def test_a_file_that_is_gone_and_a_file_that_is_not_listed(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_directory(d)
            os.remove(os.path.join(d, "scored.tsv"))
            open(os.path.join(d, "A/added-later.tsv"), "w").write("x\n")
            text = self.item10(d)
            self.assertIn("1 files of SHA256SUMS are gone: scored.tsv", text)
            self.assertIn("1 files are not in SHA256SUMS: A/added-later.tsv", text)

    def test_the_check_files_are_hashed_too_and_a_read_only_check_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_directory(d)
            before = sorted(provenance.files_of(d))
            self.item10(d, record=False)
            self.assertEqual(sorted(provenance.files_of(d)), before)           # --read-only: the directory is as it was
            self.assertEqual(subprocess.run([sys.executable, os.path.join(HERE, "provenance.py"), "verify", d, "--read-only"],
                                            capture_output=True).returncode, 1)   # not formal: no item but the sums
            self.assertEqual(sorted(provenance.files_of(d)), before)
            provenance.verify(d)
            listed = dict(l.strip().split("  ")[::-1] for l in open(os.path.join(d, "provenance", "CHECK.sha256")))
            self.assertEqual(sorted(listed), ["SHA256SUMS", "provenance/CHECK.json", "provenance/CHECK.txt"])
            for rel, h in listed.items():
                self.assertEqual(provenance.sha256(os.path.join(d, rel)), h)
            self.assertEqual(provenance.check_sums(d), (3, []))                # and they are not "files not listed"


class Times(unittest.TestCase):
    def go(self, code, wall, cpu):
        with tempfile.TemporaryDirectory() as d:
            return run.measured([sys.executable, "-c", code], wall, cpu, os.path.join(d, "o"), os.path.join(d, "e"))

    def test_cpu_time_and_wall_time_are_two_numbers(self):
        code, wall, cpu, hit, _ = self.go("import time; time.sleep(1.0)", 30, 0)
        self.assertEqual((code, hit), (0, ""))
        self.assertGreaterEqual(wall, 1.0)
        self.assertLess(cpu, 0.9)      # asleep: wall time passes, CPU time does not

    def test_the_wall_limit(self):
        code, wall, cpu, hit, _ = self.go("import time; time.sleep(30)", 0.5, 0)
        self.assertEqual(hit, "wall"); self.assertLess(wall, 10)

    def test_the_cpu_limit(self):
        code, wall, cpu, hit, _ = self.go("while True: pass", 60, 1)
        self.assertEqual(hit, "cpu"); self.assertGreaterEqual(cpu, 0.9); self.assertLess(wall, 30)

    def test_the_peak_memory_of_the_process_is_recorded(self):
        small = self.go("pass", 30, 0)[4]
        big = self.go("b = bytearray(300 << 20)\nfor i in range(0, len(b), 4096): b[i] = 1", 30, 0)[4]
        self.assertGreater(small, 1000)                 # KiB: an interpreter is some MiB
        self.assertGreaterEqual(big, 300 << 10)         # 300 MiB touched: at least that resident
        self.assertLess(small, 100 << 10)

    def test_the_column_of_the_peak_is_in_the_table_of_a_run(self):
        with tempfile.TemporaryDirectory() as d:
            mlir, out = os.path.join(d, "mlir"), os.path.join(d, "out")
            os.makedirs(mlir); open(os.path.join(mlir, "p.mlir"), "w").write("")
            driver = os.path.join(d, "driver")
            open(driver, "w").write("#!/bin/sh\necho '[{\"verdict\": \"UNKNOWN\", \"reason\": \"r\"}]'\n"); os.chmod(driver, 0o755)
            subprocess.run([sys.executable, os.path.join(HERE, "../../benchmarks/cook_wdk/run.py"), "--driver", driver,
                            "--mlir", mlir, "--out", out, "--jobs", "1"], check=True, capture_output=True)
            head, rows = score.table(os.path.join(out, "results.tsv"))
            self.assertIn("peak_rss_kb", head)
            self.assertEqual(rows[0]["outcome"], "UNKNOWN"); self.assertGreater(int(rows[0]["peak_rss_kb"]), 0)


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

    def test_a_timeout_is_named_after_the_limit_that_ended_it(self):
        row = lambda **more: score.row_of("A", "x/t.c", "true", {"outcome": "TIMEOUT", "seconds": "900", "reason": "", **more},
                                          dict.fromkeys(score.WITNESS, ""))
        self.assertEqual(row(timed_out="cpu")["bucket"], "Timeout (CPU limit)")
        self.assertEqual(row(timed_out="wall")["bucket"], "Timeout (wall limit)")
        self.assertEqual(row()["bucket"], "Timeout (which limit: not recorded)")   # not guessed
        with tempfile.TemporaryDirectory() as d:  # a record of before the field was kept with the result: read from the task's record
            self.run_directory(d, True)
            json.dump({"result": {"outcome": "TIMEOUT", "seconds": "900.00", "reason": ""}, "witness": dict.fromkeys(score.WITNESS, ""),
                       "record": {"timed_out": "cpu"}}, open(os.path.join(d, "A", "done", "t2.json"), "w"))
            self.assertEqual(score.rebuild(d)[0][1]["bucket"], "Timeout (CPU limit)")

    def test_the_ranking_says_which_table_it_was_given(self):
        import bz2
        with tempfile.TemporaryDirectory() as d:
            official = os.path.join(d, "official"); os.makedirs(official)
            for cat in ("BitVectors", "MainControlFlow", "MainHeap", "Other"):
                with bz2.open(os.path.join(official, f"tool.2026.results.SV-COMP26_no-termination.C.termination.{cat}.xml.bz2"), "wt") as f:
                    f.write(f'<result><run name="../sv-benchmarks/c/{cat}/t.yml" expectedVerdict="false">'
                            '<column title="status" value="false(termination)"/><column title="score" value="1"/></run></result>')
            rows = [score.row_of("A", "BitVectors/t.c", "false", {"outcome": "REFUTED_NONTERMINATING", "seconds": "1", "reason": ""},
                                 dict.fromkeys(score.WITNESS, ""))]   # an answer false, no witness confirmed
            scored = os.path.join(d, "scored.tsv")
            open(scored, "w").write("\t".join(score.COLUMNS) + "\n" + "".join(score.line(r) for r in rows))
            self.assertEqual(score.main(["score.py", "all", official, scored, os.path.join(d, "s")]), 0)
            text = {n: open(os.path.join(d, "s", n, "ranking-meta.txt")).read() for n in score.RULE}
            for name, said in score.RULE.items():
                self.assertIn("gemm-opt: " + said, text[name])
                for other in set(score.RULE.values()) - {said}:
                    self.assertNotIn(other, text[name])
                self.assertNotIn("no witness validated", text[name])     # the line every table used to carry
            points = lambda n: [l.split()[2] for l in text[n].splitlines() if l.split()[1:2] == ["gemm-opt*"]][0]
            self.assertEqual((points("by-verdict"), points("official-rule")), ("1", "0"))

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

    def test_the_official_files_read_are_listed_with_their_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            official = os.path.join(d, "official"); os.makedirs(official)
            xml = b'<result><run name="../sv-benchmarks/c/x/t0.yml"><column title="status" value="true"/></run></result>'
            for name in ("b.xml.bz2", "a.xml.bz2"):
                open(os.path.join(official, name), "wb").write(bz2.compress(xml))
            open(os.path.join(official, "notes.txt"), "w").write("not a result file")
            scored = os.path.join(d, "scored.tsv")
            open(scored, "w").write("\t".join(score.COLUMNS) + "\n")
            score.derive(scored, os.path.join(d, "t"), official)
            want = hashlib.sha256(bz2.compress(xml)).hexdigest()
            self.assertEqual(open(os.path.join(d, "t", "official-results.sha256")).read(),
                             f"{want}  a.xml.bz2\n{want}  b.xml.bz2\n")
            score.derive(scored, os.path.join(d, "u"))   # no official files: no such list
            self.assertFalse(os.path.exists(os.path.join(d, "u", "official-results.sha256")))


if __name__ == "__main__":
    unittest.main()
