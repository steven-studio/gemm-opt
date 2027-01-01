#!/usr/bin/env python3
"""Tests of limited.py, validate_uautomizer.py and validate_cpachecker.py: the limits hold for processes
the command starts, not for the command alone. No validator and no JVM is needed (a stand-in program
plays UAutomizer, another one CPAchecker): python3 limited_test.py

They need what limited.py needs: cgroup v2 and `systemd-run --user --scope -p Delegate=yes`.
Where that is not there the tests are SKIPPED and say so; with GG_REQUIRE_LIMITS=1 they fail
instead. A skipped test is not evidence that the limits hold on that machine."""
import importlib.util, json, os, resource, subprocess, sys, tempfile, time, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
LIMITED = os.path.join(HERE, "limited.py")
sys.path.insert(0, HERE)
import score  # noqa: E402
import validate_cpachecker as cpachecker  # noqa: E402
spec = importlib.util.spec_from_file_location("run", os.path.join(HERE, "../../benchmarks/cook_wdk/run.py"))
RUN = importlib.util.module_from_spec(spec); spec.loader.exec_module(RUN)
FORK4 = "for i in 1 2 3 4; do (while :; do :; done) & done; wait"   # four processes, each busy


def put(path, text, mode=None):
    with open(path, "w") as f:
        f.write(text)
    if mode:
        os.chmod(path, mode)


def load(path):
    return json.loads(read(path))


def read(path):
    with open(path) as f:
        return f.read()


def available():
    with tempfile.TemporaryDirectory() as d:
        p = subprocess.run([sys.executable, LIMITED, "--record", os.path.join(d, "r"), "--", "true"], capture_output=True, text=True)
        return p.returncode == 0, p.stderr.strip()


OK, WHY = available()


class Limits(unittest.TestCase):
    def setUp(self):
        if not OK:
            if os.environ.get("GG_REQUIRE_LIMITS") == "1":
                self.fail("limited.py cannot put its limits in place here: " + WHY)
            self.skipTest("NO LIMIT WAS TESTED: " + WHY)

    def go(self, flags, command, shell=True):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "out.txt")
            p = subprocess.run([sys.executable, LIMITED, "--record", os.path.join(d, "r.json"), "--stdout", out, *flags, "--",
                                *(["bash", "-c", command] if shell else command)], capture_output=True, text=True)
            r = load(os.path.join(d, "r.json")) if os.path.exists(os.path.join(d, "r.json")) else None
            text = ""
            if os.path.exists(out):
                with open(out) as f:
                    text = f.read()
            return p.returncode, r, text

    def test_the_cpu_limit_is_of_the_whole_tree(self):
        code, r, _ = self.go(["--cpu", "2"], FORK4)
        self.assertEqual((code, r["terminated_by"]), (124, "cpu"))
        self.assertGreaterEqual(r["cpu_seconds"], 2.0)
        self.assertLess(r["cpu_seconds"], 2.6)            # four processes, read every 50 ms: ended just after 2 s in all
        self.assertGreaterEqual(r["peak_processes"], 5)

    def test_what_a_limit_of_one_process_lets_the_same_tree_use(self):
        """RLIMIT_CPU (`ulimit -t`), the limit the validator had before: each of the four has 2 s of its own."""
        before = resource.getrusage(resource.RUSAGE_CHILDREN)
        subprocess.run(["timeout", "-k", "1", "5", "bash", "-c", FORK4], preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_CPU, (2, 2)))
        after = resource.getrusage(resource.RUSAGE_CHILDREN)
        self.assertGreater(after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime, 3.0)   # more than the "limit" of 2

    def test_a_process_left_behind_is_counted_and_ended(self):
        mark = f"gg-limited-test-{os.getpid()}-{time.time_ns()}"
        code, r, _ = self.go(["--cpu", "30"], f"(setsid bash -c 'exec -a {mark} sleep 300' &) ; sleep 0.3; exit 0")
        self.assertEqual((code, r["exit"], r["terminated_by"]), (0, 0, ""))
        self.assertGreaterEqual(r["peak_processes"], 2)
        self.assertNotEqual(subprocess.run(["pgrep", "-f", mark], capture_output=True).returncode, 0)   # no such process is left

    def test_two_cores_are_two_cores_for_all_of_them(self):
        code, r, out = self.go(["--cores", "2", "--wall", "2"], "nproc; " + FORK4)
        self.assertEqual(r["terminated_by"], "wall")
        self.assertEqual(out.split()[0], "2")                               # the affinity the command sees
        self.assertLess(r["cpu_seconds"], 2 * r["wall_seconds"] * 1.1)
        self.assertEqual(r["enforcement"]["cpu.max"], "200000 100000")

    def test_two_cores_hold_when_the_program_widens_its_affinity(self):
        if os.cpu_count() < 4:
            self.skipTest("fewer than 4 CPUs: nothing to widen to")
        widen = "import os; os.sched_setaffinity(0, range(os.cpu_count())); print(len(os.sched_getaffinity(0)), flush=True)\n" \
                "for _ in range(3):\n    if os.fork() == 0: break\nwhile True: pass\n"
        code, r, out = self.go(["--cores", "2", "--wall", "2"], [sys.executable, "-c", widen], shell=False)
        self.assertEqual(int(out.split()[0]), os.cpu_count())               # it did widen: the affinity is not the limit
        self.assertLess(r["cpu_seconds"], 2 * r["wall_seconds"] * 1.1)      # the quota of the group is
        self.assertGreater(r["throttled_usec"], 0)

    def test_the_memory_limit_is_of_the_whole_tree(self):
        take = "b = bytearray({} << 20)\nfor i in range(0, len(b), 4096): b[i] = 1\nprint('took', len(b) >> 20)\n"
        code, r, out = self.go(["--memory", "100MiB"], f"{sys.executable} -c \"{take.format(60)}\" & {sys.executable} -c \"{take.format(60)}\" & wait")
        self.assertEqual((code, r["terminated_by"]), (124, "memory"))       # 60 + 60 in two children: over 100 together
        self.assertLessEqual(r["peak_memory_bytes"], 100 << 20)
        self.assertEqual(r["enforcement"]["memory.swap.max"], "0")
        code, r, out = self.go(["--memory", "200MiB"], f"{sys.executable} -c \"{take.format(60)}\"")
        self.assertEqual((code, r["terminated_by"]), (0, ""))
        self.assertIn("took 60", out)
        self.assertGreaterEqual(r["peak_memory_bytes"], 60 << 20)           # and the peak is recorded
        self.assertLess(r["peak_memory_bytes"], 200 << 20)

    def test_the_exit_code_and_a_record_written_once(self):
        with tempfile.TemporaryDirectory() as d:
            record = os.path.join(d, "r.json")
            self.assertEqual(subprocess.run([sys.executable, LIMITED, "--record", record, "--", "bash", "-c", "exit 7"]).returncode, 7)
            first = load(record)
            again = subprocess.run([sys.executable, LIMITED, "--record", record, "--", "touch", os.path.join(d, "ran")], capture_output=True)
            self.assertNotEqual(again.returncode, 0)
            self.assertFalse(os.path.exists(os.path.join(d, "ran")))       # and the command was not run
            self.assertEqual(load(record), first)


class Validator(unittest.TestCase):
    """validate_uautomizer.py with a stand-in for Ultimate.py."""
    setUp = Limits.setUp

    def validate(self, body, kind="correctness", flags=(), before=None, installed=True):
        with tempfile.TemporaryDirectory() as d:
            ultimate = os.path.join(d, "u"); os.makedirs(ultimate); os.makedirs(os.path.join(d, "java"))
            put(os.path.join(d, "java", "java"), "", 0o755)
            if installed:
                put(os.path.join(ultimate, "Ultimate.py"), "#!/bin/bash\n" + body, 0o755)
            for f in ("w.yml", "p.c", "t.prp"):
                put(os.path.join(d, f), "")
            if before:
                before(os.path.join(d, "out"))
            p = subprocess.run([sys.executable, os.path.join(HERE, "validate_uautomizer.py"), "--ultimate", ultimate, "--java-bin", os.path.join(d, "java"),
                                *flags, os.path.join(d, "w.yml"), os.path.join(d, "p.c"), os.path.join(d, "t.prp"), "LP64", kind, os.path.join(d, "out")],
                               capture_output=True, text=True)
            record = os.path.join(d, "out", "limits.json")
            return p.stdout.strip().splitlines(), load(record) if os.path.exists(record) and not before else None

    def test_what_an_earlier_validation_left_is_not_a_result(self):
        def earlier(out):  # a directory that already holds a record and a confirming output
            os.makedirs(out)
            put(os.path.join(out, "limits.json"), json.dumps({"terminated_by": "", "cpu_seconds": 1, "wall_seconds": 1, "peak_memory_bytes": 1, "exit": 0}))
            put(os.path.join(out, "output.txt"), "Result:\nTRUE\n")
        lines, _ = self.validate("echo 'Result:'; echo 'UNKNOWN'\n", before=earlier)
        self.assertTrue(lines[-1].startswith("NOT_RUN"), lines)

    def test_a_validator_that_is_not_there_validates_nothing(self):
        lines, record = self.validate("", installed=False)
        self.assertTrue(lines[-1].startswith("NOT_RUN"), lines)
        self.assertIsNone(record)

    def test_no_result_of_these_confirms_a_witness(self):
        for said in ("TIMEOUT (CPU limit) (exit 0)", "TIMEOUT (wall limit) (exit 0)", "OUT_OF_MEMORY (exit 0)", "NOT_LIMITED (exit 0)",
                     "NO_RESULT (exit 0)", "NOT_RUN (the directory of the validation is not new) (exit 0)", "no output (exit 2)", ""):
            for answer in ("true", "false"):
                self.assertFalse(said.startswith(score.CONFIRMED[answer]), (said, answer))

    def test_a_result_within_the_limits_is_reported(self):
        lines, r = self.validate("echo 'Result:'; echo 'TRUE'\n")
        self.assertEqual(lines[-1], "TRUE")
        self.assertEqual(r["limits"], {"cpu_seconds": 300.0, "wall_seconds": 600.0, "memory_bytes": 7000000000, "cores": 2})
        self.assertEqual(self.validate("echo 'Result:'; echo 'FALSE(TERM)'\n", "violation")[1]["limits"]["cpu_seconds"], 90.0)

    def test_a_result_printed_by_a_run_over_the_cpu_limit_is_not_a_result(self):
        # prints TRUE, then its children go on past the limit: as a validator whose tree used more CPU time than allowed
        lines, r = self.validate("echo 'Result:'; echo 'TRUE'\n" + FORK4 + "\n", flags=["--correctness-cpu", "1"])
        self.assertEqual(lines[-1], "TIMEOUT (CPU limit)")
        self.assertEqual(r["terminated_by"], "cpu")
        self.assertIn("ended by: cpu", lines[0])

    def test_over_the_memory_limit(self):
        lines, r = self.validate(f"echo 'Result:'; echo 'TRUE'\n{sys.executable} -c 'b = bytearray(300 << 20)\nfor i in range(0, len(b), 4096): b[i] = 1'\n",
                                 flags=["--memory", "100MiB"])
        self.assertEqual(lines[-1], "OUT_OF_MEMORY")

    def test_no_result(self):
        self.assertEqual(self.validate("echo nothing\n")[0][-1], "NO_RESULT")


class Cpachecker(unittest.TestCase):
    """validate_cpachecker.py with a stand-in for CPAchecker. What it prints is a line of CPAchecker 4.2.2."""
    setUp = Limits.setUp
    CONFIRMS = "echo 'Verification result: FALSE. Property violation (termination) found by chosen configuration.'\n"

    def install(self, d, body):
        """The stand-in in d/cpachecker, and the start of a command that knows it by its hash."""
        tool, java = os.path.join(d, "cpachecker"), os.path.join(d, "java")
        os.makedirs(os.path.join(tool, "bin")); os.makedirs(java)
        put(os.path.join(java, "java"), "#!/bin/sh\necho a stand-in for java\n", 0o755)
        put(os.path.join(tool, "bin", "cpachecker"), "#!/bin/bash\n" + body, 0o755)
        return tool, [sys.executable, os.path.join(HERE, "validate_cpachecker.py"), "--cpachecker", tool, "--java-bin", java,
                      "--release-sha256", cpachecker.tree(tool)[1]]

    def validate(self, body, *flags, kind="violation", model="LP64", before=lambda tool, out: None):
        """(the lines it prints, the record of the limits, what the stand-in printed)"""
        with tempfile.TemporaryDirectory() as d:
            tool, command = self.install(d, body)
            files, out = [os.path.join(d, f) for f in ("w.yml", "p.c", "t.prp")], os.path.join(d, "out")
            for f in files:
                put(f, "")
            before(tool, out)
            left = sorted(os.listdir(out)) if os.path.exists(out) else []
            p = subprocess.run(command + [*flags, *files, model, kind, out], capture_output=True, text=True)
            record, output = os.path.join(out, "limits.json"), os.path.join(out, "output.txt")
            new = os.path.exists(record) and not left
            return p.stdout.strip().splitlines(), load(record) if new else None, read(output) if new else ""

    def test_a_confirmation_within_the_limits_of_the_competition(self):
        lines, r, printed = self.validate("echo \"$JAVA $@\"\n" + self.CONFIRMS)
        self.assertEqual(lines[-1], "FALSE(TERM)")
        self.assertEqual(r["limits"], {"cpu_seconds": 90.0, "wall_seconds": 180.0, "memory_bytes": 7000000000, "cores": 2})
        for said in ("/java/java --violation-witness-validation ", " --witness /", "/w.yml --timelimit 90s ", "/t.prp --64 /", "/p.c\n"):
            self.assertIn(said, printed)
        self.assertIn(" --32 ", self.validate("echo \"$@\"\n", model="ILP32")[2])

    def test_another_installation_is_not_run(self):
        changes = (lambda tool, out: put(os.path.join(tool, "added"), ""), lambda tool, out: os.remove(os.path.join(tool, "bin", "cpachecker")),
                   lambda tool, out: put(os.path.join(tool, "bin", "cpachecker"), "#!/bin/bash\n" + self.CONFIRMS + "# changed\n", 0o755))
        for before in changes:
            lines, record, _ = self.validate(self.CONFIRMS, before=before)
            self.assertTrue(lines[-1].startswith("NOT_RUN ("), lines)
            self.assertIsNone(record)

    def test_what_an_earlier_validation_left_is_not_a_result(self):
        def earlier(tool, out):
            os.makedirs(out); put(os.path.join(out, "output.txt"), "Verification result: FALSE. Property violation (termination) found\n")
        self.assertEqual(self.validate("echo 'Verification result: UNKNOWN, incomplete analysis.'\n", before=earlier)[0][-1],
                         "NOT_RUN (the directory of the validation is not new)")

    def test_a_correctness_witness_is_not_given_to_it(self):
        self.assertTrue(self.validate("echo 'Verification result: TRUE. No property violation found.'\n", kind="correctness")[0][-1].startswith("NOT_RUN ("))

    def test_a_result_printed_by_a_run_over_a_limit_is_not_a_result(self):
        lines, r, _ = self.validate(self.CONFIRMS + FORK4 + "\n", "--cpu", "1")
        self.assertEqual((lines[-1], r["terminated_by"]), ("TIMEOUT (CPU limit)", "cpu"))
        grows = f"{sys.executable} -c 'b = bytearray(300 << 20)\nfor i in range(0, len(b), 4096): b[i] = 1'\n"
        self.assertEqual(self.validate(self.CONFIRMS + grows, "--memory", "100MiB")[0][-1], "OUT_OF_MEMORY")

    def test_what_it_says_and_what_confirms(self):
        for said, result in (("TRUE. No property violation found by chosen configuration.", "TRUE"), ("UNKNOWN, incomplete analysis.", "UNKNOWN"),
                             ("FALSE. Property violation (unreach-call) found by chosen configuration.",
                              "FALSE, of another property:. Property violation (unreach-call) found by chosen configuration."), (None, "NO_RESULT")):
            last = self.validate(f"echo 'Verification result: {said}'\n" if said else "echo nothing\n")[0][-1]
            self.assertEqual(last, result)
            self.assertFalse(score.confirmed({"answer": "false", "validation": "", "second_validation": last + " (exit 0)"}))

    def test_describe_says_whether_it_is_the_release(self):
        with tempfile.TemporaryDirectory() as d:
            tool, command = self.install(d, "echo 'CPAchecker 4.2.2 (a stand-in)'\n")
            p = subprocess.run(command + ["describe"], capture_output=True, text=True)
            said = json.loads(p.stdout)
            self.assertEqual((p.returncode, said["files"], said["is_the_release_expected"]), (0, 1, True))
            p = subprocess.run(command[:-2] + ["describe"], capture_output=True, text=True)   # compared with the real release
            self.assertEqual((p.returncode, json.loads(p.stdout)["sha256_expected"]), (1, cpachecker.RELEASE))


class Tasks(unittest.TestCase):
    """benchmarks/cook_wdk/run.py --limiter: an analysis in a group of its own."""
    setUp = Limits.setUp

    def go(self, code, wall=60, cpu=0, memory="1GiB", cpus="0", limiter=LIMITED):
        with tempfile.TemporaryDirectory() as d:
            return RUN.limited(["bash", "-c", code], wall, cpu, os.path.join(d, "o"), os.path.join(d, "e"), limiter, memory, cpus)

    def test_the_cpu_limit_is_that_of_the_tree(self):
        code, wall, cpu, hit, peak = self.go("for i in 1 2; do (while :; do :; done) & done; wait", cpu=2, cpus="0,1")
        self.assertEqual(hit, "cpu")
        self.assertGreaterEqual(cpu, 2.0); self.assertLess(cpu, 2.5)   # two children, one budget
        self.assertLess(wall, 10)

    def test_the_memory_limit_and_the_peak(self):
        big = f"{sys.executable} -c 'b = bytearray(300 << 20)\nfor i in range(0, len(b), 4096): b[i] = 1'"
        self.assertEqual(self.go(big, memory="100MiB")[3], "memory")
        code, wall, cpu, hit, peak = self.go(big, memory="1GiB")
        self.assertEqual((code, hit), (0, ""))
        self.assertGreaterEqual(peak, 300 << 10)   # KiB, of the group

    def test_the_exit_code_of_the_command(self):
        self.assertEqual(self.go("exit 7")[:1] + self.go("exit 7")[3:4], (7, ""))

    def test_no_record_is_not_a_result(self):
        # a limiter that puts no limit in place and writes no record: the task is not an answer
        with tempfile.TemporaryDirectory() as d:
            fake = os.path.join(d, "fake.py"); put(fake, "import sys; sys.exit(125)\n")
            self.assertEqual(self.go("true", limiter=fake)[3], "not limited")

    def test_a_run_names_what_ended_each_program(self):
        with tempfile.TemporaryDirectory() as d:
            mlir, out = os.path.join(d, "mlir"), os.path.join(d, "out")
            os.makedirs(mlir)
            for name in ("fits", "grows"):
                put(os.path.join(mlir, name + ".mlir"), "")
            driver = os.path.join(d, "driver")
            put(driver, "#!/bin/sh\ncase $1 in *grows*) exec " + sys.executable + " -c 'b = bytearray(300 << 20)\nfor i in range(0, len(b), 4096): b[i] = 1';; esac\n"
                        "echo '[{\"verdict\": \"PROVEN_TERMINATING\", \"reason\": \"r\"}]'\n", 0o755)
            subprocess.run([sys.executable, os.path.join(HERE, "../../benchmarks/cook_wdk/run.py"), "--driver", driver, "--mlir", mlir,
                            "--out", out, "--jobs", "2", "--limiter", LIMITED, "--memory", "100MiB", "--cores", "1"],
                           check=True, capture_output=True)
            head, rows = score.table(os.path.join(out, "results.tsv"))
            got = {r["name"]: r for r in rows}
            self.assertEqual((got["fits"]["outcome"], got["fits"]["timed_out"]), ("PROVEN_TERMINATING", "no"))
            self.assertGreater(int(got["fits"]["peak_rss_kb"]), 0)
            self.assertEqual((got["grows"]["outcome"], got["grows"]["timed_out"]), ("OUT_OF_MEMORY", "memory"))
            row = score.row_of("A", "x/grows.c", "true", got["grows"], dict.fromkeys(score.WITNESS, ""))
            self.assertEqual((row["answer"], row["bucket"]), ("unknown", "Out of memory (memory limit)"))
            self.assertTrue(os.path.exists(os.path.join(out, "raw", "fits.json.limits.json")))
            # more jobs than CPUs for them: refused before anything runs
            p = subprocess.run([sys.executable, os.path.join(HERE, "../../benchmarks/cook_wdk/run.py"), "--driver", driver, "--mlir", mlir,
                                "--out", os.path.join(d, "out2"), "--jobs", "64", "--limiter", LIMITED, "--cores", "64"], capture_output=True, text=True)
            self.assertEqual(p.returncode, 2); self.assertIn("CPUs", p.stderr)


# A converter with the interface of benchmarks/cook_wdk/convert.py (run, main, --out, files, conversion.tsv), and
# nothing of its work: what a file does is in its name.
FAKE = """import argparse, os, subprocess, sys
def run(cmd):
    return cmd
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out"); ap.add_argument("--flag", default="its default"); ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "conversion.tsv"), "w") as log:
        log.write("file\\tfunction\\tstatus\\tparameters\\tnotes\\n")
        for path in a.files:
            base = os.path.splitext(os.path.basename(path))[0]
            if "spins" in base:      # as a conversion that does not end: a child and itself, both busy
                subprocess.Popen([sys.executable, "-c", "while True: pass"])
                while True: pass
            if "grows" in base:
                b = bytearray(300 << 20)
                for i in range(0, len(b), 4096): b[i] = 1
            if "breaks" in base:
                raise RuntimeError("an error of the converter")
            if "refused" in base:
                log.write(f"{base}\\t\\trefused\\t\\tnot a program of the scope\\n"); continue
            if "burns" in base:      # two seconds of CPU time, then converted
                import time
                while time.process_time() < 2.0: pass
            with open(os.path.join(a.out, base + ".mlir"), "w") as f:
                f.write("// " + " ".join(run(["clang", "--target=the-converters-own"])) + "\\n")
            log.write(f"{base}\\tf\\tconverted\\t0\\ta note\\n")
"""


class Budget(unittest.TestCase):
    """run_termination.py --task-budget: the conversion of a task under the limits of the task (conversion.py),
    and its analysis with what the conversion left (run.py --used)."""
    setUp = Limits.setUp

    def convert(self, d, name, cpu=30, wall=60, memory="1GiB"):
        spec = importlib.util.spec_from_file_location("conversion", os.path.join(HERE, "conversion.py"))
        conversion = importlib.util.module_from_spec(spec); spec.loader.exec_module(conversion)
        fake = os.path.join(d, "fake_convert.py")
        if not os.path.exists(fake):
            put(fake, FAKE)
        source = os.path.join(d, name + ".c"); put(source, "")
        return conversion.one(source, ["--flag", "given"], os.path.join(d, "work-" + name), target="the-tasks-own",
                              converter=fake, limiter=LIMITED, cpu=cpu, wall=wall, memory=memory, cpus="0,1")

    def test_a_conversion_is_ended_at_the_cpu_limit_of_the_task(self):
        with tempfile.TemporaryDirectory() as d:
            start = time.monotonic()
            c = self.convert(d, "spins", cpu=2)
            self.assertEqual((c["status"], c["ended_by"], c["mlir"]), ("timeout", "cpu", ""))
            self.assertGreaterEqual(float(c["cpu_seconds"]), 2.0); self.assertLess(float(c["cpu_seconds"]), 2.5)  # of the tree
            self.assertLess(time.monotonic() - start, 10)
            self.assertIn("conversion: ended at the limit of CPU time (2 s)", c["note"])
            self.assertEqual(c["effective"]["flag"], "given")   # what it parsed is kept, though it did not end
            self.assertEqual(subprocess.run(["pgrep", "-f", "while True: pass"], capture_output=True).returncode, 1)  # the child, too
            # the wall limit and the memory limit are the task's, too
            c = self.convert(d, "spins2", cpu=30, wall=2)
            self.assertEqual((c["status"], c["ended_by"]), ("timeout", "wall"))
            c = self.convert(d, "grows", memory="100MiB")
            self.assertEqual((c["status"], c["ended_by"]), ("memory", "memory"))

    def test_a_conversion_that_ends_by_itself(self):
        with tempfile.TemporaryDirectory() as d:
            c = self.convert(d, "fine")
            self.assertEqual((c["status"], c["note"], c["ended_by"]), ("converted", "a note", ""))
            with open(c["mlir"]) as f:
                self.assertEqual(f.read(), "// clang --target=the-tasks-own\n")   # the one change made from outside
            self.assertEqual(c["effective"], {"flag": "given", "out": os.path.join(d, "work-fine", "out")})
            self.assertGreater(float(c["wall_seconds"]), 0); self.assertGreater(c["peak_memory_bytes"], 0)
            self.assertTrue(os.path.exists(os.path.join(d, "work-fine", "limits.json")))
            c = self.convert(d, "refused")
            self.assertEqual((c["status"], c["note"], c["mlir"]), ("refused", "not a program of the scope", ""))
            c = self.convert(d, "breaks")   # an error of the converter is not a refusal of the program
            self.assertEqual(c["status"], "failed")
            self.assertIn("conversion failed: the converter ended with exit code 1: RuntimeError: an error of the converter", c["note"])
            row = score.row_of("A", "x/breaks.c", "true", {"outcome": "NOT_CONVERTED", "seconds": "0.00", "reason": c["note"]},
                               dict.fromkeys(score.WITNESS, ""))
            self.assertEqual(row["bucket"], "Conversion failed (the converter ended with an error)")

    def test_without_limits_nothing_is_converted(self):
        with tempfile.TemporaryDirectory() as d:
            spec = importlib.util.spec_from_file_location("conversion", os.path.join(HERE, "conversion.py"))
            conversion = importlib.util.module_from_spec(spec); spec.loader.exec_module(conversion)
            fake = os.path.join(d, "fake.py"); put(fake, "import sys; sys.exit(125)\n")
            put(os.path.join(d, "a.c"), "")
            c = conversion.one(os.path.join(d, "a.c"), [], os.path.join(d, "w"), target="t", converter="none", limiter=fake,
                               cpu=5, wall=5, memory="1GiB", cpus="0")
            self.assertEqual((c["status"], c["cpu_seconds"], c["ended_by"]), ("not limited", "", "not limited"))

    def test_the_analysis_gets_what_the_conversion_left(self):
        with tempfile.TemporaryDirectory() as d:
            mlir, out = os.path.join(d, "mlir"), os.path.join(d, "out")
            os.makedirs(mlir)
            for name in ("quick", "long", "nothing_left"):
                put(os.path.join(mlir, name + ".mlir"), "")
            driver = os.path.join(d, "driver")
            put(driver, "#!/bin/sh\ncase $1 in *long*) while :; do :; done;; esac\n"
                        "echo '[{\"verdict\": \"PROVEN_TERMINATING\", \"reason\": \"r\"}]'\n", 0o755)
            used = os.path.join(d, "used.tsv")
            put(used, "name\tstatus\tcpu_seconds\twall_seconds\nquick\tconverted\t1.25\t1.50\nlong\tconverted\t2.50\t3.00\n"
                      "nothing_left\tconverted\t3.60\t3.70\n")
            run_py = os.path.join(HERE, "../../benchmarks/cook_wdk/run.py")
            subprocess.run([sys.executable, run_py, "--driver", driver, "--mlir", mlir, "--out", out, "--jobs", "1", "--cpu", "4",
                            "--wall", "60", "--limiter", LIMITED, "--memory", "1GiB", "--cores", "1", "--used", used],
                           check=True, capture_output=True)
            got = {r["name"]: r for r in score.table(os.path.join(out, "results.tsv"))[1]}
            self.assertEqual((got["quick"]["outcome"], got["quick"]["cpu_limit"], got["quick"]["wall_limit"]), ("PROVEN_TERMINATING", "2.75", "58.5"))
            # 4 s for the task, 2.5 s of them used by the conversion: the analysis is ended at 1.5 s, not at 4 s
            self.assertEqual((got["long"]["outcome"], got["long"]["timed_out"], got["long"]["cpu_limit"]), ("TIMEOUT", "cpu", "1.5"))
            self.assertGreaterEqual(float(got["long"]["cpu_seconds"]), 1.5); self.assertLess(float(got["long"]["cpu_seconds"]), 2.0)
            self.assertLessEqual(2.50 + float(got["long"]["cpu_seconds"]), 4.5)   # conversion and analysis: the limit of the task
            # less than a second left: the analysis is not started, and that is a timeout of the task
            self.assertEqual((got["nothing_left"]["outcome"], got["nothing_left"]["timed_out"], got["nothing_left"]["cpu_seconds"]),
                             ("TIMEOUT", "cpu", "0.00"))
            self.assertIn("not started", got["nothing_left"]["reason"])
            self.assertFalse(os.path.exists(os.path.join(out, "raw", "nothing_left.json.limits.json")))
            # a program with no line of what its conversion used is not analysed with a whole budget
            put(os.path.join(mlir, "unknown.mlir"), "")
            p = subprocess.run([sys.executable, run_py, "--driver", driver, "--mlir", mlir, "--out", os.path.join(d, "out2"), "--jobs", "1",
                                "--cpu", "4", "--limiter", LIMITED, "--memory", "1GiB", "--cores", "1", "--used", used], capture_output=True, text=True)
            self.assertNotEqual(p.returncode, 0); self.assertIn("has no line for unknown", p.stderr)

    def test_the_table_of_what_conversions_used_keeps_an_empty_column(self):
        # conversion-used.tsv as run_termination.py writes it: ended_by is empty where the conversion ended by itself.
        # The tab stays, and run.py reads the columns by their names: nothing moves to another column.
        with tempfile.TemporaryDirectory() as d:
            mlir, out = os.path.join(d, "mlir"), os.path.join(d, "out")
            os.makedirs(mlir); put(os.path.join(mlir, "quick.mlir"), "")
            driver = os.path.join(d, "driver")
            put(driver, "#!/bin/sh\necho '[{\"verdict\": \"PROVEN_TERMINATING\", \"reason\": \"r\"}]'\n", 0o755)
            head = ["name", "status", "cpu_seconds", "wall_seconds", "ended_by", "peak_memory_bytes", "cpu_limit", "wall_limit"]
            c = {"name": "quick", "status": "converted", "cpu_seconds": "1.25", "wall_seconds": "1.50", "ended_by": "",
                 "peak_memory_bytes": 4096, "cpu_limit": 4, "wall_limit": 60}
            line = "\t".join(str(c[k]) for k in head)          # the expression of run_termination.py
            self.assertEqual(line, "quick\tconverted\t1.25\t1.50\t\t4096\t4\t60")
            self.assertEqual(len(line.split("\t")), len(head))
            used = os.path.join(d, "used.tsv"); put(used, "\t".join(head) + "\n" + line + "\n")
            subprocess.run([sys.executable, os.path.join(HERE, "../../benchmarks/cook_wdk/run.py"), "--driver", driver, "--mlir", mlir,
                            "--out", out, "--jobs", "1", "--cpu", "4", "--wall", "60", "--limiter", LIMITED, "--memory", "1GiB",
                            "--cores", "1", "--used", used], check=True, capture_output=True)
            got = {r["name"]: r for r in score.table(os.path.join(out, "results.tsv"))[1]}
            self.assertEqual((got["quick"]["cpu_limit"], got["quick"]["wall_limit"]), ("2.75", "58.5"))

    def test_a_timeout_of_the_witness_export_has_a_bucket_of_its_own(self):
        w = dict.fromkeys(score.WITNESS, "")
        r = {"outcome": "TIMEOUT", "seconds": "0.10", "timed_out": "cpu",
             "reason": "witness: ended at the limit of CPU time (3.5 left to it by the conversion and the analysis), after 3.52 s of CPU time; "
                       "the analysis had said REFUTED_NONTERMINATING"}
        row = score.row_of("A", "x/t.c", "false", r, w)
        self.assertEqual((row["bucket"], row["answer"]), ("Timeout in the witness export (CPU limit)", "unknown"))
        self.assertEqual(score.row_of("A", "x/t.c", "false", {**r, "timed_out": "wall"}, w)["bucket"], "Timeout in the witness export (wall limit)")

    def test_a_timeout_of_the_conversion_has_a_bucket_of_its_own(self):
        w = dict.fromkeys(score.WITNESS, "")
        r = {"outcome": "TIMEOUT", "seconds": "0.00", "timed_out": "cpu", "reason": "conversion: ended at the limit of CPU time (900 s), after 900.04 s of CPU time"}
        self.assertEqual(score.row_of("A", "x/t.c", "false", r, w)["bucket"], "Timeout in the conversion (CPU limit)")
        self.assertEqual(score.row_of("A", "x/t.c", "false", {**r, "timed_out": "wall"}, w)["bucket"], "Timeout in the conversion (wall limit)")
        self.assertEqual(score.row_of("A", "x/t.c", "false", {**r, "reason": ""}, w)["bucket"], "Timeout (CPU limit)")  # of the analysis


if __name__ == "__main__":
    program = unittest.main(exit=False)
    r = program.result
    if r.wasSuccessful() and r.testsRun and len(r.skipped) == r.testsRun:
        sys.exit(77)  # nothing was tested: ctest shows this as Skipped, not as Passed (SKIP_RETURN_CODE)
    sys.exit(0 if r.wasSuccessful() else 1)
