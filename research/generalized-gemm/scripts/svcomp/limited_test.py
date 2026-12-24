#!/usr/bin/env python3
"""Tests of limited.py and of validate_uautomizer.py: the limits hold for processes the command
starts, not for the command alone. No validator and no JVM is needed (a stand-in program plays
UAutomizer): python3 limited_test.py

They need what limited.py needs: cgroup v2 and `systemd-run --user --scope -p Delegate=yes`.
Where that is not there the tests are SKIPPED and say so; with GG_REQUIRE_LIMITS=1 they fail
instead. A skipped test is not evidence that the limits hold on that machine."""
import importlib.util, json, os, resource, subprocess, sys, tempfile, time, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
LIMITED = os.path.join(HERE, "limited.py")
sys.path.insert(0, HERE)
import score  # noqa: E402
spec = importlib.util.spec_from_file_location("run", os.path.join(HERE, "../../benchmarks/cook_wdk/run.py"))
RUN = importlib.util.module_from_spec(spec); spec.loader.exec_module(RUN)
FORK4 = "for i in 1 2 3 4; do (while :; do :; done) & done; wait"   # four processes, each busy


def put(path, text, mode=None):
    with open(path, "w") as f:
        f.write(text)
    if mode:
        os.chmod(path, mode)


def load(path):
    with open(path) as f:
        return json.load(f)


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


if __name__ == "__main__":
    program = unittest.main(exit=False)
    r = program.result
    if r.wasSuccessful() and r.testsRun and len(r.skipped) == r.testsRun:
        sys.exit(77)  # nothing was tested: ctest shows this as Skipped, not as Passed (SKIP_RETURN_CODE)
    sys.exit(0 if r.wasSuccessful() else 1)
