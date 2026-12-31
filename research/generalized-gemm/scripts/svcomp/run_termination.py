#!/usr/bin/env python3
"""SV-COMP termination tasks through gemm-opt's generalized-gemm-termination-report.

    run_termination.py --driver PATH --mlir-opt PATH --out NEW_DIR
                       [--build-dir DIR [--clean-build]] [--wall 60] [--cpu S] [--jobs 4]
                       [--witness] [--validator CMD] [--score-cmd CMD] NAME=GLOB ...

OUT must not exist: a run makes its own directory and writes into no other. What the
Provenance Protocol of CLAUDE.md asks for is written by the run into OUT/provenance/
(provenance.py); OUT/provenance/CHECK.txt says which of its twelve items are there, and the
run is FORMAL only when all are. For that: --build-dir with --clean-build (the driver is then
built by the run, with the whole log kept, and --driver may be left out), --witness with
--validator, and --score-cmd.

NAME=GLOB: a subset and the task definitions (.yml) of it, e.g.
A=sv-benchmarks/c/termination-bwb/*.yml. Only tasks with termination.prp are run.

Steps, per subset, into OUT/NAME/:
  1. C -> MLIR by gemm-opt's benchmarks/cook_wdk/convert.py, `--nondet call`, no
     --pure-input, then mlir-opt --mem2reg: its defaults, with ONE change made here and not
     in convert.py: the clang target is x86_64-unknown-linux-gnu where the task says LP64
     and i386-unknown-linux-gnu where it says ILP32 (convert.py's own is
     i386-pc-windows-msvc, the data model of the WDK programs).
  2. benchmarks/cook_wdk/run.py: one process per program, wall limit, --jobs.
  3. Scores, SV-COMP rules: correct true +2, correct false +1, unknown 0, wrong true -32,
     wrong false -16.

Verdicts: PROVEN_TERMINATING -> true, REFUTED_NONTERMINATING -> false, anything else
unknown. PROVEN_TERMINATING_IF_DEFINED (terminates unless the run meets undefined
behaviour) is counted unknown and has a bucket of its own.

  4. Witnesses (--witness): gemm-opt's scripts/svcomp/witness.py writes OUT/NAME/witnesses/
     <task>.yml and <task>.evidence.json from the report of each task with an answer.
     Counted: witnesses written, those the exporter's own `check` accepts, and, with
     --witnesslint "PYTHON LINTER.py", those the official WitnessLint accepts
     (--strictChecking: its AST checks are not skipped). The scores are by verdict alone
     and do not depend on any of this. For an answer false the C program is compiled and run
     on this machine, as the user (cycle.py), unless it has exactly one `while`, no `for`,
     `do` or `goto`, and a condition there that is not a literal. With --witness-no-run no C
     program is compiled or run: those answers then have no witness (for one `while (1)`: one
     at that `while`). manifest.json says which of the two a run was (`witnesses`).
  5. --validator "CMD": CMD WITNESS PROGRAM PROPERTY DATA_MODEL KIND OUT_DIR is run for every
     witness written (KIND: correctness or violation); its output is kept and its last line
     is the result recorded. No validator: recorded as NOT_RUN.
  6. --score-cmd "CMD": run at the end with {scored} and {out} replaced by OUT/scored.tsv and
     OUT/score; every script it names, and every --scoring-file, is copied and hashed. The
     rules of the score are those of that script: nothing here changes them. The scripts of
     this directory: score.py (its `all` gives the three tables and rank_meta.py over each).

--task-budget (with --cpu and --task-memory): the limits of a task are those of its conversion and its
analysis together. Without it step 1 runs inside this process for a whole subset, with no limit and no
record of its time (every run before 2026-12-28 was made so). With it each program is converted in a
process of its own (conversion.py) under limited.py, with --cpu, --wall, --task-memory and --task-cores
as its limits, --jobs at a time; the analysis of the program then gets what the conversion left of --cpu
and of --wall (run.py --used). A conversion that a limit ends is an answer unknown: outcome TIMEOUT
(bucket "Timeout in the conversion (CPU limit)"), OUT_OF_MEMORY or NOT_LIMITED. provenance/tasks.tsv has,
per task, conversion_cpu_seconds, conversion_wall_seconds, conversion_ended_by,
conversion_peak_memory_bytes, task_cpu_seconds (conversion and analysis) and task_cpu_limit; cpu_seconds,
wall_seconds, cpu_limit and wall_limit stay those of the analysis. OUT/NAME/conversion/BASE/ keeps the
limiter's record, the converter's output and what it parsed; OUT/NAME/conversion-used.tsv is the table.
With --witness the witness of an answer is written within the same limits: witness.py runs under
limited.py with what the conversion and the analysis left of --cpu and of --wall (for an answer false it
may compile and run the C program: cycle.py). Where a limit ends it, or less than a second is left, the
task has no answer: outcome TIMEOUT (bucket "Timeout in the witness export (CPU limit)"), OUT_OF_MEMORY
or NOT_LIMITED, with what the analysis had said kept in the reason. tasks.tsv: witness_cpu_seconds,
witness_wall_seconds, witness_ended_by; task_cpu_seconds is the sum of the three steps. The validator is
not part of the task: it has the limits of a validator, as before.

A run that is interrupted keeps what it did: OUT/scored.tsv has a line for every task done,
OUT/NAME/results.partial.tsv a line for every program analysed, and `score.py rebuild OUT NEW`
writes the table again from those records. Such a run has no manifest.json and is not FORMAL;
it is not continued: a new run goes to a new directory.
"""
import argparse, concurrent.futures, json, queue, threading, time, collections, glob, importlib.util, os, re, shlex, subprocess, sys, yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import conversion  # noqa: E402
import limited  # noqa: E402
import provenance  # noqa: E402
import score  # noqa: E402

TARGET = {"LP64": "x86_64-unknown-linux-gnu", "ILP32": "i386-unknown-linux-gnu"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gemm", default=os.path.normpath(os.path.join(HERE, "../../../..")),
                    help="gemm-opt checkout (default: the one this script is in)")
    ap.add_argument("--driver", help="default: generalized-gemm-termination-report of --build-dir")
    ap.add_argument("--build-dir", help="a configured build directory: the driver is built there "
                    "by this run, at most 4 jobs, and the log kept")
    ap.add_argument("--clean-build", action="store_true",
                    help="clean --build-dir first, so that the log is that of the whole build")
    ap.add_argument("--cpu", type=int, default=0, help="CPU seconds a task may use; 0: no such limit")
    ap.add_argument("--task-memory", default="",
                    help="e.g. 15GB: every analysis in a control group of its own (limited.py) with this limit of "
                         "memory and --task-cores CPUs of its own; --cpu and --wall are then limits of the group, and "
                         "the CPU time and the peak memory recorded are the group's. Default: not used (RLIMIT_CPU "
                         "of the driver process, no limit of memory, no CPUs of its own)")
    ap.add_argument("--task-cores", type=int, default=2, help="with --task-memory: CPUs of one analysis")
    ap.add_argument("--task-budget", action="store_true",
                    help="--cpu and --wall are the limits of a task's conversion and analysis together: each program "
                         "is converted in a process of its own under limited.py and its analysis gets the rest "
                         "(needs --cpu and --task-memory). Default: the conversion is not limited and not timed")
    ap.add_argument("--convert-flag", action="append", default=[],
                    help="passed to convert.py after the options below (repeat for each word)")
    ap.add_argument("--validator", help="see the top of this file")
    ap.add_argument("--score-cmd", help="see the top of this file")
    ap.add_argument("--scoring-file", action="append", default=[], help="a file of the scoring to keep and hash")
    ap.add_argument("--hash-file", action="append", default=[],
                    help="a file the run depends on and does not copy, e.g. the program of the validator: "
                         "its SHA-256 goes into the manifest (each)")
    ap.add_argument("--describe-cmd", action="append", default=[],
                    help="a command whose output is kept in provenance/ and named in the manifest, e.g. "
                         "\"validate_uautomizer.py --ultimate DIR --java-bin DIR describe\" (each)")
    ap.add_argument("--mlir-opt", required=True)
    ap.add_argument("--clang-dir", default="/usr/lib/llvm-18/bin")
    ap.add_argument("--out", required=True)
    ap.add_argument("--wall", type=float, default=60)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", help="a file of tasks, one a line as DIRECTORY/FILE.c (the column task of scored.tsv): "
                                   "only these are run, the others of the subsets are listed in left-out.tsv. "
                                   "For a sample; such a run is not a run of the benchmark")
    ap.add_argument("--witness", action="store_true", help="write and check witnesses")
    ap.add_argument("--witness-no-run", action="store_true",
                    help="with --witness: compile and run no C program (cycle.py). Default: the program of an answer "
                         "false is run on this machine where its witness needs that; without the run such an answer "
                         "has no witness")
    ap.add_argument("--witnesslint", help='the official linter, e.g. "venv/bin/python linter/witnesslinter.py"')
    ap.add_argument("--signed-overflow", choices=["wrap", "stop"], default="wrap",
                    help="passed to convert.py: stop = a run ends where signed arithmetic overflows")
    ap.add_argument("--calls", choices=["refuse", "inline"], default="refuse", help="passed to convert.py")
    ap.add_argument("--pure-input", action="append", default=[], help="passed to convert.py (each NAME)")
    ap.add_argument("--recursion", choices=["refuse", "loop"], default="refuse", help="passed to convert.py")
    ap.add_argument("--cells", choices=["memory", "typed"], default="memory", help="passed to convert.py")
    ap.add_argument("--allocas", choices=["memory", "arguments"], default="memory", help="passed to convert.py")
    ap.add_argument("--arrays", choices=["memory", "scalars"], default="memory", help="passed to convert.py")
    ap.add_argument("--out-of-range", choices=["access", "stop"], default="access", help="passed to convert.py")
    ap.add_argument("--arrays-limit", type=int, default=None,
                    help="passed to convert.py with --arrays scalars (not given: convert.py's own, 16)")
    ap.add_argument("--driver-flag", action="append", default=[],
                    help="one more flag of the driver, as --driver-flag=--piecewise-ranks (each)")
    ap.add_argument("--limit", type=int, default=0,
                    help="at most this many tasks of each subset, evenly spaced over the sorted names")
    ap.add_argument("subsets", nargs="+")
    a = ap.parse_args()
    if not a.driver:
        if not a.build_dir:
            ap.error("--driver or --build-dir is needed")
        a.driver = os.path.join(a.build_dir, "generalized-gemm-termination-report")
    if a.task_budget and not (a.cpu > 0 and a.task_memory):
        ap.error("--task-budget: needs --cpu (the budget) and --task-memory (the control group the conversion runs in)")
    if a.witness_no_run and not a.witness:
        ap.error("--witness-no-run: needs --witness (without it no witness is written and no C program is run)")
    provenance.new_directory(a.out)
    if a.task_memory and (a.task_cores < 1 or a.jobs * a.task_cores > len(os.sched_getaffinity(0))):
        ap.error(f"--task-memory: --jobs {a.jobs} with --task-cores {a.task_cores} needs {a.jobs * a.task_cores} CPUs; "
                 f"{len(os.sched_getaffinity(0))} are usable")
    if a.task_memory:
        total = int(re.search(r"MemTotal:\s+(\d+) kB", open("/proc/meminfo").read()).group(1)) * 1024
        if a.jobs * limited.size(a.task_memory) > total:
            ap.error(f"--task-memory: --jobs {a.jobs} of {a.task_memory} each may use {a.jobs * limited.size(a.task_memory)} bytes "
                     f"together; the machine has {total}")
    if a.arrays_limit is not None and a.arrays_limit <= 0:
        ap.error(f"--arrays-limit: {a.arrays_limit} is not a number of elements: it has to be 1 or more")
    cook = os.path.join(a.gemm, "research/generalized-gemm/benchmarks/cook_wdk")
    spec = importlib.util.spec_from_file_location("convert", os.path.join(cook, "convert.py"))
    convert = importlib.util.module_from_spec(spec); spec.loader.exec_module(convert)
    plain_run = convert.run
    exporter = os.path.join(a.gemm, "research/generalized-gemm/scripts/svcomp/witness.py")
    version = subprocess.run(["git", "-C", a.gemm, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True).stdout.strip() or "unknown"
    first = sorted(glob.glob(a.subsets[0].split("=", 1)[1]))
    score_words = shlex.split(a.score_cmd) if a.score_cmd else []
    validator_words = shlex.split(a.validator) if a.validator else []
    manifest = provenance.begin(
        a.out, repo=a.gemm, converter=os.path.join(cook, "convert.py"), driver=a.driver, mlir_opt=a.mlir_opt,
        clang_dir=a.clang_dir, sv_benchmarks=os.path.dirname(first[0]) if first else None, jobs=a.jobs,
        argv=sys.argv, build_dir=a.build_dir, clean_build=a.clean_build,
        driver_flags=["--index-bit-width=64"] + a.driver_flag,
        scripts=[os.path.abspath(__file__), os.path.join(HERE, "provenance.py"), exporter,
                 os.path.join(cook, "run.py"), os.path.join(cook, "convert.py")]
                + ([os.path.join(HERE, "conversion.py")] if a.task_budget else [])
                + ([os.path.join(HERE, "cycle.py")] if a.witness and not a.witness_no_run else [])
                + [w for w in score_words + validator_words
                   if os.path.isfile(w) and w.endswith((".py", ".sh"))] + a.scoring_file
                + ([os.path.join(HERE, "limited.py")] if a.task_memory or any(os.path.basename(w) == "validate_uautomizer.py" for w in validator_words) else [])
                + ([os.path.join(HERE, "rank_meta.py")] if os.path.join(HERE, "score.py") in map(os.path.abspath, score_words) else []),
        hashed=a.hash_file, described=[shlex.split(c) for c in a.describe_cmd])
    manifest["task_limits"] = {
        "cpu_seconds": a.cpu or "none", "wall_seconds": a.wall,
        "memory": a.task_memory or "none (no control group: RLIMIT_CPU of the driver process only)",
        "cores": a.task_cores if a.task_memory else "none", "conversion_in_the_budget": bool(a.task_budget),
        "witness_in_the_budget": bool(a.task_budget and a.witness),
        "what_the_limits_hold_for": (
            "the conversion (C to MLIR), the analysis and the writing of the witness of a task together: the "
            "conversion in a control group of its own with these limits, the analysis with what the conversion left of "
            "the CPU time and of the wall time, the witness export with what both left; the memory limit is that of "
            "each step. The validation of a witness is not part of the task"
            if a.task_budget and a.witness else
            "the conversion (C to MLIR) and the analysis of a task together: the conversion in a control group of its "
            "own with these limits, the analysis with what the conversion left of the CPU time and of the wall time"
            if a.task_budget else
            "the analysis (the driver) of a task only: the conversion runs in the runner's process, with no limit, and "
            "its time is not recorded")}
    manifest["witnesses"] = {"written": a.witness, "c_programs_run": a.witness and not a.witness_no_run}
    with open(os.path.join(a.out, "scored.tsv"), "x") as f:  # a line for each task as it is done
        f.write("\t".join(score.COLUMNS) + "\n")
    records, converter_configuration = [], []
    commands = {"runner": sys.argv, "per_task": "the column command of each OUT/NAME/results.tsv"}
    plain_parse = argparse.ArgumentParser.parse_args
    prp = None
    rows = []
    started = time.time()
    left_out = []
    only = None
    if a.only:
        with open(a.only) as f:
            only = {line.strip() for line in f if line.strip()}
    for item in a.subsets:
        name, pattern = item.split("=", 1)
        out = os.path.join(a.out, name); mlir = os.path.join(out, "mlir")
        os.makedirs(mlir, exist_ok=True)
        os.makedirs(os.path.join(out, "done"))
        with open(os.path.join(a.out, "subsets.txt"), "a") as f:
            f.write(name + "\n")
        tasks = {}
        for yml in sorted(glob.glob(pattern)):
            y = yaml.safe_load(open(yml))
            want = [p for p in y.get("properties", []) if p["property_file"].endswith("termination.prp")]
            if not want:
                continue
            prp = prp or os.path.normpath(os.path.join(os.path.dirname(yml), want[0]["property_file"]))
            if "expected_verdict" not in want[0] or not isinstance(y["input_files"], str):
                left_out.append(f"{name}\t{yml}\tno expected verdict for termination, or more than one input file")
                continue
            source = os.path.join(os.path.dirname(yml), y["input_files"])
            if only is not None and os.path.relpath(source, os.path.dirname(os.path.dirname(source))) not in only:
                left_out.append(f"{name}\t{yml}\tnot in --only {a.only}")
                continue
            base = os.path.splitext(os.path.basename(source))[0]
            assert base not in tasks, base
            tasks[base] = (source, want[0]["expected_verdict"], y["options"]["data_model"])
        if a.limit and len(tasks) > a.limit:
            keys = sorted(tasks)
            keep = {keys[(i * len(keys)) // a.limit] for i in range(a.limit)}
            for k in keys:
                if k not in keep:
                    left_out.append(f"{name}\t{tasks[k][0]}\tnot in the sample of {a.limit} of {len(keys)}")
            tasks = {k: tasks[k] for k in keys if k in keep}
        with open(os.path.join(out, "tasks.tsv"), "x") as f:  # before anything is run: what the subset is
            f.write("base\ttask\texpected\tdata_model\tsource\n")
            for base, (source, expected, model) in tasks.items():
                f.write(f"{base}\t{os.path.relpath(source, os.path.dirname(os.path.dirname(source)))}\t"
                        f"{'true' if expected else 'false'}\t{model}\t{source}\n")
        flags = ["--clang-dir", a.clang_dir, "--nondet", "call",
                 "--signed-overflow", a.signed_overflow, "--calls", a.calls,
                 *(["--arrays", a.arrays, "--out-of-range", a.out_of_range] if a.arrays != "memory" else []),
                 *(["--arrays-limit", str(a.arrays_limit)]
                   if a.arrays != "memory" and a.arrays_limit is not None else []),
                 *(["--recursion", a.recursion] if a.recursion != "refuse" else []),
                 *(["--cells", a.cells] if a.cells != "memory" else []),
                 *(["--allocas", a.allocas] if a.allocas != "memory" else []),
                 *[x for n in a.pure_input for x in ("--pure-input", n)],
                 *a.convert_flag,
                 "--mlir-opt", a.mlir_opt]
        notes = {}
        spent = {}  # --task-budget: what the conversion of each task used, and what ended it
        if a.task_budget:
            cdir = os.path.join(out, "conversion"); os.makedirs(cdir)
            usable = sorted(os.sched_getaffinity(0))
            slots = queue.Queue()  # the CPUs of each job, no CPU in two of them (as run.py)
            for j in range(a.jobs):
                slots.put(",".join(str(c) for c in usable[j * a.task_cores:(j + 1) * a.task_cores]))
            lock = threading.Lock()
            table = open(os.path.join(out, "conversion-used.partial.tsv"), "x")  # each as it ends
            head = ["name", "status", "cpu_seconds", "wall_seconds", "ended_by", "peak_memory_bytes", "cpu_limit", "wall_limit"]
            table.write("\t".join(head) + "\n"); table.flush()

            def convert_one(base):
                source, _, model = tasks[base]
                cpus = slots.get()
                try:
                    c = conversion.one(source, flags, os.path.join(cdir, base), target=TARGET[model],
                                       converter=os.path.join(cook, "convert.py"), limiter=os.path.join(HERE, "limited.py"),
                                       cpu=a.cpu, wall=a.wall, memory=a.task_memory, cpus=cpus)
                finally:
                    slots.put(cpus)
                c.update(name=base, cpu_limit=a.cpu, wall_limit=a.wall)
                with lock:
                    table.write("\t".join(str(c[k]) for k in head) + "\n"); table.flush()
                return base, c
            with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
                spent = dict(pool.map(convert_one, list(tasks)))
            table.close()
            with open(os.path.join(out, "conversion-used.tsv"), "x") as f:  # what run.py --used reads: every task that ran
                f.write("\t".join(head) + "\n")
                for base in tasks:
                    c = spent[base]
                    if c["status"] != "not limited":
                        f.write("\t".join(str(c[k]) for k in head) + "\n")
            for base, c in spent.items():
                notes[base] = (c["status"], c["note"])
                if c["status"] == "converted":
                    os.replace(c["mlir"], os.path.join(mlir, base + ".mlir"))
            for model in sorted({m for _, _, m in tasks.values()}):
                first = next((spent[b] for b, t in tasks.items() if t[2] == model and spent[b]["effective"]), None)
                converter_configuration.append({
                    "subset": name, "data_model": model, "clang_target": TARGET[model],
                    "command": ["conversion.py", "--converter", "convert.py", "--target", TARGET[model], "--"] + flags
                               + ["--out", "OUT/NAME/conversion/BASE/out",
                                  f"<one file a process, {sum(1 for t in tasks.values() if t[2] == model)} files: provenance/tasks.tsv>"],
                    "process": "one process a file, under limited.py: OUT/NAME/conversion/BASE/limits.json",
                    "effective": first["effective"] if first else "UNKNOWN: no conversion of this data model came to parse its arguments"})
        by_model = collections.defaultdict(list)
        for base, (source, _, model) in tasks.items():
            if not a.task_budget:
                by_model[model].append(source)
        for model, sources in by_model.items():
            convert.run = lambda cmd, t=TARGET[model]: plain_run(
                [("--target=" + t) if c.startswith("--target=") else c for c in cmd])
            part = os.path.join(out, "mlir-" + model)
            argv = sys.argv
            sys.argv = ["convert.py"] + flags[:2] + ["--out", part] + flags[2:] + sources  # the order of every run so far
            seen = {}

            def parse(self, *args, **kwargs):  # what convert.py works with, defaults included
                values = plain_parse(self, *args, **kwargs)
                seen.update(vars(values))
                return values
            argparse.ArgumentParser.parse_args = parse
            try:
                convert.main()
            except SystemExit:
                pass
            finally:
                argparse.ArgumentParser.parse_args = plain_parse
            converter_configuration.append({
                "subset": name, "data_model": model, "clang_target": TARGET[model],
                "command": sys.argv[:len(sys.argv) - len(sources)] + [f"<{len(sources)} files: provenance/tasks.tsv>"],
                "effective": {k: v for k, v in seen.items() if k != "files"} or "UNKNOWN: convert.py parsed no arguments"})
            sys.argv = argv
            for line in open(os.path.join(part, "conversion.tsv")).read().splitlines()[1:]:
                f = line.split("\t")
                notes[f[0]] = (f[2], f[-1])
            for f in os.listdir(part):
                if f.endswith(".mlir"):
                    os.replace(os.path.join(part, f), os.path.join(mlir, f))
        with open(os.path.join(out, "conversion.tsv"), "x") as f:
            f.write("task\tstatus\tnotes\n")
            for base in tasks:
                f.write(f"{base}\t{notes.get(base, ('?', ''))[0]}\t{notes.get(base, ('', ''))[1]}\n")
        done = subprocess.run([sys.executable, os.path.join(cook, "run.py"), "--driver", a.driver,
                               "--mlir", mlir, "--out", out, "--wall", str(a.wall), "--cpu", str(a.cpu),
                               "--jobs", str(a.jobs)]
                              + (["--limiter", os.path.join(HERE, "limited.py"), "--memory", a.task_memory,
                                  "--cores", str(a.task_cores)] if a.task_memory else [])
                              + (["--used", os.path.join(out, "conversion-used.tsv")] if a.task_budget else [])
                              + (["--"] + a.driver_flag if a.driver_flag else []),
                              capture_output=True, text=True)
        open(os.path.join(out, "summary.txt"), "x").write(done.stdout + done.stderr)
        got = {}
        lines = open(os.path.join(out, "results.tsv")).read().splitlines()
        head = lines[0].split("\t")
        for line in lines[1:]:
            r = dict(zip(head, line.split("\t"))); got[r["name"]] = r
        for base, (source, expected, model) in tasks.items():
            r = got.get(base) or {"outcome": "NOT_CONVERTED", "seconds": "0.00",
                                  "reason": notes.get(base, ("", ""))[1]}
            c = spent.get(base)
            if c and base not in got and c["status"] in ("timeout", "memory", "not limited"):
                # a limit ended the conversion: not a refusal of the program, and the analysis had nothing to run on
                r = {"outcome": {"timeout": "TIMEOUT", "memory": "OUT_OF_MEMORY", "not limited": "NOT_LIMITED"}[c["status"]],
                     "seconds": "0.00", "reason": c["note"], "timed_out": c["ended_by"], "cpu_seconds": "0.00",
                     "cpu_limit": 0, "wall_limit": 0}
            answer = {"PROVEN_TERMINATING": "true", "REFUTED_NONTERMINATING": "false"}.get(r["outcome"], "unknown")
            want = "true" if expected else "false"
            w = {"witness": "", "own_check": "", "witnesslint": "", "witness_note": "", "validation": ""}
            wtime = {"witness_cpu_seconds": "", "witness_wall_seconds": "", "witness_ended_by": ""}
            used = {}  # what the validator's process tree used, where its wrapper recorded it (limits.json)
            if a.witness and answer != "unknown":
                wdir = os.path.join(out, "witnesses"); os.makedirs(wdir, exist_ok=True)
                target = os.path.join(wdir, base + ".yml")
                if os.path.exists(target):
                    os.remove(target)
                export = [sys.executable, exporter, "export", "--report", os.path.join(out, "raw", base + ".json"),
                          "--program", source, "--program-name", os.path.basename(source), "--property", prp,
                          "--data-model", model, "--witness-out", target,
                          "--evidence-out", os.path.join(wdir, base + ".evidence.json"),
                          "--producer-version", version,
                          "--conversion-note", notes.get(base, ("", ""))[1]]
                if not a.witness_no_run:  # for an answer false: the run of the replay again on the C program (cycle.py)
                    export += ["--clang-dir", a.clang_dir, "--work", os.path.join(wdir, base + ".replay")]
                if a.task_budget:
                    # the witness is part of the answer: it is written in what the conversion and the
                    # analysis left of the limits of the task, in a control group as they were
                    spent_cpu = float(c["cpu_seconds"] or 0) + float(r.get("cpu_seconds") or 0)
                    spent_wall = float(c["wall_seconds"] or 0) + float(r["seconds"] or 0)
                    left = {"cpu": int((a.cpu - spent_cpu) * 100) / 100, "wall": int((a.wall - spent_wall) * 100) / 100}
                    record = os.path.join(wdir, base + ".export.limits.json")
                    over = [k for k in ("cpu", "wall") if left[k] < 1]
                    wused = {}
                    if over:
                        ended, why = over[0], f"witness: not started: the conversion and the analysis left {left[over[0]]:g} s of the {over[0]} limit"
                        text = ""
                    else:
                        made = subprocess.run(
                            [sys.executable, os.path.join(HERE, "limited.py"), "--record", record, "--cpu", str(left["cpu"]),
                             "--wall", str(left["wall"]), "--memory", a.task_memory, "--cores", str(a.task_cores),
                             "--stdout", os.path.join(wdir, base + ".export.txt"), "--"] + export,
                            capture_output=True, text=True, errors="replace")
                        try:
                            wused = json.load(open(record))
                            ended = wused.get("terminated_by") or ""
                            why = (f"witness: ended at the limit of {'CPU time' if ended == 'cpu' else 'wall time' if ended == 'wall' else 'memory'}"
                                   f" ({left[ended] if ended in left else a.task_memory} left to it by the conversion and the analysis),"
                                   f" after {float(wused.get('cpu_seconds') or 0):.2f} s of CPU time") if ended else ""
                        except (OSError, ValueError):
                            ended, why = "not limited", ("witness: the limits could not be put in place, nothing was written: "
                                                         + (made.stderr.strip().splitlines() or ["no record"])[-1][:200])
                        try:
                            text = open(os.path.join(wdir, base + ".export.txt")).read()
                        except OSError:
                            text = ""
                    wtime = {"witness_cpu_seconds": f"{float(wused.get('cpu_seconds') or 0):.2f}",
                             "witness_wall_seconds": f"{float(wused.get('wall_seconds') or 0):.2f}",
                             "witness_ended_by": ended or "itself"}
                    if ended:
                        # no witness in the limits of the task: no answer, as a verifier that a limit ends has none
                        if os.path.exists(target):
                            os.remove(target)
                        r = dict(r, outcome={"cpu": "TIMEOUT", "wall": "TIMEOUT", "memory": "OUT_OF_MEMORY"}.get(ended, "NOT_LIMITED"),
                                 reason=why + f"; the analysis had said {r['outcome']}", timed_out=ended)
                        answer = "unknown"
                        status = {"witness": "", "reason": ""}
                    else:
                        try:
                            status = json.loads(text)
                        except ValueError:
                            status = {"witness": "none", "reason": "exporter failed: " + text.strip()[-200:]}
                else:
                    made = subprocess.run(export, capture_output=True, text=True)
                    try:
                        status = json.loads(made.stdout)
                    except ValueError:
                        status = {"witness": "none", "reason": "exporter failed: " + made.stderr.strip()[-200:]}
                w["witness"] = status.get("witness", "none")
                w["witness_note"] = status.get("reason") or status.get("note") or status.get("location", "")
                if w["witness"] not in ("none", ""):
                    own = subprocess.run([sys.executable, exporter, "check", target, "--program", source],
                                         capture_output=True, text=True)
                    w["own_check"] = "ok" if own.returncode == 0 else "faulty: " + own.stdout.strip()[:200]
                    wkind = "correctness" if answer == "true" else "violation"
                    if validator_words:
                        vdir = os.path.join(wdir, base + ".validation"); os.makedirs(vdir)
                        vcmd = validator_words + [target, source, prp, model, wkind, vdir]
                        v = subprocess.run(vcmd, capture_output=True, text=True, errors="replace")
                        with open(os.path.join(wdir, base + ".validation.txt"), "x") as f:
                            f.write("$ " + " ".join(vcmd) + "\n" + v.stdout + v.stderr + f"[exit {v.returncode}]\n")
                        last = [l for l in v.stdout.strip().splitlines() if l.strip()]
                        w["validation"] = (last[-1].strip() if last else "no output") + f" (exit {v.returncode})"
                        try:
                            used = json.load(open(os.path.join(vdir, "limits.json")))
                        except (OSError, ValueError):
                            used = {}
                    else:
                        w["validation"] = "NOT_RUN: no --validator"
                    if a.witnesslint:
                        lint = subprocess.run(a.witnesslint.split() + ["--strictChecking", "--witness", target, source],
                                              capture_output=True, text=True)
                        with open(os.path.join(wdir, base + ".witnesslint.txt"), "x") as f:
                            f.write(lint.stdout + lint.stderr)
                        text = lint.stdout + lint.stderr
                        code = __import__("re").search(r"witnesslint finished with exit code (\d+)", text)
                        w["witnesslint"] = ("ok" if code and code.group(1) == "0" and lint.returncode == 0
                                            else "faulty: exit " + (code.group(1) if code else str(lint.returncode)))
            report_path = os.path.join(out, "raw", base + ".json")
            rec = {"subset": name, "definition": os.path.splitext(source)[0] + ".yml", "source": source,
                   "data_model": model, "expected": want, "outcome": r["outcome"], "answer": answer,
                   "cpu_seconds": r.get("cpu_seconds", ""), "wall_seconds": r["seconds"],
                   "cpu_limit": r.get("cpu_limit", ""), "wall_limit": r.get("wall_limit", ""),
                   "timed_out": r.get("timed_out", ""), "peak_rss_kb": r.get("peak_rss_kb", ""),
                   "conversion_cpu_seconds": c["cpu_seconds"] if c else "", "conversion_wall_seconds": c["wall_seconds"] if c else "",
                   "conversion_ended_by": ((c["ended_by"] or "itself") if c["cpu_seconds"] != "" else c["ended_by"]) if c else "",
                   "conversion_peak_memory_bytes": c["peak_memory_bytes"] if c else "",
                   **wtime,
                   "task_cpu_seconds": f"{float(c['cpu_seconds']) + float(r.get('cpu_seconds') or 0) + float(wtime['witness_cpu_seconds'] or 0):.2f}"
                   if c and c["cpu_seconds"] != "" else "",
                   "task_cpu_limit": a.cpu if c else "",
                   "witness": w["witness"], "witness_own_check": w["own_check"],
                   "validation": w["validation"],
                   "validation_ended_by": (used.get("terminated_by") or "itself") if used else "",
                   "validation_cpu_seconds": used.get("cpu_seconds", ""), "validation_wall_seconds": used.get("wall_seconds", ""),
                   "validation_peak_memory_bytes": used.get("peak_memory_bytes", ""),
                   "witness_file": os.path.relpath(os.path.join(out, "witnesses", base + ".yml"), a.out)
                   if w["witness"] not in ("", "none") else ""}
            rec["task"] = os.path.relpath(source, os.path.dirname(os.path.dirname(source)))
            for key in ("definition", "source"):
                rec[key + "_sha256"] = provenance.sha256(rec[key]) if os.path.isfile(rec[key]) else "UNKNOWN: no such file"
            if os.path.isfile(report_path):
                rec["report"] = os.path.relpath(report_path, a.out)
                try:
                    report = json.load(open(report_path))[0]
                    obligations = report.get("obligations", [])
                    rec["obligations"] = f"{sum(1 for o in obligations if o.get('discharged'))}/{len(obligations)} discharged"
                    rec["checker_status"] = report.get("status", "")
                    rec["solver"] = report.get("solver", "")
                    rec["certificate"] = ("in the report" if report.get("certificate") else
                                          "witness in the report" if report.get("witness") or report.get("recurrence") else "none")
                except (ValueError, IndexError, AttributeError):
                    rec["certificate"] = "none: the report is not JSON"
            records.append(rec)
            result = {**{k: r[k] for k in ("outcome", "seconds", "reason")}, "timed_out": r.get("timed_out", "")}
            rows.append(score.row_of(name, rec["task"], want, result, w))
            # the task is done: what score.py rebuild needs of it, then its line of the table
            with open(os.path.join(out, "done", base + ".json"), "x") as f:
                json.dump({"result": result, "witness": w, "record": rec}, f, indent=1)
            with open(os.path.join(a.out, "scored.tsv"), "a") as f:
                f.write(score.line(rows[-1]))
    again = score.rebuild(a.out)
    rebuilt = "".join(score.line(r) for r in again[0]) == "".join(score.line(r) for r in rows) and not again[1] and not again[2]
    points = {"correct true": 2, "correct false": 1, "unknown": 0, "wrong true": -32, "wrong false": -16}
    lines = []
    wrong = [r for r in rows if r["kind"].startswith("wrong")]
    lines.append(f"WRONG RESULTS: {len(wrong)}")
    for r in wrong:
        lines.append(f"  {r['kind']}: {r['task']} (expected {r['expected']}; {r['outcome']}: {r['reason']})")
    for name in sorted({r["subset"] for r in rows}) + ["ALL"]:
        part = [r for r in rows if name == "ALL" or r["subset"] == name]
        count = collections.Counter(r["kind"] for r in part)
        total = sum(points[k] * v for k, v in count.items())
        best = sum(2 if r["expected"] == "true" else 1 for r in part)
        lines.append(f"\n{name}: {len(part)} tasks")
        for k in points:
            lines.append(f"  {k:14} {count.get(k, 0):4}  ({points[k]:+d} each)")
        lines.append(f"  score {total} of {best} ({100.0 * total / best:.1f}%)")
        lost = collections.Counter(); n = collections.Counter()
        for r in part:
            if r["kind"] == "unknown":
                lost[r["bucket"]] += 2 if r["expected"] == "true" else 1; n[r["bucket"]] += 1
        lines.append("  unknown by bucket (tasks, points not won):")
        for b, v in lost.most_common():
            lines.append(f"    {b:45} {n[b]:4} {v:5}")
    if a.witness:
        lines.append("\nWITNESSES (the scores above are by verdict alone)"
                     + ("; --witness-no-run: no C program was compiled or run for them" if a.witness_no_run else ""))
        for answer in ("true", "false"):
            part = [r for r in rows if r["answer"] == answer]
            made = [r for r in part if r["witness"] not in ("", "none")]
            own = sum(r["own_check"] == "ok" for r in made)
            lint = sum(r["witnesslint"] == "ok" for r in made)
            lines.append(f"  answer {answer:5}: {len(part):3} answers, {len(made):3} witnesses written "
                         f"({100.0 * len(made) / max(len(part), 1):.1f}%), own check ok {own}/{len(made)}"
                         + (f", WitnessLint ok {lint}/{len(made)}" if a.witnesslint else ", WitnessLint not run"))
            why = collections.Counter(r["witness_note"][:110] for r in part if r["witness"] == "none")
            for note, n in why.most_common():
                lines.append(f"      no witness, {n:3}: {note}")
        if a.witnesslint:
            lines.append("  WitnessLint: " + a.witnesslint + " --strictChecking")
    lines.append(f"\nwall time of the whole run: {time.time() - started:.0f} s (wall limit {a.wall:g} s a task, {a.jobs} jobs)")
    lines.append("limits of a task: " + manifest["task_limits"]["what_the_limits_hold_for"])
    lines.append(f"tasks left out: {len(left_out)} (left-out.tsv)")
    open(os.path.join(a.out, "left-out.tsv"), "x").write("".join(l + "\n" for l in left_out))
    text = "\n".join(lines) + "\n"
    open(os.path.join(a.out, "score.txt"), "x").write(text)
    print(text)
    scoring = {"not_run": "no --score-cmd"}
    if score_words:
        sdir = os.path.join(a.out, "score"); os.makedirs(sdir)
        cmd = [x.replace("{scored}", os.path.join(a.out, "scored.tsv")).replace("{out}", sdir) for x in score_words]
        done = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        open(os.path.join(sdir, "score-cmd.log"), "x").write("$ " + " ".join(cmd) + "\n" + done.stdout + done.stderr)
        named = [os.path.abspath(x) for x in score_words + a.scoring_file]
        named += [os.path.join(HERE, "rank_meta.py")]
        scoring = {"command": cmd, "exit": done.returncode, "log": "score/score-cmd.log",
                   "scripts": {k: v for k, v in manifest["scripts"].items() if v["path"] in named}}
    formal, check = provenance.finish(
        a.out, manifest, tasks=records, converter_configuration=converter_configuration, commands=commands,
        validation={"command": validator_words or "NOT_RUN: no --validator",
                    "witnesslint": a.witnesslint or "NOT_RUN: no --witnesslint"},
        scoring={**scoring, "table_rebuilt_from_the_records_is_the_table": rebuilt}, results_files=["scored.tsv", "score.txt", "left-out.tsv", "subsets.txt", "NAME/tasks.tsv", "NAME/results.tsv",
                                         "NAME/results.partial.tsv", "NAME/raw/", "NAME/done/"]
                                        + (["NAME/conversion-used.tsv", "NAME/conversion/"] if a.task_budget else []))
    print("PROVENANCE (" + os.path.join(a.out, "provenance", "CHECK.txt") + ")\n" + check)


if __name__ == "__main__":
    main()
