#!/usr/bin/env python3
"""Provenance of a benchmark run: what CLAUDE.md, "Mandatory Experiment Provenance Protocol",
asks every formal experiment to save, written by the run itself into OUT/provenance/.

Used by run_termination.py (begin() before the first task, finish() after the last). Alone:

    provenance.py verify OUT [--read-only]
        The twelve items of OUT, each PRESENT, INCOMPLETE or UNKNOWN, printed; exit 0 only when
        all twelve are PRESENT. Every file listed in OUT/SHA256SUMS is read and hashed again:
        a file whose hash differs, a listed file that is gone and a file that is not listed make
        item 10 INCOMPLETE, each named. The result is written to OUT/provenance/CHECK.json and
        CHECK.txt, and OUT/provenance/CHECK.sha256 gets the SHA-256 of those two and of
        SHA256SUMS: the three files SHA256SUMS cannot list. --read-only: nothing is written (the
        way to check the directory of an earlier run without touching it).

Nothing here is trusted by the analysis and nothing here changes a verdict: it reads files and
runs `git`, `ninja`, `--version` and the like. What cannot be found is written as UNKNOWN with
the reason, and is never filled in.
"""
import datetime, hashlib, json, os, platform, re, shutil, subprocess, sys

ITEMS = {
    1: "git commit, branch, working tree status, complete patch",
    2: "SHA-256 of the converter, driver and checker executables",
    3: "complete build log and build command",
    4: "compiler, LLVM, MLIR and Z3 versions",
    5: "CPU, RAM, OS and parallel execution settings",
    6: "command lines and every effective configuration value, defaults included",
    7: "benchmark version and complete task list",
    8: "per task: verdict, CPU time, wall time, timeout, certificate, witness",
    9: "checker verification results and witness validation results",
    10: "raw results, scoring scripts and their SHA-256",
    11: "start and end time",
    12: "no earlier raw record overwritten",
}


NOT_LISTED = ("SHA256SUMS", os.path.join("provenance", "CHECK.json"), os.path.join("provenance", "CHECK.txt"),
              os.path.join("provenance", "CHECK.sha256"))  # written after the list, or the list itself


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sh(cmd, cwd=None):
    """Output of a command, or the reason there is none. Never raises."""
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, errors="replace")
        return {"command": cmd, "exit": p.returncode, "output": (p.stdout + p.stderr).strip()}
    except OSError as e:
        return {"command": cmd, "exit": None, "output": "", "unknown": str(e)}


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "x") as f:  # "x": a record is written once
        f.write(text)


def dump(path, value):
    write(path, json.dumps(value, indent=1, sort_keys=True, default=str) + "\n")


def new_directory(out):
    """Item 12. The directory of a run is made by the run and must not be there before."""
    if os.path.lexists(out):
        raise SystemExit(f"{out} exists: a run does not write into the directory of another "
                         "(Provenance Protocol, item 12). Give a new directory.")
    os.makedirs(out)


def git_state(repo, dest, name):
    """Item 1 for one checkout: commit, branch, status, and the patch of what is not committed."""
    top = sh(["git", "-C", repo, "rev-parse", "--show-toplevel"])
    if top["exit"] != 0:
        return {"path": repo, "unknown": "not a git checkout: " + top["output"][-200:]}
    root = top["output"]
    status = sh(["git", "-C", root, "status", "--porcelain=v1", "--untracked-files=all"])["output"]
    patch = subprocess.run(["git", "-C", root, "diff", "HEAD", "--binary"], capture_output=True).stdout
    with open(os.path.join(dest, name + ".working-tree.patch"), "xb") as f:
        f.write(patch)
    untracked = [l[3:] for l in status.splitlines() if l.startswith("??")]
    lines = []
    for u in untracked:
        p = os.path.join(root, u)
        lines.append(f"{sha256(p) if os.path.isfile(p) else 'not-a-file'}  {u}\n")
    write(os.path.join(dest, name + ".untracked.sha256"), "".join(lines))
    write(os.path.join(dest, name + ".status.txt"), status + ("\n" if status else ""))
    return {"path": root,
            "commit": sh(["git", "-C", root, "rev-parse", "HEAD"])["output"],
            "branch": sh(["git", "-C", root, "rev-parse", "--abbrev-ref", "HEAD"])["output"],
            "describe": sh(["git", "-C", root, "describe", "--always", "--dirty", "--tags"])["output"],
            "clean": status == "", "modified_or_untracked": len(status.splitlines()),
            "patch": name + ".working-tree.patch", "patch_bytes": len(patch),
            "patch_sha256": hashlib.sha256(patch).hexdigest(),
            "untracked": name + ".untracked.sha256", "status": name + ".status.txt"}


def cache_value(build_dir, key):
    try:
        for line in open(os.path.join(build_dir, "CMakeCache.txt")):
            m = re.match(re.escape(key) + r":[A-Z]+=(.*)", line)
            if m:
                return m.group(1).strip()
    except OSError:
        pass
    return None


def build(build_dir, target, jobs, clean, dest):
    """Item 3. Builds `target` in `build_dir` and keeps the whole output. The log is complete
    when every command of the target ran in this run: after `clean`, or in a directory with
    no earlier build of it. Otherwise ninja reran only what was out of date, and that is said."""
    os.makedirs(dest, exist_ok=True)
    record = {"build_dir": os.path.abspath(build_dir), "target": target, "started": now(), "steps": []}
    log = open(os.path.join(dest, "build.log"), "x")

    def step(cmd):
        log.write("$ " + " ".join(cmd) + "\n"); log.flush()
        p = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        log.write(f"[exit {p.returncode}]\n"); log.flush()
        record["steps"].append({"command": cmd, "exit": p.returncode})
        return p.returncode
    if clean:
        step(["cmake", build_dir])  # configured again, so that what the configuration prints is in the log
        step(["ninja", "-C", build_dir, "-t", "clean"])
    code = step(["ninja", "-C", build_dir, "-v", f"-j{jobs}", target])
    log.close()
    text = open(os.path.join(dest, "build.log")).read()
    ran = len(re.findall(r"^\[\d+/\d+\] ", text, re.M))
    commands = sh(["ninja", "-C", build_dir, "-t", "commands", target])
    write(os.path.join(dest, "build-commands.txt"), commands["output"] + "\n")
    needed = len([l for l in commands["output"].splitlines() if l.strip()])
    for name in ("CMakeCache.txt", ".ninja_log"):
        src = os.path.join(build_dir, name)
        if os.path.exists(src):
            shutil.copyfile(src, os.path.join(dest, name.lstrip(".")))
    record.update(finished=now(), exit=code, commands_run=ran, commands_of_target=needed,
                  complete=code == 0 and bool(clean) and ran >= needed > 0,
                  configure_command=("cmake -S " + (cache_value(build_dir, "CMAKE_HOME_DIRECTORY") or "UNKNOWN")
                                     + " -B " + os.path.abspath(build_dir)
                                     + " (the cache holds every value it was configured with: CMakeCache.txt)"),
                  note="" if clean else "not a clean build: ninja reran only what was out of date, "
                                        "so build.log is not the log of the whole build")
    dump(os.path.join(dest, "build.json"), record)
    if code != 0:
        raise SystemExit(f"the build failed (exit {code}): {os.path.join(dest, 'build.log')}")
    return record


def versions(build_dir, clang_dir, mlir_opt, driver):
    """Item 4. Each is what the tool itself prints; a tool that is not there is UNKNOWN."""
    v = {"python": sys.version, "ninja": sh(["ninja", "--version"]), "cmake": sh(["cmake", "--version"])}
    for key in ("CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER"):
        path = cache_value(build_dir, key) if build_dir else None
        v[key] = {"path": path, **sh([path, "--version"])} if path else {"unknown": "no build directory given"}
    v["clang"] = sh([os.path.join(clang_dir, "clang"), "--version"])
    v["mlir-opt"] = sh([mlir_opt, "--version"])
    v["driver"] = sh([driver, "--version"])
    for key in ("LLVM_DIR", "MLIR_DIR"):
        path = cache_value(build_dir, key) if build_dir else None
        v[key] = {"path": path}
        if path:
            v[key]["git_commit"] = sh(["git", "-C", path, "rev-parse", "HEAD"])
            v[key]["git_status_lines"] = len(sh(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"])["output"].splitlines())
    lib = cache_value(build_dir, "GG_Z3_LIBRARY") if build_dir else None
    z3 = {"library": lib}
    if lib and os.path.exists(lib):
        real = os.path.realpath(lib)
        z3.update(realpath=real, sha256=sha256(real), package=sh(["dpkg", "-S", real]))
    z3["linked_by_driver"] = [l.strip() for l in sh(["ldd", driver])["output"].splitlines() if "z3" in l]
    z3["reported_by_driver"] = "the field \"solver\" of each report: collected into results at the end of the run"
    v["z3"] = z3
    try:
        import yaml
        v["pyyaml"] = yaml.__version__
    except ImportError:
        v["pyyaml"] = "UNKNOWN: not installed"
    return v


def machine(jobs):
    """Item 5."""
    def read(path):
        try:
            return open(path).read()
        except OSError as e:
            return "UNKNOWN: " + str(e)
    mem = read("/proc/meminfo")
    return {"lscpu": sh(["lscpu"])["output"], "cpus_online": os.cpu_count(),
            "cpus_usable_by_this_process": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else "UNKNOWN",
            "mem_total": next((l for l in mem.splitlines() if l.startswith("MemTotal")), "UNKNOWN"),
            "meminfo": mem, "os_release": read("/etc/os-release"), "uname": " ".join(platform.uname()),
            "loadavg_at_start": read("/proc/loadavg").strip(), "jobs": jobs,
            "note": "jobs: programs analysed at a time; each driver process is one thread unless the solver starts more"}


def driver_configuration(source, limits_header, flags, driver):
    """Item 6 for the driver: every option it declares, with the default written in its source
    and the value given on the command line. The driver prints no table of its options, so the
    defaults are read from the source of the recorded commit; `built_here` in the manifest
    says whether the driver was built from that source by this run."""
    text = open(source).read()
    options, unread = {}, []
    for statement in re.findall(r"static\s+cl::opt<[^;]*;", text, re.S):
        m = re.match(r"static\s+cl::opt<\s*([^>]+?)\s*>\s*(\w+)\s*\(\s*(cl::Positional|\"([^\"]*)\")", statement)
        init = re.search(r"cl::init\((.*?)\)\s*[,)]", statement, re.S)
        if not m or not init:
            unread.append(" ".join(statement.split())[:160]); continue
        name = m.group(4) if m.group(4) is not None else "<positional>"
        options[name] = {"type": m.group(1), "variable": m.group(2), "default": init.group(1).strip(), "given": None}
    unknown_flags = []
    for flag in flags:
        m = re.match(r"--?([A-Za-z0-9-]+)(?:=(.*))?$", flag)
        if m and m.group(1) in options:
            options[m.group(1)]["given"] = m.group(2) if m.group(2) is not None else "true"
        else:
            unknown_flags.append(flag)
    for o in options.values():
        o["effective"] = o["given"] if o["given"] is not None else o["default"]
    limits = "UNKNOWN: header not read"
    try:
        m = re.search(r"struct TerminationLimits \{.*?\n\};", open(limits_header).read(), re.S)
        limits = m.group(0) if m else "UNKNOWN: struct TerminationLimits not found"
    except OSError as e:
        limits = "UNKNOWN: " + str(e)
    return {"source": source, "source_sha256": sha256(source), "options": options,
            "declarations_not_read": unread, "flags_not_matched": unknown_flags,
            "limits_not_set_by_an_option": {"header": limits_header, "text": limits,
                                            "note": "members no option sets keep the value written here"},
            "help": sh([driver, "--help"])["output"]}


def environment():
    keep = ("PATH", "LD_LIBRARY_PATH", "LD_PRELOAD", "LANG", "LC_ALL", "PYTHONPATH", "OMP_NUM_THREADS", "TMPDIR")
    return {"GG_variables": {k: v for k, v in sorted(os.environ.items()) if k.startswith("GG_")},
            "selected": {k: os.environ.get(k) for k in keep},
            "names_of_all_variables": sorted(os.environ),
            "note": "GG_* switch parts of the proposers; none set means every such switch at its default"}


def begin(out, *, repo, converter, driver, mlir_opt, clang_dir, sv_benchmarks, jobs, argv,
          build_dir=None, build_target="generalized-gemm-termination-report", clean_build=False,
          driver_flags=(), scripts=(), hashed=(), described=()):
    """Before the first task. `out` is new (new_directory). Returns the manifest, to give to finish()."""
    dest = os.path.join(out, "provenance")
    os.makedirs(dest)
    m = {"protocol": "CLAUDE.md, Mandatory Experiment Provenance Protocol", "started": now(),
         "argv": list(argv), "cwd": os.getcwd(), "out": os.path.abspath(out)}
    m["build"] = (build(build_dir, build_target, min(jobs, 4), clean_build, os.path.join(dest, "build"))
                  if build_dir else {"unknown": "no --build-dir: the driver was not built by this run"})
    m["built_here"] = bool(build_dir) and os.path.realpath(driver) == os.path.realpath(
        os.path.join(build_dir, build_target))
    m["git"] = {"repository": git_state(repo, dest, "repository")}
    exe = {"converter": converter, "driver": driver, "mlir-opt": mlir_opt,
           "clang": os.path.realpath(os.path.join(clang_dir, "clang"))}
    if build_dir:
        exe["checker library (linked into the driver)"] = os.path.join(build_dir, "libgeneralized-gemm-checker.a")
    m["executables"] = {k: ({"path": p, "sha256": sha256(p)} if os.path.isfile(p)
                            else {"path": p, "unknown": "no such file"}) for k, p in exe.items()}
    m["executables"]["checker"] = {
        "note": "the checker is not a program of its own: checkCertificate is linked into the driver, "
                "so the driver's SHA-256 is the checker's; the library it was linked from is listed "
                "where a build directory was given"}
    m["versions"] = versions(build_dir, clang_dir, mlir_opt, driver)
    m["machine"] = machine(jobs)
    source = os.path.join(repo, "research/generalized-gemm/TerminationReport.cpp")
    header = os.path.join(repo, "include/GeneralizedGemm/TerminationCertificate.h")
    m["configuration"] = {"environment": environment(),
                          "driver": (driver_configuration(source, header, list(driver_flags), driver)
                                     if os.path.isfile(source) else {"unknown": source + ": no such file"})}
    m["benchmark"] = {"path": os.path.abspath(sv_benchmarks), **{k: v for k, v in git_state(
        sv_benchmarks, dest, "benchmark").items() if k != "path"}} if sv_benchmarks else {"unknown": "not given"}
    kept = {}
    for s in scripts:
        if os.path.isfile(s):
            name = os.path.basename(s)
            os.makedirs(os.path.join(dest, "scripts"), exist_ok=True)
            shutil.copyfile(s, os.path.join(dest, "scripts", name))
            kept[name] = {"path": os.path.abspath(s), "sha256": sha256(s)}
    m["scripts"] = kept
    m["hashed_files"] = {os.path.abspath(p): (sha256(p) if os.path.isfile(p) else "UNKNOWN: no such file") for p in hashed}
    m["described"] = []
    for i, cmd in enumerate(described):  # what a tool the run uses says of itself (versions, hashes): kept whole
        got = sh(cmd)
        name = f"described-{i}.txt"
        write(os.path.join(dest, name), got["output"] + "\n")
        m["described"].append({"command": cmd, "exit": got["exit"], "file": "provenance/" + name,
                               **({"unknown": got["unknown"]} if "unknown" in got else {})})
    dump(os.path.join(dest, "manifest.begin.json"), m)
    return m


def files_of(out):
    for root, _, files in os.walk(out):
        for f in sorted(files):
            p = os.path.join(root, f)
            if os.path.isfile(p) and not os.path.islink(p):
                yield os.path.relpath(p, out)


def check_sums(out):
    """SHA256SUMS of `out` against the files: (lines that agree, problems). Every listed file is hashed again."""
    path = os.path.join(out, "SHA256SUMS")
    if not os.path.isfile(path):
        return 0, ["no SHA256SUMS"]
    listed, good, differ, gone = {}, 0, [], []
    for line in open(path).read().splitlines():
        listed[line[66:]] = line[:64]
    for rel, want in listed.items():
        p = os.path.join(out, rel)
        if not os.path.isfile(p):
            gone.append(rel)
        elif sha256(p) != want:
            differ.append(rel)
        else:
            good += 1
    extra = [rel for rel in files_of(out) if rel not in listed and rel not in NOT_LISTED]
    some = lambda names: ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")
    return good, [x for x in [f"{len(differ)} files differ from SHA256SUMS: {some(differ)}" if differ else "",
                              f"{len(gone)} files of SHA256SUMS are gone: {some(gone)}" if gone else "",
                              f"{len(extra)} files are not in SHA256SUMS: {some(extra)}" if extra else ""] if x]


def finish(out, m, *, tasks, converter_configuration, commands, validation, scoring, results_files):
    """After the last task. Writes the manifest, SHA256SUMS of the whole directory, and the check."""
    dest = os.path.join(out, "provenance")
    m["finished"] = now()
    m["machine"]["loadavg_at_end"] = open("/proc/loadavg").read().strip() if os.path.exists("/proc/loadavg") else "UNKNOWN"
    m["configuration"]["converter"] = converter_configuration
    m["commands"] = commands
    m["tasks"] = {"count": len(tasks), "file": "provenance/tasks.tsv"}
    columns = ["subset", "task", "definition", "definition_sha256", "source", "source_sha256", "data_model",
               "expected", "outcome", "answer", "cpu_seconds", "wall_seconds", "cpu_limit", "wall_limit",
               "timed_out", "peak_rss_kb", "conversion_cpu_seconds", "conversion_wall_seconds", "conversion_ended_by",
               "conversion_peak_memory_bytes", "witness_cpu_seconds", "witness_wall_seconds", "witness_ended_by",
               "task_cpu_seconds", "task_cpu_limit", "report", "certificate", "obligations", "checker_status", "solver", "witness",
               "witness_file", "witness_own_check", "validation", "validation_ended_by", "validation_cpu_seconds",
               "validation_wall_seconds", "validation_peak_memory_bytes"]
    write(os.path.join(dest, "tasks.tsv"), "\t".join(columns) + "\n" + "".join(
        "\t".join(str(t.get(c, "")).replace("\t", " ").replace("\n", " ") for c in columns) + "\n" for t in tasks))
    m["versions"]["z3"]["reported_by_driver"] = sorted({t["solver"] for t in tasks if t.get("solver")})
    m["validation"] = validation
    m["scoring"] = scoring
    m["results_files"] = results_files
    dump(os.path.join(dest, "manifest.json"), m)
    sums = [f"{sha256(os.path.join(out, rel))}  {rel}\n" for rel in files_of(out) if rel not in NOT_LISTED]
    write(os.path.join(out, "SHA256SUMS"), "".join(sorted(sums, key=lambda l: l[66:])))
    return verify(out)


def verify(out, record=True):
    """Each of the twelve items of `out`: PRESENT, INCOMPLETE (with what is missing) or UNKNOWN.
    record=False: CHECK.json, CHECK.txt and CHECK.sha256 are not written."""
    dest = os.path.join(out, "provenance")
    try:
        m = json.load(open(os.path.join(dest, "manifest.json")))
    except (OSError, ValueError) as e:
        return _report(out, {k: ("UNKNOWN", "no manifest: " + str(e)) for k in ITEMS}, record)
    has = lambda *p: os.path.isfile(os.path.join(dest, *p))
    r = {}

    def item(k, problems):
        r[k] = ("PRESENT", "") if not problems else ("INCOMPLETE", "; ".join(problems))
    g = m.get("git", {}).get("repository", {})
    item(1, [x for x in ["commit unknown: " + g.get("unknown", "") if "commit" not in g else "",
                         "" if has("repository.working-tree.patch") else "no patch file",
                         "" if has("repository.status.txt") else "no status file"] if x])
    e = m.get("executables", {})
    item(2, [f"{k}: {e.get(k, {}).get('unknown', 'not recorded')}" for k in ("converter", "driver")
             if "sha256" not in e.get(k, {})])
    b = m.get("build", {})
    item(3, [x for x in [b.get("unknown", ""), "" if b.get("complete") or "unknown" in b else
                         (b.get("note") or f"{b.get('commands_run')} of {b.get('commands_of_target')} commands ran"),
                         "driver is not the one of the build directory" if not m.get("built_here") and "unknown" not in b else ""] if x])
    v = m.get("versions", {})
    bad = [k for k in ("CMAKE_CXX_COMPILER", "clang", "mlir-opt") if v.get(k, {}).get("exit") != 0]
    if v.get("LLVM_DIR", {}).get("git_commit", {}).get("exit") != 0:
        bad.append("LLVM/MLIR commit")
    if not v.get("z3", {}).get("reported_by_driver") or isinstance(v["z3"]["reported_by_driver"], str):
        bad.append("Z3 (no report names a solver)")
    item(4, ["no version of: " + ", ".join(bad)] if bad else [])
    mc = m.get("machine", {})
    item(5, [k + " not recorded" for k in ("lscpu", "mem_total", "os_release", "jobs")
             if not mc.get(k) or str(mc.get(k)).startswith("UNKNOWN")])
    c = m.get("configuration", {})
    d = c.get("driver", {})
    item(6, [x for x in [d.get("unknown", ""),
                         f"{len(d.get('declarations_not_read', []))} driver options not read" if d.get("declarations_not_read") else "",
                         "driver flags matching no option: " + " ".join(d.get("flags_not_matched", [])) if d.get("flags_not_matched") else "",
                         "no converter configuration" if not c.get("converter") else "",
                         "no command lines" if not m.get("commands") else "",
                         "defaults read from a source the driver was not built from in this run"
                         if not m.get("built_here") else ""] if x])
    bm = m.get("benchmark", {})
    item(7, [x for x in ["benchmark commit unknown: " + bm.get("unknown", "") if "commit" not in bm else "",
                         "" if has("tasks.tsv") else "no task list"] if x])
    rows = []
    if has("tasks.tsv"):
        lines = open(os.path.join(dest, "tasks.tsv")).read().splitlines()
        rows = [dict(zip(lines[0].split("\t"), l.split("\t"))) for l in lines[1:]]
    ran = [t for t in rows if t.get("outcome") not in ("NOT_CONVERTED", "")]
    p8 = [] if rows else ["no task"]
    for col in ("cpu_seconds", "wall_seconds", "wall_limit", "timed_out"):
        n = sum(1 for t in ran if t.get(col, "") == "")
        if n:
            p8.append(f"{n} tasks without {col}")
    if m.get("task_limits", {}).get("conversion_in_the_budget"):  # then every task has what its conversion used
        for col in ("conversion_cpu_seconds", "conversion_wall_seconds", "task_cpu_seconds", "task_cpu_limit"):
            n = sum(1 for t in rows if t.get(col, "") == "" and t.get("outcome") != "NOT_LIMITED")
            if n:
                p8.append(f"{n} tasks without {col}")
        n = sum(1 for t in rows if t.get("task_cpu_seconds") and t.get("task_cpu_limit")
                and float(t["task_cpu_seconds"]) > float(t["task_cpu_limit"]) + 1)
        if n:
            p8.append(f"{n} tasks with more CPU time than the limit of a task and a second")
    if m.get("task_limits", {}).get("witness_in_the_budget"):  # then every answer has what its witness export used
        for col in ("witness_cpu_seconds", "witness_wall_seconds", "witness_ended_by"):
            n = sum(1 for t in rows if t.get(col, "") == "" and t.get("answer") in ("true", "false"))
            if n:
                p8.append(f"{n} answers without {col}")
    n = sum(1 for t in ran if t.get("report") and not os.path.isfile(os.path.join(out, t["report"])))
    if n:
        p8.append(f"{n} reports missing")
    n = sum(1 for t in rows if t.get("witness") not in ("", "none", None) and not os.path.isfile(os.path.join(out, t.get("witness_file", "?"))))
    if n:
        p8.append(f"{n} witness files missing")
    item(8, p8)
    answered = [t for t in rows if t.get("answer") in ("true", "false")]
    p9 = []
    n = sum(1 for t in answered if not t.get("checker_status"))
    if n:
        p9.append(f"{n} answers without a checker status")
    made = [t for t in rows if t.get("witness") not in ("", "none", None)]
    n = sum(1 for t in made if not t.get("validation") or t["validation"].startswith("NOT_RUN"))
    if n:
        p9.append(f"{n} of {len(made)} witnesses not given to a validator")
    # a validator that could not be started, or not with its limits, validated nothing
    n = sum(1 for t in made if (t.get("validation") or "").startswith(("NOT_LIMITED", "no output")))
    if n:
        p9.append(f"{n} of {len(made)} validations did not run (NOT_LIMITED or no output)")
    bad = [d.get("command") for d in m.get("described", []) if isinstance(d, dict) and d.get("exit") not in (0, None)]
    if bad:
        p9.append(f"the description of the validator failed: {bad}")
    if answered and not made:
        p9.append("no witness written for any answer")
    item(9, p9)
    s = m.get("scoring", {})
    good, sum_problems = check_sums(out)
    item(10, sum_problems + [x for x in [
                          "scoring not run: " + s.get("not_run", "") if "not_run" in s else "",
                          f"scoring command failed (exit {s.get('exit')})" if s.get("exit") not in (0, None) else "",
                          "no scoring script kept" if "not_run" not in s and not s.get("scripts") else "",
                          "scored.tsv is not the table its records give (score.py rebuild)"
                          if s.get("table_rebuilt_from_the_records_is_the_table") is False else ""] if x])
    hashed = f"SHA256SUMS: {good} files hashed again, all as listed" if not sum_problems else ""
    item(11, [k + " missing" for k in ("started", "finished") if not m.get(k)])
    item(12, [] if has("manifest.begin.json") else ["the run did not make its directory (no manifest.begin.json)"])
    return _report(out, r, record, hashed)


def _report(out, r, record=True, hashed=""):
    formal = all(s == "PRESENT" for s, _ in r.values())
    lines = [f"{k:2}  {r[k][0]:10}  {ITEMS[k]}" + (f"\n      {r[k][1]}" if r[k][1] else "") for k in sorted(r)]
    if hashed:
        lines.append("\n" + hashed)
    lines.append("\nFORMAL: all twelve items present" if formal else
                 "\nNOT FORMAL: by the protocol, not to be used directly as submission data")
    text = "\n".join(lines) + "\n"
    dest = os.path.join(out, "provenance")
    if record and os.path.isdir(dest):
        for name, body in (("CHECK.json", json.dumps({"formal": formal, "checked": now(), "sha256sums": hashed, "items": {
                str(k): {"item": ITEMS[k], "status": r[k][0], "missing": r[k][1]} for k in sorted(r)}}, indent=1) + "\n"),
                           ("CHECK.txt", text)):
            with open(os.path.join(dest, name), "w") as f:  # the check may be repeated; the records are not
                f.write(body)
        with open(os.path.join(dest, "CHECK.sha256"), "w") as f:  # the three files SHA256SUMS cannot list
            for rel in NOT_LISTED[:3]:
                if os.path.isfile(os.path.join(out, rel)):
                    f.write(f"{sha256(os.path.join(out, rel))}  {rel}\n")
    return formal, text


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4) or sys.argv[1] != "verify" or sys.argv[3:] not in ([], ["--read-only"]):
        sys.exit(__doc__)
    ok, report = verify(sys.argv[2], record=len(sys.argv) == 3)
    print(report, end="")
    sys.exit(0 if ok else 1)
