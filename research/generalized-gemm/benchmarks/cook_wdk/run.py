#!/usr/bin/env python3
"""Runs generalized-gemm-termination-report on every .mlir of a directory, one process per
program, each under a wall-clock limit; a crash or a timeout of one does not stop the rest.

    run.py --driver PATH --mlir DIR --out DIR [--wall 60] [--cpu S] [--jobs 3] [-- extra driver flags]

Writes results.tsv (one row per program) and raw/<name>.json, raw/<name>.stderr.
outcome is the verdict, or TIMEOUT (killed at the wall limit, or by the kernel at the CPU
limit of --cpu), or CRASH (another signal or a non-zero exit), or BAD_OUTPUT (exit 0 and no
JSON). seconds is wall time; cpu_seconds is user plus system time of the driver process, as
the kernel reports it when the process ends (os.wait4). peak_rss_kb is ru_maxrss of the same
report: the largest resident set the driver process had, in KiB (getrusage(2)). The driver is one
process; the conversion to MLIR is done before and is not in this number.

--used FILE (a table with the columns name, cpu_seconds, wall_seconds: what the conversion of each
program used): --cpu and --wall are then the limits of a program's conversion and analysis together,
and the analysis gets what the conversion left of each. cpu_limit and wall_limit of a row are those
the analysis was given. Where less than a second is left of one, the analysis is not started and the
row is a TIMEOUT by that limit.
"""
import argparse
import concurrent.futures
import json
import os
import queue
import resource
import signal
import subprocess
import sys
import threading
import time


def measured(cmd, wall, cpu, out_path, err_path):
    """Runs cmd; returns (exit code or -signal, wall seconds, CPU seconds, which limit ended it,
    peak resident set in KiB)."""
    def limit():
        if cpu:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 5))
    start = time.monotonic()
    with open(out_path, "wb") as out, open(err_path, "wb") as err:
        p = subprocess.Popen(cmd, stdout=out, stderr=err, preexec_fn=limit)
    hit = []
    timer = threading.Timer(wall, lambda: (hit.append("wall"), p.kill()))
    timer.start()
    _, status, usage = os.wait4(p.pid, 0)
    timer.cancel()
    p.returncode = os.waitstatus_to_exitcode(status)  # the process is reaped: Popen must not wait again
    # SIGXCPU is the soft limit itself.  The accounted time at that moment can read a fraction of a
    # millisecond under the limit, so it is not compared; SIGKILL has other senders, so there it is.
    if not hit and cpu and (p.returncode == -signal.SIGXCPU or
                            (p.returncode == -signal.SIGKILL and usage.ru_utime + usage.ru_stime >= cpu)):
        hit.append("cpu")
    return p.returncode, time.monotonic() - start, usage.ru_utime + usage.ru_stime, (hit or [""])[0], usage.ru_maxrss


def limited(cmd, wall, cpu, out_path, err_path, limiter, memory, cpus):
    """cmd under scripts/svcomp/limited.py: the limits are those of a control group of its own, on
    every process cmd starts, with a limit of memory and of CPUs besides. Returns what measured
    returns; the CPU seconds and the peak (KiB) are the group's, from the limiter's record. The
    fourth value is cpu, wall, memory, or "not limited" where the limits could not be put in place
    (the command was not run then)."""
    record = out_path + ".limits.json"
    words = [sys.executable, limiter, "--record", record, "--wall", str(wall), "--memory", memory,
             "--cpus", cpus] + (["--cpu", str(cpu)] if cpu else []) + ["--"] + cmd
    start = time.monotonic()
    with open(out_path, "wb") as out, open(err_path, "wb") as err:
        code = subprocess.run(words, stdout=out, stderr=err).returncode
    try:
        with open(record) as f:
            used = json.load(f)
    except (OSError, ValueError):
        return code, time.monotonic() - start, 0.0, "not limited", ""
    return (used.get("exit", code), time.monotonic() - start, float(used.get("cpu_seconds") or 0),
            used.get("terminated_by", ""), (used.get("peak_memory_bytes") or 0) // 1024)


def left(limit, used):
    """What is left of a limit (seconds; 0: there is none) after `used` of it, in hundredths, rounded down."""
    return int((limit - used) * 100) / 100 if limit else 0


def one(driver, path, wall, flags, raw, cpu=0, limits=None, used=None):
    name = os.path.splitext(os.path.basename(path))[0]
    spent = None
    if used is not None:  # (CPU seconds, wall seconds) of the conversion: the analysis gets the rest
        spent = {"cpu": cpu and left(cpu, used[0]), "wall": left(wall, used[1])}
        if not limits:
            spent["cpu"] = int(spent["cpu"])  # RLIMIT_CPU is in whole seconds
    cmd = [driver, path, "--index-bit-width=64"] + flags
    row = {"name": name, "outcome": "", "seconds": 0.0, "reason": "", "failure": "",
           "queries": "", "rank_candidates": "", "invariants": "", "origins": "",
           "stops": "", "exit": "", "command": " ".join(cmd),
           "cpu_seconds": "", "wall_limit": wall, "cpu_limit": cpu or "", "timed_out": "no", "peak_rss_kb": "",
           "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    out_path, err_path = os.path.join(raw, name + ".json"), os.path.join(raw, name + ".stderr")
    if spent is not None:
        over = [k for k in ("cpu", "wall") if (k == "wall" or cpu) and spent[k] < 1]
        row["wall_limit"], row["cpu_limit"] = spent["wall"], spent["cpu"] if cpu else ""
        if over:
            row.update(outcome="TIMEOUT", timed_out=over[0], cpu_seconds="0.00", exit="",
                       reason=f"not started: the conversion left {spent[over[0]]:g} s of the {over[0]} limit")
            return row
        wall, cpu = spent["wall"], spent["cpu"]
    if limits:  # (limiter, memory, CPUs): see limited()
        code, row["seconds"], used, hit, row["peak_rss_kb"] = limited(cmd, wall, cpu, out_path, err_path, *limits)
    else:
        code, row["seconds"], used, hit, row["peak_rss_kb"] = measured(cmd, wall, cpu, out_path, err_path)
    row["cpu_seconds"] = f"{used:.2f}"
    row["exit"] = code
    if hit in ("memory", "not limited"):  # neither is an answer, and neither is a timeout
        row["outcome"] = "OUT_OF_MEMORY" if hit == "memory" else "NOT_LIMITED"
        row["timed_out"] = hit
        return row
    if hit:
        row["outcome"] = "TIMEOUT"
        row["timed_out"] = hit
        return row
    if code != 0:
        row["outcome"] = "CRASH"
        with open(err_path, "rb") as f:
            row["reason"] = f.read().decode(errors="replace").strip().splitlines()[-1:] or ""
        row["reason"] = row["reason"][0][:200] if row["reason"] else ""
        return row
    try:
        with open(out_path, "rb") as f:
            report = json.loads(f.read())[0]
    except (ValueError, IndexError):
        row["outcome"] = "BAD_OUTPUT"
        return row
    row["outcome"] = report["verdict"]
    row["reason"] = report.get("reason", "")
    proposal = report.get("proposal", {})
    row["failure"] = proposal.get("failure", "")
    row["queries"] = proposal.get("queries", "")
    row["rank_candidates"] = proposal.get("rank_candidates", "")
    row["invariants"] = proposal.get("invariants_kept", "")
    origins = []

    def walk(levels):
        for level in levels or []:
            origins.append(level.get("origin", "?"))
            walk(level.get("children"))

    walk(report.get("certificate", {}).get("levels"))
    row["origins"] = " > ".join(origins)
    row["stops"] = ",".join(f"{s['kind']}:{s['status']}:{s['discharged']}/{s['sites']}"
                            for s in report.get("stops", []))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--mlir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wall", type=float, default=60)
    ap.add_argument("--cpu", type=int, default=0,
                    help="CPU seconds a program may use (RLIMIT_CPU); 0: no such limit")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--limiter", default="",
                    help="scripts/svcomp/limited.py: each program in a control group of its own, with --memory and "
                         "--cores; --cpu and --wall are then limits of the group. Without it: RLIMIT_CPU of the "
                         "driver process and no limit of memory or of CPUs")
    ap.add_argument("--memory", default="15GB", help="with --limiter: the memory a program may use")
    ap.add_argument("--cores", type=int, default=2,
                    help="with --limiter: the CPUs of a program, its own; jobs * cores CPUs are needed")
    ap.add_argument("--used", default="",
                    help="a table (name, cpu_seconds, wall_seconds) of what the conversion of each program used: "
                         "--cpu and --wall are then limits of conversion and analysis together")
    ap.add_argument("flags", nargs="*")
    a = ap.parse_args()
    used = None
    if a.used:
        with open(a.used) as f:
            lines = [l.split("\t") for l in f.read().splitlines()]
        col = {c: i for i, c in enumerate(lines[0])}
        used = {l[col["name"]]: (float(l[col["cpu_seconds"]]), float(l[col["wall_seconds"]])) for l in lines[1:]}
    slots = queue.Queue()  # with --limiter: the CPUs of each job, no CPU in two of them
    if a.limiter:
        usable = sorted(os.sched_getaffinity(0))
        if a.cores < 1 or a.jobs * a.cores > len(usable):
            ap.error(f"--jobs {a.jobs} with --cores {a.cores} needs {a.jobs * a.cores} CPUs; {len(usable)} are usable")
        for j in range(a.jobs):
            slots.put(",".join(str(c) for c in usable[j * a.cores:(j + 1) * a.cores]))
    raw = os.path.join(a.out, "raw")
    os.makedirs(raw, exist_ok=True)
    files = sorted(os.path.join(a.mlir, f) for f in os.listdir(a.mlir) if f.endswith(".mlir"))
    start = time.monotonic()
    columns = ["name", "outcome", "seconds", "reason", "failure", "queries", "rank_candidates",
               "invariants", "origins", "stops", "exit", "command",
               "cpu_seconds", "wall_limit", "cpu_limit", "timed_out", "started", "peak_rss_kb"]
    text = lambda row: "\t".join(str(row[c]).replace("\t", " ").replace("\n", " ") for c in columns) + "\n"
    # results.partial.tsv: each program as it ends, so that a run that is interrupted keeps them
    partial = open(os.path.join(a.out, "results.partial.tsv"), "w")
    partial.write("\t".join(columns) + "\n"); partial.flush()
    lock = threading.Lock()

    def job(path):
        spent = None
        if used is not None:
            name = os.path.splitext(os.path.basename(path))[0]
            if name not in used:
                raise SystemExit(f"run.py: --used {a.used} has no line for {name}")
            spent = used[name]
        if a.limiter:
            cpus = slots.get()
            try:
                row = one(a.driver, path, a.wall, a.flags, raw, a.cpu, (a.limiter, a.memory, cpus), spent)
            finally:
                slots.put(cpus)
        else:
            row = one(a.driver, path, a.wall, a.flags, raw, a.cpu, used=spent)
        row["seconds"] = f"{row['seconds']:.2f}"
        with lock:
            partial.write(text(row)); partial.flush()
        return row
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(job, files))
    partial.close()
    with open(os.path.join(a.out, "results.tsv"), "w") as f:
        f.write("\t".join(columns) + "\n")
        for row in rows:
            f.write(text(row))
    count = {}
    for row in rows:
        count[row["outcome"]] = count.get(row["outcome"], 0) + 1
    print(f"{len(rows)} programs, {time.monotonic() - start:.0f} s wall, jobs={a.jobs}, limit={a.wall} s")
    for k in sorted(count):
        print(f"  {k}: {count[k]}")


if __name__ == "__main__":
    main()
