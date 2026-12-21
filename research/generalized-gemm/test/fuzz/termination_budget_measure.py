#!/usr/bin/env python3
"""A small controlled measurement of where the termination analysis runs out of budget.

Three experiments over wrapping loops of the catalogue (test/lit/Inputs/gen_loops.py), each
function in its own process of generalized-gemm-termination-report with --log, so that
every solver query (stage, answer, milliseconds, the solver's reason for `unknown`) is on
record:

  width   the same functions at several bit widths, T2p on and off, the default budget
  budget  one width, T2p on, the resource limit and the timeout of one query varied
  classes one residue-class loop for each of the moduli 2, 4 and 8 (CLASSES below), at
          several widths

Hard limits: --wall seconds per function (the process is killed: WALL), --total seconds for
the whole run (what is not started by then is listed as SKIPPED), --jobs processes at most.
Nothing is repeated, so the times are single samples on a machine with other load: read
them as orders of magnitude. The counts of queries and answers do not depend on load,
except where a timeout decides an answer.

Output in --out: runs.csv (one row per run), queries.csv (one row per query), summary.txt,
the commands in commands.txt, and the traces in traces/ (gzip).
"""
import argparse
import concurrent.futures
import contextlib
import csv
import gzip
import io
import re
import runpy
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

SUBSET = ["a_wrap", "a_le_wrap", "b3_wrap", "b2_wrap", "g_u3", "g_ne1", "c_nsw", "c_wrap",
          "c4_wrap", "c_le_wrap", "c13_wrap", "c36_wrap", "c5111_wrap", "j_step_wrap", "h_dbl_wrap"]
# One table per modulus that needs that modulus, terminates for every n at i8 and has an odd
# common step there with no state violating descent (termination_periodic_model.py: c = 5,
# 5 and 3). At other widths that is not established by a model.
CLASSES = {2: [3, 7], 4: [3, 3, 7, 7], 8: [1, 5, 3, 1, 3, 3, 5, 3]}
FIELD = re.compile(r'(\w+)=("(?:[^"\\]|\\.)*"|\S+)')


def catalogue(generator, width):
    """The text gen_loops.py prints at this width, and its by_class."""
    saved, sys.argv = sys.argv, [str(generator), str(width)]
    try:
        with contextlib.redirect_stdout(io.StringIO()) as text:
            scope = runpy.run_path(str(generator))
    finally:
        sys.argv = saved
    return text.getvalue(), scope["by_class"]


def reason(detail, ms, timeout):
    """The solver's `unknown`, by cause. Z3 says "canceled" for a query stopped by either
    limit: it is counted as a timeout where the query ran for nine tenths of the timeout,
    and as the resource limit otherwise."""
    d = detail.lower()
    if "timeout" in d:
        return "timeout"
    if "resource" in d or "rlimit" in d:
        return "rlimit"
    if "canceled" in d:
        return "timeout" if ms.isdigit() and int(ms) * 10 >= timeout * 9 else "rlimit"
    return "other"


def one(job, args, out, start):
    experiment, width, function, source, timeout, rlimit, periodic = job
    name = f"{experiment}-i{width}-{function}-t{timeout}-r{rlimit}-p{int(periodic)}"
    row = dict(experiment=experiment, width=width, function=function, timeout_ms=timeout, rlimit=rlimit,
               periodic=int(periodic), verdict="", origin="", seconds="", queries=0, proposer_queries=0,
               sat=0, unsat=0, unknown=0, unknown_timeout=0, unknown_rlimit=0, unknown_other=0,
               max_query_ms=0, solver_ms=0, rank_candidates="", reason="")
    if time.time() - start > args.total:
        row["verdict"] = "SKIPPED"
        row["reason"] = "the total time limit was reached before this run started"
        return row, [], ""
    trace = out / "traces" / (name + ".log")
    command = [str(args.driver), str(source), f"--function={function}", f"--timeout-ms={timeout}",
               f"--rlimit={rlimit}", f"--periodic-ranks={'true' if periodic else 'false'}", f"--log={trace}"]
    began = time.time()
    killed = False
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=args.wall)
        status = done.returncode
    except subprocess.TimeoutExpired:
        killed, status = True, None
    row["seconds"] = round(time.time() - began, 2)
    queries = []
    if trace.exists():
        for line in trace.read_text(errors="replace").splitlines():
            f = {k: v.strip('"') for k, v in FIELD.findall(line)}
            if "answer" in f and "q" in f:
                cause = reason(f.get("detail", ""), f.get("ms", ""), timeout) if f["answer"] == "UNKNOWN" else ""
                queries.append(dict(run=name, q=f["q"], stage=f.get("stage", ""), answer=f["answer"],
                                    ms=f.get("ms", ""), bytes=f.get("bytes", ""), cause=cause,
                                    detail=f.get("detail", "")))
            if f.get("event") == "verdict":
                row["verdict"] = f.get("verdict", "")
                row["proposer_queries"] = f.get("q_proposer", "")
                row["rank_candidates"] = f.get("rank_candidates", "")
                row["reason"] = f.get("reason", "") or f.get("proposal_failure", "")
            if "rank at" in line and "origin=" in line and not row["origin"]:
                row["origin"] = f.get("origin", "")
        with gzip.open(str(trace) + ".gz", "wt") as packed:
            packed.write(trace.read_text(errors="replace"))
        trace.unlink()
    answers = Counter(q["answer"] for q in queries)
    causes = Counter(q["cause"] for q in queries if q["cause"])
    row.update(queries=len(queries), sat=answers["SAT"], unsat=answers["UNSAT"], unknown=answers["UNKNOWN"],
               unknown_timeout=causes["timeout"], unknown_rlimit=causes["rlimit"], unknown_other=causes["other"],
               max_query_ms=max([int(q["ms"]) for q in queries if q["ms"].isdigit()] or [0]),
               solver_ms=sum(int(q["ms"]) for q in queries if q["ms"].isdigit()))
    if killed:
        row["verdict"] = "WALL"
        row["reason"] = f"killed after {args.wall} s"
    elif status != 0 and not row["verdict"]:
        row["verdict"] = "ERROR"
        row["reason"] = (done.stderr or "")[-200:].replace("\n", " ")
    if not row["origin"] and not killed and status == 0:
        match = re.search(r'"origin": "([^"]*)"', done.stdout)
        row["origin"] = match.group(1) if match else ""
    return row, queries, " ".join(command)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--driver", required=True, type=Path)
    parser.add_argument("--generator", required=True, type=Path, help="test/lit/Inputs/gen_loops.py")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--widths", default="8,16,32,64")
    parser.add_argument("--budget-width", type=int, default=32)
    parser.add_argument("--rlimits", default="20000,200000,2000000,20000000")
    parser.add_argument("--timeouts", default="10,100,1000,10000")
    parser.add_argument("--wall", type=int, default=300)
    parser.add_argument("--total", type=int, default=2700)
    parser.add_argument("--jobs", type=int, default=3)
    args = parser.parse_args()
    if args.jobs > 4:
        parser.error("--jobs is at most 4")
    out = args.out
    (out / "traces").mkdir(parents=True, exist_ok=True)
    (out / "inputs").mkdir(exist_ok=True)
    widths = [int(w) for w in args.widths.split(",")]
    default_timeout, default_rlimit = 10000, 20000000

    jobs = []
    for width in sorted(set(widths + [args.budget_width])):
        text, by_class = catalogue(args.generator, width)
        source = out / "inputs" / f"loops{width}.mlir"
        source.write_text(text)
        family = out / "inputs" / f"classes{width}.mlir"
        names = []
        with family.open("w") as stream:
            for m, steps in CLASSES.items():
                names.append(f"k{m}_wrap")
                stream.write(by_class(names[-1], steps))
        if width in widths:
            for function in SUBSET:
                for periodic in (True, False):
                    jobs.append(("width", width, function, source, default_timeout, default_rlimit, periodic))
            for function in names:
                jobs.append(("classes", width, function, family, default_timeout, default_rlimit, True))
        if width == args.budget_width:
            for function in SUBSET:
                for rlimit in (int(r) for r in args.rlimits.split(",")):
                    if rlimit != default_rlimit or width not in widths:
                        jobs.append(("budget-rlimit", width, function, source, default_timeout, rlimit, True))
                for timeout in (int(t) for t in args.timeouts.split(",")):
                    if timeout != default_timeout:
                        jobs.append(("budget-timeout", width, function, source, timeout, default_rlimit, True))
    # The narrow widths first, so that a total limit cuts the costly end and says so.
    order = {"width": 0, "classes": 1, "budget-rlimit": 2, "budget-timeout": 3}
    jobs.sort(key=lambda j: (order[j[0]], j[1]))

    start = time.time()
    rows, queries, commands = [], [], []
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        for row, qs, command in pool.map(lambda j: one(j, args, out, start), jobs):
            rows.append(row)
            queries += qs
            if command:
                commands.append(command)
            print(f"{row['experiment']:14} i{row['width']:<2} {row['function']:12} t={row['timeout_ms']:<5} "
                  f"r={row['rlimit']:<8} p={row['periodic']} {row['verdict']:30} {row['seconds']:>7}s "
                  f"q={row['queries']:<4} unk={row['unknown']}", flush=True)
    with (out / "runs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out / "queries.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["run", "q", "stage", "answer", "ms", "bytes", "cause", "detail"])
        writer.writeheader()
        writer.writerows(queries)
    (out / "commands.txt").write_text("\n".join(commands) + "\n")

    def table(title, keys, select):
        lines = [title, " | ".join(k for k in keys) + " | runs | verdicts | seconds (sum, max) | queries | SAT | UNSAT | "
                 "UNKNOWN (timeout, rlimit, other) | max query ms"]
        groups = {}
        for row in rows:
            if select(row):
                groups.setdefault(tuple(row[k] for k in keys), []).append(row)
        for key, group in groups.items():
            verdicts = Counter(r["verdict"] for r in group)
            seconds = [float(r["seconds"] or 0) for r in group]
            lines.append(" | ".join(str(k) for k in key) + f" | {len(group)} | "
                         + ", ".join(f"{v} {n}" for v, n in sorted(verdicts.items()))
                         + f" | {sum(seconds):.1f}, {max(seconds):.1f} | {sum(r['queries'] for r in group)} | "
                         f"{sum(r['sat'] for r in group)} | {sum(r['unsat'] for r in group)} | "
                         f"{sum(r['unknown'] for r in group)} ({sum(r['unknown_timeout'] for r in group)}, "
                         f"{sum(r['unknown_rlimit'] for r in group)}, {sum(r['unknown_other'] for r in group)}) | "
                         f"{max(r['max_query_ms'] for r in group)}")
        return "\n".join(lines) + "\n"

    summary = f"total wall time {time.time() - start:.0f} s, {len(rows)} runs, jobs {args.jobs}, wall limit {args.wall} s per run\n\n"
    summary += table("width (default budget)", ["width", "periodic"], lambda r: r["experiment"] == "width") + "\n"
    summary += table("classes (default budget, T2p on)", ["width", "function"], lambda r: r["experiment"] == "classes") + "\n"
    summary += table("budget: rlimit", ["width", "rlimit"],
                     lambda r: r["experiment"] == "budget-rlimit" or
                     (r["experiment"] == "width" and r["width"] == args.budget_width and r["periodic"] == 1)) + "\n"
    summary += table("budget: timeout", ["width", "timeout_ms"],
                     lambda r: r["experiment"] == "budget-timeout" or
                     (r["experiment"] == "width" and r["width"] == args.budget_width and r["periodic"] == 1)) + "\n"
    (out / "summary.txt").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
