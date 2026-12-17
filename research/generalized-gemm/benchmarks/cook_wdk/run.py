#!/usr/bin/env python3
"""Runs generalized-gemm-termination-report on every .mlir of a directory, one process per
program, each under a wall-clock limit; a crash or a timeout of one does not stop the rest.

    run.py --driver PATH --mlir DIR --out DIR [--wall 60] [--jobs 3] [-- extra driver flags]

Writes results.tsv (one row per program) and raw/<name>.json, raw/<name>.stderr.
outcome is the verdict, or TIMEOUT (killed at the wall limit), or CRASH (a signal or a
non-zero exit), or BAD_OUTPUT (exit 0 and no JSON).
"""
import argparse
import concurrent.futures
import json
import os
import resource
import subprocess
import time


def one(driver, path, wall, flags, raw):
    name = os.path.splitext(os.path.basename(path))[0]
    cmd = [driver, path, "--index-bit-width=64"] + flags
    start = time.monotonic()
    row = {"name": name, "outcome": "", "seconds": 0.0, "reason": "", "failure": "",
           "queries": "", "rank_candidates": "", "invariants": "", "origins": "",
           "stops": "", "exit": "", "command": " ".join(cmd)}
    try:
        done = subprocess.run(cmd, capture_output=True, timeout=wall)
        row["seconds"] = time.monotonic() - start
        row["exit"] = done.returncode
        with open(os.path.join(raw, name + ".stderr"), "wb") as f:
            f.write(done.stderr)
        with open(os.path.join(raw, name + ".json"), "wb") as f:
            f.write(done.stdout)
        if done.returncode != 0:
            row["outcome"] = "CRASH"
            row["reason"] = done.stderr.decode(errors="replace").strip().splitlines()[-1:] or ""
            row["reason"] = row["reason"][0][:200] if row["reason"] else ""
            return row
        try:
            report = json.loads(done.stdout)[0]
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
    except subprocess.TimeoutExpired as e:
        row["seconds"] = time.monotonic() - start
        row["outcome"] = "TIMEOUT"
        with open(os.path.join(raw, name + ".stderr"), "wb") as f:
            f.write(e.stderr or b"")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--mlir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--wall", type=float, default=60)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("flags", nargs="*")
    a = ap.parse_args()
    raw = os.path.join(a.out, "raw")
    os.makedirs(raw, exist_ok=True)
    files = sorted(os.path.join(a.mlir, f) for f in os.listdir(a.mlir) if f.endswith(".mlir"))
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(lambda p: one(a.driver, p, a.wall, a.flags, raw), files))
    columns = ["name", "outcome", "seconds", "reason", "failure", "queries", "rank_candidates",
               "invariants", "origins", "stops", "exit", "command"]
    with open(os.path.join(a.out, "results.tsv"), "w") as f:
        f.write("\t".join(columns) + "\n")
        for row in rows:
            row["seconds"] = f"{row['seconds']:.2f}"
            f.write("\t".join(str(row[c]).replace("\t", " ").replace("\n", " ") for c in columns) + "\n")
    count = {}
    for row in rows:
        count[row["outcome"]] = count.get(row["outcome"], 0) + 1
    print(f"{len(rows)} programs, {time.monotonic() - start:.0f} s wall, jobs={a.jobs}, limit={a.wall} s")
    for k in sorted(count):
        print(f"  {k}: {count[k]}")


if __name__ == "__main__":
    main()
