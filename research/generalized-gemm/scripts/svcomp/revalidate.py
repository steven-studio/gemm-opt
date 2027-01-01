#!/usr/bin/env python3
"""The witnesses of a finished run of run_termination.py, given to a validator again; the analysis is
not run again and the directory of the run is only read.

    revalidate.py RUN_DIR NEW_DIR --property PRP --validator "CMD" [--second-validator "CMD"]
                  [--task TASK]... [--jobs 3] [--cores 2] [--describe-cmd "CMD"]...
                  [--score-cmd "CMD with {scored} and {out}"] [--limit N]

For every task of RUN_DIR/scored.tsv with a witness: CMD WITNESS PROGRAM PRP DATA_MODEL KIND
NEW_DIR/SUBSET/TASK.validation, the interface of run_termination.py --validator; the last line it
prints is the result. Before that, the witness is hashed and compared with RUN_DIR/SHA256SUMS and
the program with RUN_DIR/provenance/tasks.tsv: what is validated is what the run wrote and read.
A file that differs stops the script.

--second-validator: a witness that the first validator does not confirm is given to this one too, with
the same arguments and NEW_DIR/SUBSET/TASK.second-validation. Both results are kept, each in a column
of its own, and score.py counts an answer that either of them confirms. A confirmation is what the
competition counts; it is no evidence that the witness is right (see validate_cpachecker.py).
--task TASK (as in the column task; may be repeated): only the witnesses of these tasks. The rows
of the others stay in scored.tsv as the run has them; validations.tsv lists what was validated now.

--jobs validations at a time, each with --cores CPUs of its own, told to the validator's limiter
in $GG_LIMITED_CPUS (limited.py); jobs * cores must not be more than the CPUs usable.

NEW_DIR (new; nothing is written anywhere else):
  scored.tsv          RUN_DIR/scored.tsv with the column validation as found now; with a second
                      validator one column more, second_validation (empty: it was not asked)
  validations.tsv     per witness: the result of the run, the result now, and what the validator's
                      process tree used (from its limits.json, where the validator writes one);
                      with a second validator the same of it (second_...), and confirmed_by
  SUBSET/TASK.validation/, TASK.validation.txt   everything the validator wrote and printed;
                      of the second: TASK.second-validation/, TASK.second-validation.txt
  score/              what --score-cmd wrote
  revalidation.json   the command, both git states, the machine, start and end, the description of
                      the validator (--describe-cmd), the hash of RUN_DIR/SHA256SUMS
  SHA256SUMS          every file above; hashed again at the end
"""
import argparse, concurrent.futures, json, os, queue, shlex, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
USED = ["now", "ended_by", "cpu_seconds", "wall_seconds", "peak_memory_bytes", "cpus"]  # of one validation
sys.path.insert(0, HERE)
import provenance  # noqa: E402
import score  # noqa: E402


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run"); ap.add_argument("new")
    ap.add_argument("--property", required=True)
    ap.add_argument("--validator", required=True)
    ap.add_argument("--second-validator", default="")
    ap.add_argument("--task", action="append", default=[])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--cores", type=int, default=2)
    ap.add_argument("--describe-cmd", action="append", default=[])
    ap.add_argument("--score-cmd")
    ap.add_argument("--limit", type=int, default=0, help="only the first N witnesses (a trial; the tables are then of a part)")
    a = ap.parse_args(argv)
    usable = sorted(os.sched_getaffinity(0))
    if a.jobs * a.cores > len(usable):
        ap.error(f"{a.jobs} jobs of {a.cores} cores: more than the {len(usable)} CPUs usable")
    if a.limit and a.task:
        ap.error("--limit or --task, not both")
    slots = queue.Queue()
    for i in range(a.jobs):
        slots.put(",".join(str(c) for c in usable[i * a.cores:(i + 1) * a.cores]))
    inside = os.path.relpath(os.path.realpath(a.new), os.path.realpath(a.run))
    if inside == "." or not inside.startswith(".."):
        sys.exit(f"{a.new} is inside {a.run}: the directory of the run is only read")
    listed = {l[66:]: l[:64] for l in open(os.path.join(a.run, "SHA256SUMS")).read().splitlines()}
    for name in ("scored.tsv", os.path.join("provenance", "tasks.tsv")):  # the two tables everything below is read from
        if provenance.sha256(os.path.join(a.run, name)) != listed.get(name):
            sys.exit(f"{os.path.join(a.run, name)}: not the file of RUN_DIR/SHA256SUMS")
    try:  # the property file of the run, where the run recorded it
        recorded = json.load(open(os.path.join(a.run, "provenance", "manifest.json"))).get("hashed_files", {})
    except (OSError, ValueError):
        recorded = {}
    of_the_run = {h for p, h in recorded.items() if p.endswith(".prp")}  # whatever the file given here is called
    if of_the_run and provenance.sha256(a.property) not in of_the_run:
        sys.exit(f"{a.property}: not the property file the run read ({', '.join(sorted(of_the_run))})")
    property_record = {"path": os.path.abspath(a.property), "sha256": provenance.sha256(a.property),
                       "of_the_run": "the same" if of_the_run else "UNKNOWN: the run did not record the hash of its property file"}
    print("property file:", property_record["sha256"], "-", property_record["of_the_run"], flush=True)
    head, rows = score.table(os.path.join(a.run, "scored.tsv"))
    _, tasks = score.table(os.path.join(a.run, "provenance", "tasks.tsv"))
    by_task = {(t["subset"], t["task"]): t for t in tasks}
    validator, second = shlex.split(a.validator), shlex.split(a.second_validator)
    todo = [r for r in rows if r["witness"] not in ("", "none")]
    without = sorted(set(a.task) - {r["task"] for r in todo})
    if without:
        sys.exit(f"{a.run} has no witness for: {', '.join(without)}")
    if a.task:
        todo = [r for r in todo if r["task"] in a.task]
    scripts = [os.path.join(HERE, s) for s in ("revalidate.py", "provenance.py", "score.py", "rank_meta.py", "limited.py")]
    scripts += [os.path.abspath(w) for w in validator + second if os.path.isfile(w) and w.endswith((".py", ".sh"))]
    if len({os.path.basename(p) for p in scripts}) != len(set(scripts)):
        sys.exit("two scripts of one name: NEW_DIR keeps a copy of each under its name")
    provenance.new_directory(a.new)
    started = provenance.now()
    if a.limit:
        todo = todo[:a.limit]
    for r in todo:  # everything is compared before anything is run
        t = by_task[(r["subset"], r["task"])]
        if provenance.sha256(os.path.join(a.run, t["witness_file"])) != listed.get(t["witness_file"]):
            sys.exit(f"{t['witness_file']}: not the witness of RUN_DIR/SHA256SUMS")
        if provenance.sha256(t["source"]) != t["source_sha256"]:
            sys.exit(f"{t['source']}: not the program the run read")

    dest = os.path.join(a.new, "provenance"); os.makedirs(os.path.join(dest, "scripts"))
    kept = {}  # the scripts and the checkout as they are before the first validation
    for p in scripts:
        shutil.copyfile(p, os.path.join(dest, "scripts", os.path.basename(p)))
        kept[os.path.basename(p)] = {"path": p, "sha256": provenance.sha256(p)}
    repo = provenance.git_state(HERE, dest, "repository")
    machine = provenance.machine(a.jobs)
    described = []
    for i, c in enumerate(a.describe_cmd):
        got = provenance.sh(shlex.split(c))
        provenance.write(os.path.join(dest, f"described-{i}.txt"), got["output"] + "\n")
        described.append({"command": got["command"], "exit": got["exit"], "file": f"provenance/described-{i}.txt"})

    def ask(validator, r, suffix):
        """One validator and one witness: what it said, and what its process tree used."""
        t = by_task[(r["subset"], r["task"])]
        base = os.path.splitext(os.path.basename(t["witness_file"]))[0]
        sub = os.path.join(a.new, r["subset"]); os.makedirs(sub, exist_ok=True)
        vdir = os.path.join(sub, base + suffix); os.makedirs(vdir)
        cmd = validator + [os.path.join(a.run, t["witness_file"]), t["source"], a.property, t["data_model"], r["witness"], vdir]
        cpus = slots.get()
        try:
            v = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=dict(os.environ, GG_LIMITED_CPUS=cpus))
        finally:
            slots.put(cpus)
        with open(os.path.join(sub, base + suffix + ".txt"), "x") as f:
            f.write("$ GG_LIMITED_CPUS=" + cpus + " " + " ".join(cmd) + "\n" + v.stdout + v.stderr + f"[exit {v.returncode}]\n")
        last = [l for l in v.stdout.strip().splitlines() if l.strip()]
        try:
            used = json.load(open(os.path.join(vdir, "limits.json")))
        except (OSError, ValueError):
            used = {}
        return {"now": (last[-1].strip() if last else "no output") + f" (exit {v.returncode})",
                "ended_by": (used.get("terminated_by") or "itself") if used else "UNKNOWN: no limits.json",
                "cpu_seconds": used.get("cpu_seconds", ""), "wall_seconds": used.get("wall_seconds", ""),
                "peak_memory_bytes": used.get("peak_memory_bytes", ""), "cpus": cpus}

    def one(r):
        got = {"subset": r["subset"], "task": r["task"], "witness": r["witness"], "in_the_run": r["validation"],
               **ask(validator, r, ".validation")}
        if second:
            first = score.confirmed({"answer": r["answer"], "validation": got["now"]})
            then = dict.fromkeys(USED, "") if first else ask(second, r, ".second-validation")
            got.update({"second_" + k: then[k] for k in USED})
            got["confirmed_by"] = "the first" if first else "the second" if score.confirmed(
                {"answer": r["answer"], "validation": then["now"]}) else "none"
        return got
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as pool:
        done = list(pool.map(one, todo))
    new = {(d["subset"], d["task"]): d for d in done}
    columns = ["subset", "task", "witness", "in_the_run"] + USED + (["second_" + k for k in USED] + ["confirmed_by"] if second else [])
    with open(os.path.join(a.new, "validations.tsv"), "x") as f:
        f.write("\t".join(columns) + "\n" + "".join("\t".join(str(d[c]).replace("\t", " ") for c in columns) + "\n" for d in done))
    with open(os.path.join(a.new, "scored.tsv"), "x") as f:
        head = head + ["second_validation"] if second else head
        f.write("\t".join(head) + "\n")
        for r in rows:
            d = new.get((r["subset"], r["task"]))
            r = {**r, "second_validation": d["second_now"] if d and second else ""}
            if d:
                r["validation"] = d["now"]
            elif a.limit and r["witness"] not in ("", "none"):
                r["validation"] = "NOT_RUN: outside --limit"
            f.write("\t".join(r[c] for c in head) + "\n")
    scoring = {"not_run": "no --score-cmd"}
    if a.score_cmd:
        sdir = os.path.join(a.new, "score"); os.makedirs(sdir)
        cmd = [x.replace("{scored}", os.path.join(a.new, "scored.tsv")).replace("{out}", sdir) for x in shlex.split(a.score_cmd)]
        p = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        open(os.path.join(sdir, "score-cmd.log"), "x").write("$ " + " ".join(cmd) + "\n" + p.stdout + p.stderr)
        scoring = {"command": cmd, "exit": p.returncode, "log": "score/score-cmd.log"}
    machine["loadavg_at_end"] = open("/proc/loadavg").read().strip()
    provenance.dump(os.path.join(a.new, "revalidation.json"), {
        "what": "witness validation alone, of a finished run; the analysis was not run again",
        "argv": sys.argv, "cwd": os.getcwd(), "started": started, "finished": provenance.now(),
        "run": {"path": os.path.abspath(a.run), "SHA256SUMS_sha256": provenance.sha256(os.path.join(a.run, "SHA256SUMS")),
                "manifest_commit": json.load(open(os.path.join(a.run, "provenance", "manifest.json")))["git"]["repository"].get("commit", "UNKNOWN")},
        "property_file": property_record, "git_of_these_scripts": repo, "scripts": kept, "validator": validator, "second_validator": second or None,
        "described": described, "tasks": a.task or None,
        "jobs": a.jobs, "cores_per_validation": a.cores, "witnesses": len(todo), "limit": a.limit or None,
        "witnesses_and_programs": "each hashed and found as RUN_DIR recorded it, before the first validation",
        "machine": machine, "scoring": scoring,
        "environment": {k: v for k, v in sorted(os.environ.items()) if k.startswith("GG_")}})
    sums = [f"{provenance.sha256(os.path.join(a.new, rel))}  {rel}\n" for rel in provenance.files_of(a.new) if rel != "SHA256SUMS"]
    provenance.write(os.path.join(a.new, "SHA256SUMS"), "".join(sorted(sums, key=lambda l: l[66:])))
    good, problems = provenance.check_sums(a.new)
    print(f"{len(done)} witnesses validated again; SHA256SUMS: {good} files hashed again" + ("; PROBLEMS: " + "; ".join(problems) if problems else ", all as listed"))
    return 1 if problems or scoring.get("exit") not in (0, None) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
