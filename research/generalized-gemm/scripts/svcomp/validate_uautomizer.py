#!/usr/bin/env python3
"""UAutomizer as validator of one witness, under the validator limits of SV-COMP 2026, enforced on
the whole process tree (limited.py).

    validate_uautomizer.py --ultimate DIR --java-bin DIR [limits] WITNESS PROGRAM PROPERTY DATA_MODEL KIND OUT_DIR
        The interface of run_termination.py --validator and of revalidate.py: give them
        "validate_uautomizer.py --ultimate DIR --java-bin DIR". KIND: correctness or violation.
        OUT_DIR gets output.txt (everything UAutomizer prints), limits.json (limited.py's record) and
        the witness files UAutomizer writes. Two lines are printed; the last one is the result.

    validate_uautomizer.py describe --ultimate DIR --java-bin DIR
        JSON: the versions the validator and the JVM print, the SHA-256 of Ultimate.py and of the
        java program, and for both installations the number of files and one SHA-256 over the
        sorted list "sha256  path" of every file in them. Once a run, not once a witness
        (run_termination.py --describe-cmd).

DIR of --ultimate holds Ultimate.py; DIR of --java-bin holds java. Neither is part of gemm-opt and
neither is needed by its analysis: a validator is a second opinion on a witness.

Limits (rules.php of SV-COMP 2026, "Witnesses", as saved on 2026-12-23): 2 processing units,
7 GB, 90 s of CPU time for a violation witness, 300 s for a correctness witness. Defaults here;
--violation-cpu, --correctness-cpu, --memory, --cores change them, and what was used is in
limits.json. Wall time: --wall-factor times the CPU limit (default 2), a backstop of ours.
Not as in the competition: the machine, and BenchExec (limited.py uses the same kernel
interface, cgroup v2, and is not BenchExec).

Result (last line): what UAutomizer prints after "Result:", e.g. TRUE, FALSE(TERM), UNKNOWN, or
  TIMEOUT (CPU limit)      the process tree used the CPU limit and was ended, whatever it had printed
  OUT_OF_MEMORY            the kernel ended it at the memory limit
  TIMEOUT (wall limit)     the backstop
  NOT_LIMITED              limited.py left no record: the limits could not be put in place (then
                           UAutomizer was not run), or the limiter ended before it wrote one
  NOT_RUN (why)            the validator is not installed where it was said to be, or OUT_DIR
                           already holds a validation
  NO_RESULT                it ended by itself and printed no result
A result printed by a run that a limit ended is not a result: it is in output.txt and is not reported.
"""
import argparse, hashlib, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OVER = {"cpu": "TIMEOUT (CPU limit)", "memory": "OUT_OF_MEMORY", "wall": "TIMEOUT (wall limit)"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tree(root):
    """(files, SHA-256 of the sorted lines "sha256  relative path"). Links are listed by their target's name."""
    lines = []
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            rel = os.path.relpath(p, root)
            lines.append(("link:" + os.readlink(p) if os.path.islink(p) else sha256(p)) + "  " + rel + "\n")
    lines.sort(key=lambda l: l.split("  ", 1)[1])
    return len(lines), hashlib.sha256("".join(lines).encode()).hexdigest()


def printed(cmd, env):
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
        return {"command": cmd, "exit": p.returncode, "output": (p.stdout + p.stderr).strip()}
    except OSError as e:
        return {"command": cmd, "exit": None, "output": "", "unknown": str(e)}


def describe(a, env):
    java = os.path.realpath(os.path.join(a.java_bin, "java"))
    jdk = os.path.dirname(os.path.dirname(java))
    out = {"validator": "UAutomizer", "ultimate_dir": os.path.realpath(a.ultimate),
           "ultimate_version": printed([os.path.join(a.ultimate, "Ultimate.py"), "--version"], env),
           "Ultimate.py_sha256": sha256(os.path.join(a.ultimate, "Ultimate.py")),
           "java": java, "java_sha256": sha256(java), "java_version": printed([java, "-version"], env),
           "jdk_dir": jdk,
           "jdk_release": open(os.path.join(jdk, "release")).read() if os.path.isfile(os.path.join(jdk, "release"))
           else "UNKNOWN: no file `release` in " + jdk,
           "wrapper_sha256": sha256(os.path.abspath(__file__)), "limited.py_sha256": sha256(os.path.join(HERE, "limited.py"))}
    for key, root in (("ultimate_tree", a.ultimate), ("jdk_tree", jdk)):
        n, h = tree(os.path.realpath(root))
        out[key] = {"files": n, "sha256_of_the_sorted_list": h}
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ultimate", required=True)
    ap.add_argument("--java-bin", required=True)
    ap.add_argument("--violation-cpu", type=float, default=90)
    ap.add_argument("--correctness-cpu", type=float, default=300)
    ap.add_argument("--memory", default="7GB")
    ap.add_argument("--cores", type=int, default=2)
    ap.add_argument("--wall-factor", type=float, default=2)
    ap.add_argument("rest", nargs="+")
    a = ap.parse_args(argv)
    env = dict(os.environ, PATH=os.path.abspath(a.java_bin) + os.pathsep + os.environ.get("PATH", ""))
    if a.rest == ["describe"]:
        return describe(a, env)
    if len(a.rest) != 6 or a.rest[4] not in ("correctness", "violation"):
        ap.error("WITNESS PROGRAM PROPERTY DATA_MODEL KIND OUT_DIR, or: describe")
    witness, program, prp = (os.path.realpath(p) for p in a.rest[:3])
    model, kind, out = a.rest[3], a.rest[4], os.path.realpath(a.rest[5])
    cpu = a.correctness_cpu if kind == "correctness" else a.violation_cpu
    data = os.path.join(out, "data")
    record = os.path.join(out, "limits.json")
    for old in (record, os.path.join(out, "output.txt")):
        if os.path.lexists(old):  # what an earlier validation left is not the result of this one
            print(f"validator: {old} exists: OUT_DIR holds an earlier validation; UAutomizer was not run")
            print("NOT_RUN (the directory of the validation is not new)")
            return 0
    for need in (os.path.join(os.path.realpath(a.ultimate), "Ultimate.py"), os.path.join(os.path.abspath(a.java_bin), "java")):
        if not os.path.exists(need):
            print(f"validator: {need} is not there; UAutomizer was not run")
            print("NOT_RUN (the validator is not installed where it was said to be)")
            return 0
    os.makedirs(data, exist_ok=True)
    cmd = [sys.executable, os.path.join(HERE, "limited.py"), "--record", record, "--cpu", str(cpu),
           "--wall", str(a.wall_factor * cpu), "--memory", a.memory, "--cores", str(a.cores),
           "--stdout", os.path.join(out, "output.txt"), "--",
           os.path.join(os.path.realpath(a.ultimate), "Ultimate.py"), "--spec", prp,
           "--architecture", "32bit" if model == "ILP32" else "64bit", "--file", program, "--validate", witness,
           "--witness-type", kind + "_witness", "--data", data, "--witness-dir", out, "--full-output"]
    code = subprocess.run(cmd, env=env, cwd=out).returncode
    subprocess.run(["rm", "-rf", data])
    try:
        r = json.load(open(record))
    except (OSError, ValueError):
        print(f"validator: UAutomizer; limited.py exit {code} and no record: the limits were not put in place, or the "
              "limiter ended before it wrote its record; no result is taken from this validation")
        print("NOT_LIMITED")
        return 0
    print(f"validator: UAutomizer; limits on the process tree: CPU {cpu:g} s, {a.cores} cores, memory {a.memory}, "
          f"wall {a.wall_factor * cpu:g} s; used: CPU {r['cpu_seconds']:.2f} s, wall {r['wall_seconds']:.2f} s, "
          f"peak memory {r['peak_memory_bytes']} bytes; exit {r['exit']}; ended by: {r['terminated_by'] or 'itself'}")
    if r["terminated_by"]:
        print(OVER.get(r["terminated_by"], "ENDED (" + r["terminated_by"] + ")"))
        return 0
    result = ""
    try:
        lines = open(os.path.join(out, "output.txt"), errors="replace").read().splitlines()
        for i, l in enumerate(lines):
            if l.startswith("Result:") and i + 1 < len(lines):
                result = lines[i + 1].strip()
    except OSError:
        pass
    print(result or "NO_RESULT")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
