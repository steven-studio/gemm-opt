#!/usr/bin/env python3
"""CPAchecker 4.2.2 as validator of one violation witness for termination, under the validator
limits of SV-COMP 2026, enforced on the whole process tree (limited.py).

    validate_cpachecker.py --cpachecker DIR --java-bin DIR [limits] WITNESS PROGRAM PROPERTY DATA_MODEL KIND OUT_DIR
        The interface of validate_uautomizer.py, for revalidate.py --second-validator. KIND: violation
        (a correctness witness is not given to CPAchecker by this script: NOT_RUN). OUT_DIR gets
        output.txt (everything CPAchecker prints), limits.json (limited.py's record) and files/
        (what CPAchecker writes). Two lines are printed; the last one is the result.

    validate_cpachecker.py --cpachecker DIR --java-bin DIR describe
        JSON: the version CPAchecker prints, the files of DIR (their number and one SHA-256 over all
        of them), the JVM. Exit 1 where DIR is not the release named below.

DIR of --cpachecker is the release file CPAchecker-4.2.2-unix.zip (doi 10.5281/zenodo.17777566,
SHA-256 183adce15ced2641784dd16dd1dda3c4d88bb463674d8adb688fb28c3656525f), unpacked. Every file of
DIR is hashed before every validation (about half a second): where DIR is not that release, file
for file, CPAchecker is not run. By hand, inside DIR, the same number:
    find . -type f -printf '%P\\n' | LC_ALL=C sort | xargs -d '\\n' sha256sum | sha256sum
--release-sha256 names another one. CPAchecker is not part of gemm-opt and its analysis does not need it.

What a confirmation is worth. In SV-COMP 2026 an answer `false` counts when at least one validator
confirms its witness, and there CPAchecker confirms witnesses that UAutomizer leaves undecided. It is
no evidence that the witness is right: measured 2027-01-01, this command confirmed two witnesses
written wrong on purpose, for programs that end on every input (testdata/replay/*.wrong.yml).
What shows that a run goes on for ever is replay_witness.py.

Command line: that of the official logs of SV-COMP 2026 ("validation of violation witnesses v2",
C.termination, CPAchecker 4.2.2), with other paths and --output-path. Limits: those of a violation
witness there, 2 processing units, 7 GB, 90 s of CPU time; --cpu, --memory, --cores change them, and
what was used is in limits.json. Wall time: --wall-factor times the CPU limit (default 2), a
backstop of ours. Not as in the competition: the machine, and BenchExec.

Result (last line): FALSE(TERM) where CPAchecker says that the property termination is violated;
TRUE or UNKNOWN as it says; otherwise the lines of validate_uautomizer.py: TIMEOUT (CPU limit),
TIMEOUT (wall limit), OUT_OF_MEMORY, NOT_LIMITED, NOT_RUN (why), NO_RESULT. Only FALSE(TERM) is a
confirmation (score.py).
"""
import argparse, hashlib, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from provenance import sh, sha256  # noqa: E402

VERSION = "4.2.2"
RELEASE = "e7af8d5320b3ea53745389c99fdeb502b7e5a57b009956b7bc67f612735a6950"  # 1175 files
OVER = {"cpu": "TIMEOUT (CPU limit)", "memory": "OUT_OF_MEMORY", "wall": "TIMEOUT (wall limit)"}
OPTIONS = """--violation-witness-validation --heap 5000m --benchmark
--option witness.checkProgramHash=false
--option cpa.predicate.memoryAllocationsAlwaysSucceed=true
--option cpa.smg.memoryAllocationFunctions=malloc,__kmalloc,kmalloc,kzalloc,kzalloc_node,ldv_zalloc,ldv_malloc
--option cpa.smg.arrayAllocationFunctions=calloc,kmalloc_array,kcalloc
--option cpa.smg.zeroingMemoryAllocation=calloc,kzalloc,kcalloc,kzalloc_node,ldv_zalloc
--option cpa.smg.deallocationFunctions=free,kfree,kfree_const""".split()


def tree(root):
    """(files, SHA-256 over the sorted lines "sha256  relative path"); a link is listed by what it points to."""
    names = sorted(os.path.relpath(os.path.join(d, f), root) for d, _, files in os.walk(root) for f in files)
    lines = [("link:" + os.readlink(p) if os.path.islink(p) else sha256(p)) + "  " + f + "\n"
             for f in names for p in [os.path.join(root, f)]]
    return len(lines), hashlib.sha256("".join(lines).encode()).hexdigest()


def result_of(text):
    """What CPAchecker printed as its result, in the words score.py reads."""
    said = re.findall(r"^Verification result: (TRUE|FALSE|UNKNOWN)\b(.*)$", text, re.M)
    if not said:
        return "NO_RESULT"
    word, rest = said[-1]
    return word if word != "FALSE" else "FALSE(TERM)" if "(termination)" in rest else "FALSE, of another property:" + rest


def step_of(text):
    """Which of its analyses, tried in turn, gave the result: they are not worth the same."""
    steps = re.findall(r"^Loading analysis (\d+) from file .*/([^/]+)\.properties ", text, re.M)
    return f"step {steps[-1][0]}, {steps[-1][1]}" if steps else "no step named"


def describe(a):
    java = os.path.realpath(os.path.join(a.java_bin, "java"))
    files, digest = tree(a.cpachecker)
    version = sh(["env", "JAVA=" + java, os.path.join(a.cpachecker, "bin", "cpachecker"), "--version"])
    said = re.findall(r"^CPAchecker (\S+) ", version["output"], re.M)
    right = digest == a.release_sha256 and (said == [VERSION] or a.release_sha256 != RELEASE)
    print(json.dumps({"validator": "CPAchecker", "cpachecker_dir": a.cpachecker, "version": version, "files": files,
                      "sha256_of_the_sorted_list": digest, "sha256_expected": a.release_sha256, "is_the_release_expected": right,
                      "java": java, "java_sha256": sha256(java), "java_version": sh([java, "-version"]),
                      "options": OPTIONS, "wrapper_sha256": sha256(os.path.abspath(__file__)),
                      "limited.py_sha256": sha256(os.path.join(HERE, "limited.py"))}, indent=1, sort_keys=True))
    return 0 if right else 1


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cpachecker", required=True, type=os.path.realpath)
    ap.add_argument("--java-bin", required=True, type=os.path.abspath)
    ap.add_argument("--release-sha256", default=RELEASE)
    ap.add_argument("--cpu", type=float, default=90)
    ap.add_argument("--memory", default="7GB")
    ap.add_argument("--cores", type=int, default=2)
    ap.add_argument("--wall-factor", type=float, default=2)
    ap.add_argument("rest", nargs="+")
    a = ap.parse_args(argv)
    if a.rest == ["describe"]:
        return describe(a)
    if len(a.rest) != 6 or a.rest[4] not in ("correctness", "violation"):
        ap.error("WITNESS PROGRAM PROPERTY DATA_MODEL KIND OUT_DIR, or: describe")
    witness, program, prp = (os.path.realpath(p) for p in a.rest[:3])
    model, kind, out = a.rest[3], a.rest[4], os.path.realpath(a.rest[5])
    record, output = os.path.join(out, "limits.json"), os.path.join(out, "output.txt")
    tool = os.path.join(a.cpachecker, "bin", "cpachecker")
    env = dict(os.environ, JAVA=os.path.join(a.java_bin, "java"), PATH=a.java_bin + os.pathsep + os.environ.get("PATH", ""))

    def why_not():
        if kind != "violation":
            return "this script gives CPAchecker violation witnesses only"
        if os.path.lexists(record) or os.path.lexists(output):
            return "the directory of the validation is not new"
        if not os.path.exists(tool) or not os.path.exists(env["JAVA"]):
            return "the validator is not installed where it was said to be"
        files, digest = tree(a.cpachecker)
        if digest != a.release_sha256:
            return f"{a.cpachecker}: {files} files, SHA-256 {digest}: not the release expected, {a.release_sha256}"
    reason = why_not()
    if reason:
        print("validator: CPAchecker was not run")
        print(f"NOT_RUN ({reason})")
        return 0
    os.makedirs(out, exist_ok=True)
    code = subprocess.run([sys.executable, os.path.join(HERE, "limited.py"), "--record", record, "--cpu", str(a.cpu),
                           "--wall", str(a.wall_factor * a.cpu), "--memory", a.memory, "--cores", str(a.cores), "--stdout", output, "--",
                           tool, *OPTIONS, "--witness", witness, "--timelimit", "90s", "--stats",
                           "--output-path", os.path.join(out, "files"), "--spec", prp, "--32" if model == "ILP32" else "--64", program],
                          env=env, cwd=out).returncode
    try:
        r = json.load(open(record))
    except (OSError, ValueError):
        print(f"validator: CPAchecker; limited.py exit {code} and no record: the limits were not put in place, or the "
              "limiter ended before it wrote its record; no result is taken from this validation")
        print("NOT_LIMITED")
        return 0
    text = open(output, errors="replace").read()
    print(f"validator: CPAchecker; limits on the process tree: CPU {a.cpu:g} s, {a.cores} cores, memory {a.memory}, "
          f"wall {a.wall_factor * a.cpu:g} s; used: CPU {r['cpu_seconds']:.2f} s, wall {r['wall_seconds']:.2f} s, peak memory "
          f"{r['peak_memory_bytes']} bytes; exit {r['exit']}; ended by: {r['terminated_by'] or 'itself'}; result of: {step_of(text)}")
    print(OVER.get(r["terminated_by"], "ENDED (" + r["terminated_by"] + ")") if r["terminated_by"] else result_of(text))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
