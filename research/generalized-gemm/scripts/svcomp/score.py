#!/usr/bin/env python3
"""The score tables of a run of run_termination.py, from what the run left on disk.

    score.py rebuild OUT NEW_TSV
        The table scored.tsv again, from OUT/subsets.txt, OUT/NAME/tasks.tsv, done/*.json and,
        where the subset did not finish, results.tsv or results.partial.tsv. For a run that
        ended: the same bytes as its scored.tsv (a run made before 2026-12-23 has its CPU timeouts
        as "Timeout (wall limit)" in scored.tsv and as "Timeout (CPU limit)" here). For a run that was interrupted: every task that
        was analysed, with its verdict, and the others as NOT_RUN (answer unknown); exit 1.
        NEW_TSV must not exist.

    score.py derive SCORED OUT_DIR [--official DIR]
        OUT_DIR (new) gets three tables with the columns of SCORED:
          by-verdict.tsv      every answer as given;
          official-rule.tsv   an answer false counts only with a confirmed violation witness;
                              an answer true counts as given;
          all-validated.tsv   an answer true, too, counts only with a confirmed correctness witness.
        official-rule.tsv is the rule of SV-COMP 2026 for C.Termination: rules.php there has
        correctness witnesses of termination "2.1 (demo mode)" and says "No witnesses for the TRUE
        results are required in the base categories where the table says that the correctness
        witnesses are not supported or supported only in a demo mode". all-validated.tsv asks for
        more than the competition did. A correct answer that does not count is written as unknown,
        with its outcome kept. A wrong answer stays wrong in every table, witness or not.
        --official DIR (the result files *.xml.bz2 of the competition): a task that every tool
        there has as "invalid task" is taken out of the three tables and listed in
        invalid-in-official.tsv. That is decided by the official files alone, not by our answer.
        official-results.sha256 lists the SHA-256 of every file of DIR that was read.

    score.py all OFFICIAL_DIR SCORED OUT_DIR
        derive with --official, then rank_meta.py (next to this file) over each table, told which
        of the three tables it is given.

Confirmed: the column validation begins with FALSE(TERM) for a violation witness, TRUE for a
correctness witness: what UAutomizer prints as its result. Or the column second_validation does, which
only a table of revalidate.py --second-validator has: one validator is enough in SV-COMP 2026 (rules.php:
"counted as correct only if at least one validator successfully validates the corresponding witness").
"""
import bz2, collections, glob, hashlib, json, os, re, subprocess, sys
import xml.etree.ElementTree as ET

COLUMNS = ["subset", "task", "expected", "answer", "kind", "outcome", "seconds", "bucket", "reason",
           "witness", "own_check", "witnesslint", "witness_note", "validation"]
WITNESS = ["witness", "own_check", "witnesslint", "witness_note", "validation"]
ANSWER = {"PROVEN_TERMINATING": "true", "REFUTED_NONTERMINATING": "false"}
CONFIRMED = {"false": "FALSE(TERM)", "true": "TRUE"}
VALIDATIONS = ("validation", "second_validation")  # the second: not in every table
RULE = {"by-verdict": "by-verdict: every answer as given, no witness asked for",
        "official-rule": "official-rule: an answer false only with a confirmed violation witness, an answer true as given",
        "all-validated": "all-validated: every answer only with a confirmed witness"}


def bucket(row):
    o, r = row["outcome"], row["reason"]
    if o == "NOT_CONVERTED" and r.startswith("conversion failed"):  # the converter ended with an error of its own
        return "Conversion failed (the converter ended with an error)"
    if o == "NOT_CONVERTED":
        return "Unsupported C/IR (conversion refused)"
    if o == "TIMEOUT" and r.startswith("witness:"):  # run_termination.py --task-budget: the limit ended the witness export
        return {"cpu": "Timeout in the witness export (CPU limit)", "wall": "Timeout in the witness export (wall limit)"}.get(
            row.get("timed_out", ""), "Timeout in the witness export (which limit: not recorded)")
    if o == "TIMEOUT" and r.startswith("conversion:"):  # run_termination.py --task-budget: the limit ended the conversion
        return {"cpu": "Timeout in the conversion (CPU limit)", "wall": "Timeout in the conversion (wall limit)"}.get(
            row.get("timed_out", ""), "Timeout in the conversion (which limit: not recorded)")
    if o == "NOT_RUN":
        return "Not run (the run was interrupted)"
    if o == "TIMEOUT":  # which of the two limits ended it: the column timed_out of run.py
        return {"cpu": "Timeout (CPU limit)", "wall": "Timeout (wall limit)"}.get(
            row.get("timed_out", ""), "Timeout (which limit: not recorded)")
    if o == "OUT_OF_MEMORY":
        return "Out of memory (memory limit)"
    if o == "NOT_LIMITED":
        return "Not run (the limits could not be put in place)"
    if o in ("CRASH", "BAD_OUTPUT"):
        return "Crash / bad output"
    if o == "PROVEN_TERMINATING_IF_DEFINED":
        return "Conditional proof (if defined)"
    if r.startswith("unsupported: ExternalCall"):
        return "ExternalCall"
    if r.startswith("unsupported"):
        return "Unsupported IR (" + r.split(":")[1].strip() + ")"
    if r.startswith("no rank"):
        return "No ranking found"
    if r.startswith("recurrent set"):
        return "No recurrent set"
    return "Other: " + r[:60]


def row_of(subset, task, expected, result, witness):
    """One line of scored.tsv. result: outcome, seconds, reason and, for the bucket of a TIMEOUT,
    timed_out (cpu or wall); witness: the five columns of WITNESS."""
    answer = ANSWER.get(result["outcome"], "unknown")
    kind = "unknown" if answer == "unknown" else "correct " + answer if answer == expected else "wrong " + answer
    return {"subset": subset, "task": task, "expected": expected, "answer": answer, "kind": kind,
            "outcome": result["outcome"], "seconds": result["seconds"],
            "bucket": "" if answer != "unknown" else bucket(result), "reason": result["reason"], **witness}


def line(row):
    return "\t".join(str(row[c]).replace("\t", " ") for c in COLUMNS) + "\n"


def table(path):
    with open(path) as f:
        lines = f.read().splitlines()
    head = lines[0].split("\t")
    return head, [dict(zip(head, l.split("\t"))) for l in lines[1:]]


def rebuild(out):
    """(rows, tasks not run, tasks whose witness step was not reached). Subsets in the order of OUT/subsets.txt."""
    rows, not_run, no_witness_step = [], [], []
    for name in open(os.path.join(out, "subsets.txt")).read().split():
        sub = os.path.join(out, name)
        got = {}
        for results in ("results.tsv", "results.partial.tsv"):
            if os.path.isfile(os.path.join(sub, results)):
                got = {r["name"]: r for r in table(os.path.join(sub, results))[1]}
                break
        for t in table(os.path.join(sub, "tasks.tsv"))[1]:
            done = os.path.join(sub, "done", t["base"] + ".json")
            if os.path.isfile(done):
                d = json.load(open(done))
                result, witness = d["result"], d["witness"]
                if "timed_out" not in result and "timed_out" in d.get("record", {}):
                    result = {**result, "timed_out": d["record"]["timed_out"]}  # a record of before the field was kept there
            elif t["base"] in got:
                result, witness = got[t["base"]], dict.fromkeys(WITNESS, "")
                no_witness_step.append(t["task"])
            else:
                result = {"outcome": "NOT_RUN", "seconds": "0.00",
                          "reason": "the run was interrupted before this task was done"}
                witness = dict.fromkeys(WITNESS, "")
                not_run.append(t["task"])
            rows.append(row_of(name, t["task"], t["expected"], result, witness))
    return rows, not_run, no_witness_step


def confirmed(row, columns=VALIDATIONS):
    """Whether one of these columns has a confirmation of the witness of this answer."""
    want = CONFIRMED.get(row["answer"])
    return bool(want) and any(row.get(c, "").startswith(want) for c in columns)


def invalid_in_official(official):
    status = collections.defaultdict(list)
    for path in sorted(glob.glob(os.path.join(official, "*.xml.bz2"))):
        for run in ET.parse(bz2.open(path)).getroot().iter("run"):
            task = os.path.splitext(re.sub(r"^.*/c/", "", run.get("name")))[0]
            status[task].append(next((c.get("value") for c in run.iter("column") if c.get("title") == "status"), ""))
    return {t for t, s in status.items() if all(x.startswith("invalid task") for x in s)}


def derive(scored, out, official=None):
    os.makedirs(out)  # new: fails where it exists
    head, rows = table(scored)
    invalid = invalid_in_official(official) if official else set()
    taken = [r for r in rows if os.path.splitext(r["task"])[0] in invalid]
    rows = [r for r in rows if os.path.splitext(r["task"])[0] not in invalid]
    with open(os.path.join(out, "invalid-in-official.tsv"), "x") as f:
        f.write("\t".join(head) + "\n" + "".join("\t".join(r[c] for c in head) + "\n" for r in taken))
    if official:  # which official files these tables were made from: they are read, not copied
        with open(os.path.join(out, "official-results.sha256"), "x") as f:
            for path in sorted(glob.glob(os.path.join(official, "*.xml.bz2"))):
                f.write(hashlib.sha256(open(path, "rb").read()).hexdigest() + "  " + os.path.basename(path) + "\n")
    text = [f"from {scored}: {len(rows) + len(taken)} tasks, {len(taken)} taken out as invalid in the official files"
            + ("" if official else " (no --official: none looked for)")]
    if "second_validation" in head:
        alone = collections.Counter(r["kind"] for r in rows if confirmed(r) and not confirmed(r, ("validation",)))
        text.append(f"witnesses the second validator confirmed and the first did not: {dict(alone) or 'none'}")
    for name, need in (("by-verdict", ()), ("official-rule", ("false",)), ("all-validated", ("false", "true"))):
        kept, dropped = [], collections.Counter()
        for r in rows:
            r = dict(r)
            if r["answer"] in need and r["kind"].startswith("correct") and not confirmed(r):  # a wrong answer keeps its penalty
                dropped[r["kind"]] += 1
                r.update(answer="unknown", kind="unknown", bucket="Answer " + r["answer"] + " without a confirmed witness")
            kept.append(r)
        with open(os.path.join(out, name + ".tsv"), "x") as f:
            f.write("\t".join(head) + "\n" + "".join("\t".join(r[c] for c in head) + "\n" for r in kept))
        count = collections.Counter(r["kind"] for r in kept)
        points = {"correct true": 2, "correct false": 1, "unknown": 0, "wrong true": -32, "wrong false": -16}
        text.append(f"{name}: " + ", ".join(f"{k} {count.get(k, 0)}" for k in points)
                    + f"; sum of points {sum(points[k] * v for k, v in count.items())}"
                    + f"; answers not counted: {dict(dropped) or 'none'}")
    with open(os.path.join(out, "summary.txt"), "x") as f:
        f.write("\n".join(text) + "\n")
    print("\n".join(text))


def main(argv):
    if len(argv) == 4 and argv[1] == "rebuild":
        rows, not_run, no_witness_step = rebuild(argv[2])
        with open(argv[3], "x") as f:
            f.write("\t".join(COLUMNS) + "\n" + "".join(line(r) for r in rows))
        print(f"{len(rows)} tasks; {len(not_run)} not run; {len(no_witness_step)} analysed, witness step not reached")
        return 1 if not_run or no_witness_step else 0
    if len(argv) in (4, 6) and argv[1] == "derive" and (len(argv) == 4 or argv[4] == "--official"):
        derive(argv[2], argv[3], argv[5] if len(argv) == 6 else None)
        return 0
    if len(argv) == 5 and argv[1] == "all":
        official, scored, out = argv[2:5]
        derive(scored, os.path.join(out, "tables"), official)
        code = 0
        for name in ("by-verdict", "official-rule", "all-validated"):
            dest = os.path.join(out, name); os.makedirs(dest)
            done = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "rank_meta.py"),
                                   official, os.path.join(out, "tables", name + ".tsv"), dest, RULE[name]],
                                  capture_output=True, text=True)
            open(os.path.join(dest, "rank_meta.log"), "x").write(done.stdout + done.stderr)
            print(f"== {name} ==\n{done.stdout}{done.stderr}")
            code = code or done.returncode
        return code
    sys.exit(__doc__)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
