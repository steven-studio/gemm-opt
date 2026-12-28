#!/usr/bin/env python3
"""SV-COMP witnesses (YAML, format version 2) from a report of
generalized-gemm-termination-report. Not trusted and not part of the analysis: it reads
the JSON the driver printed and never changes a verdict.

    witness.py export --report REPORT.json [--function NAME] --program FILE.c
                      --data-model LP64|ILP32 [--property termination.prp]
                      --witness-out WITNESS.yml [--evidence-out EVIDENCE.json]
                      [--format-version 2.1] [--uuid U] [--creation-time T]
                      [--producer-version V]
                      [--clang-dir DIR --work DIR [--conversion-note TEXT]]
    witness.py check WITNESS.yml [--program FILE.c]

The format is that of https://gitlab.com/sosy-lab/benchmarking/sv-witnesses (read at
commit 3863cda7, 2026-12-15: format/schemas/*.yml and user-guide/Witness-Format.md).
Its schemas reject unknown keys and every invariant and waypoint needs a location in the
C program. The analysis runs on MLIR and has neither C locations nor C names, so:

  * PROVEN_TERMINATING: a correctness witness (`invariant_set`) with an EMPTY content. It
    is valid by the format, which does not ask a witness to be useful; a validator learns
    nothing from it. The rank and the invariants are not translated to C.
  * REFUTED_NONTERMINATING: a violation witness (`violation_sequence`) of `branching`
    waypoints at ONE statement of the program, in segments of one waypoint each: follow
    segments (the stem) for its evaluations before the run repeats, then cycle segments
    for one period of it. A waypoint has to be passed whenever its statement is evaluated
    while its segment is the current one (Witness-Format.md, "Waypoint Actions"), so the
    segments are the values of that one condition over the whole run, in order.
      - The program has exactly one `while` and no `for`, `do` or `goto` (comments and
        literals apart), and its condition is not an integer literal: one cycle segment,
        the constraint `true` at that `while`. Every infinite run passes that condition
        as true each time, the importer having refused recursion. No run is needed.
      - Any other program, with --clang-dir and --work: the run the analysis replayed is
        done again on the C program (cycle.py: the program is compiled with its `if`,
        `while`, `do` and `for` conditions recorded, and run with the input values of the
        replay), and the statement of its period that needs the fewest segments is
        written. This is a second run, outside the analysis: what it shows is that the C
        program, run so, repeated the same conditions for as long as it was watched. The
        witness is a claim for a validator, as every witness is. Measured 2026-12-29:
        UAutomizer 0.3.2 cannot match a waypoint at `while (1)` ("waypoints that could not
        be matched"), and confirms one at an `if` of the cycle.
      - Where neither gives a statement there is no witness, and the reason is printed:
        cycle.py lists what it cannot do.
  * Any other verdict: no witness.

What the analysis has as evidence (cuts, ranks, invariants, obligations; the replayed
entry, its prefix and period; a recurrent set) goes to --evidence-out as JSON, beside the
witness and not in it.

`check` is this script's own reading of the schemas and of the rules on segments; it is
not WitnessLint and passing it is not passing WitnessLint. The YAML written is a subset
(block mappings and sequences, JSON scalars) that `check` parses without a YAML library.
"""
import argparse
import datetime
import hashlib
import json
import re
import sys
import uuid

TERMINATION = "CHECK( init(main()), LTL(F end) )"
FORMATS = {"c_expression", "ext_c_expression", "acsl_expression"}
INVARIANT_TYPES = {"loop_invariant", "loop_transition_invariant", "location_invariant",
                   "location_transition_invariant"}
WAYPOINT_TYPES = {"assumption", "target", "function_enter", "function_return", "branching"}


# ---- YAML, the subset written here ------------------------------------------------------

def dump(value, indent=0):
    pad = " " * indent
    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            if isinstance(item, (dict, list)) and item:
                lines.append(f"{pad}{key}:")
                lines += dump(item, indent + 2)
            else:
                lines.append(f"{pad}{key}: {scalar(item)}")
        return lines
    lines = []
    for item in value:
        if isinstance(item, (dict, list)) and item:
            inner = dump(item, indent + 2)
            lines.append(f"{pad}- {inner[0].lstrip()}")
            lines += inner[1:]
        else:
            lines.append(f"{pad}- {scalar(item)}")
    return lines


def scalar(item):
    if isinstance(item, bool) or item is None:
        raise ValueError("no booleans or nulls in a witness")
    if isinstance(item, int):
        return str(item)
    if isinstance(item, str):
        return json.dumps(item)
    return "[]" if isinstance(item, list) else "{}"


def parse(text):
    """The inverse of dump; anything else is an error."""
    tokens = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        rest = line.strip()
        while rest.startswith("- ") or rest == "-":
            tokens.append((indent, "-", number))
            rest = rest[2:].lstrip() if rest != "-" else ""
            indent += 2
        if rest:
            tokens.append((indent, rest, number))
    position = 0

    def value_of(word, number):
        if word == "[]":
            return []
        if word == "{}":
            return {}
        if re.fullmatch(r"-?\d+", word):
            return int(word)
        if word.startswith('"'):
            try:
                return json.loads(word)
            except ValueError:
                pass
        raise ValueError(f"line {number}: not a scalar of the subset: {word}")

    def block(indent):
        nonlocal position
        if tokens[position][1] == "-":
            out = []
            while position < len(tokens) and tokens[position][:2] == (indent, "-"):
                position += 1
                if position >= len(tokens) or tokens[position][0] <= indent:
                    raise ValueError(f"line {tokens[position - 1][2]}: empty item")
                child = tokens[position]
                if re.match(r"^[A-Za-z_]\w*:( |$)", child[1]):
                    out.append(block(child[0]))
                else:
                    out.append(value_of(child[1], child[2]))
                    position += 1
            return out
        out = {}
        while position < len(tokens) and tokens[position][0] == indent and tokens[position][1] != "-":
            _, word, number = tokens[position]
            match = re.match(r"^([A-Za-z_]\w*):(?: (.*))?$", word)
            if not match:
                raise ValueError(f"line {number}: not `key: value`: {word}")
            key = match.group(1)
            if key in out:
                raise ValueError(f"line {number}: key {key} twice")
            position += 1
            if match.group(2) is not None:
                out[key] = value_of(match.group(2), number)
            elif position < len(tokens) and tokens[position][0] > indent:
                out[key] = block(tokens[position][0])
            else:
                raise ValueError(f"line {number}: key {key} without a value")
        return out

    if not tokens:
        raise ValueError("empty document")
    result = block(tokens[0][0])
    if position != len(tokens):
        raise ValueError(f"line {tokens[position][2]}: unexpected indentation")
    return result


# ---- The C program, as far as a location needs it ----------------------------------------

def blank(text):
    """Comments, string and character literals as spaces; every position kept."""
    out, i, n = [], 0, len(text)
    while i < n:
        two = text[i:i + 2]
        if two == "//":
            j = text.find("\n", i)
            j = n if j < 0 else j
        elif two == "/*":
            j = text.find("*/", i + 2)
            j = n if j < 0 else j + 2
        elif text[i] in "\"'":
            j = i + 1
            while j < n and text[j] != text[i] and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            j = min(j + 1, n)
        else:
            out.append(text[i])
            i += 1
            continue
        out.append(re.sub(r"[^\n]", " ", text[i:j]))
        i = j
    return "".join(out)


def position(text, offset):
    line = text.count("\n", 0, offset) + 1
    return line, offset - (text.rfind("\n", 0, offset) + 1) + 1


def single_while(text):
    """(line, column) of the one `while` of a program with no other way to repeat, or
    (None, why)."""
    code = blank(text)
    words = [(m.group(0), m.start()) for m in re.finditer(r"\b(while|for|do|goto)\b", code)]
    count = {w: sum(1 for x, _ in words if x == w) for w in ("while", "for", "do", "goto")}
    if count["for"] or count["do"] or count["goto"] or count["while"] != 1:
        return None, ("the program has " +
                      ", ".join(f"{count[w]} `{w}`" for w in ("while", "for", "do", "goto")) +
                      ": a cycle waypoint is written only for exactly one `while` and "
                      "nothing else that repeats")
    offset = next(o for w, o in words if w == "while")
    if not re.match(r"while\s*\(", code[offset:]):
        return None, "`while` is not followed by a condition"
    return position(text, offset), ""


def constant_while(text):
    """Whether the condition of the first `while` is an integer literal."""
    code = blank(text)
    m = re.search(r"\bwhile\s*\(", code)
    if not m:
        return False
    depth, i = 0, m.end() - 1
    for j in range(i, len(code)):
        depth += (code[j] == "(") - (code[j] == ")")
        if depth == 0:
            return bool(re.fullmatch(r"[\s(]*-?(0[xX][0-9a-fA-F]+|\d+)[uUlL]*[\s)]*", code[i + 1:j]))
    return False


# ---- Export ---------------------------------------------------------------------------

def evidence_of(report):
    out = {"function": report.get("function"), "verdict": report.get("verdict"),
           "reason": report.get("reason"), "fingerprint": report.get("fingerprint"),
           "solver": report.get("solver")}
    certificate = report.get("certificate")
    if certificate:
        def levels(items):
            return [{"cuts": level.get("cuts"), "origin": level.get("origin"),
                     "rank": level.get("rank"), "strict_paths": len(level.get("strict") or []),
                     "paths": len(level.get("paths") or []),
                     "children": levels(level.get("children") or [])} for level in items or []]
        records = report.get("obligations") or []
        families = {}
        for record in records:
            family = str(record.get("id", "?")).split(".")[0].split(":")[0]
            entry = families.setdefault(family, {"records": 0, "discharged": 0})
            entry["records"] += 1
            entry["discharged"] += bool(record.get("discharged"))
        out["termination"] = {"cuts": certificate.get("cuts"),
                              "invariants": certificate.get("invariants"),
                              "levels": levels(certificate.get("levels")),
                              "obligations": families,
                              "assumptions": report.get("assumptions")}
    if report.get("witness"):
        w = report["witness"]
        out["nontermination"] = {"kind": "replayed cycle", "entry": w.get("entry"),
                                 "prefix_steps": w.get("prefix"), "period_steps": w.get("period")}
    if report.get("recurrent_set"):
        out["nontermination"] = dict(kind="recurrent set", **report["recurrent_set"])
        out["nontermination"]["obligations"] = [
            {"id": r.get("id"), "discharged": r.get("discharged")}
            for r in report.get("obligations") or [] if str(r.get("id", "")).startswith("N")]
    return out


def evidence_text(report):
    """The evidence as JSON. A term nested too deep for the encoder is left out and said so:
    the witness does not depend on it."""
    evidence = evidence_of(report)
    try:
        return json.dumps(evidence)
    except RecursionError:
        pass

    def shallow(value, depth=0):
        if isinstance(value, dict):
            return {k: ("left out: nested too deep to print" if k == "term" else shallow(v, depth + 1))
                    for k, v in value.items()}
        if isinstance(value, list):
            return [shallow(v, depth + 1) for v in value]
        return value
    return json.dumps(shallow(evidence))


def export(a):
    reports = json.load(open(a.report))
    if a.function:
        reports = [r for r in reports if r.get("function") == a.function]
    if len(reports) != 1:
        return {"witness": "none", "reason": f"{len(reports)} functions in the report: name one"}
    report = reports[0]
    verdict = report.get("verdict")
    data = open(a.program, "rb").read()
    program = data.decode(errors="replace")
    specification = TERMINATION
    if a.property:
        specification = " ".join(open(a.property).read().split())
        if "LTL(F end)" not in specification:
            return {"witness": "none", "reason": "not the termination property: " + specification}
    name = a.program_name or a.program
    summary = f"{verdict}: {report.get('reason', '')}"
    metadata = {
        "format_version": a.format_version,
        "uuid": a.uuid or str(uuid.uuid4()),
        "creation_time": a.creation_time or datetime.datetime.now(datetime.timezone.utc)
        .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "producer": {"name": "gemm-opt", "version": a.producer_version,
                     "description": summary[:300]},
        "task": {"input_files": [name],
                 "input_file_hashes": {},  # filled below: a key is a file name
                 "specification": specification,
                 "data_model": a.data_model,
                 "language": "C"},
    }
    status = {"verdict": verdict}
    if verdict == "PROVEN_TERMINATING":
        entry = {"entry_type": "invariant_set", "metadata": metadata, "content": []}
        status.update(witness="correctness", invariants=0,
                      note="empty content: the rank and invariants are not translated to C")
    elif verdict == "REFUTED_NONTERMINATING":
        location = {"file_name": name}
        where, why = single_while(program)
        constant = where is not None and constant_while(program)
        chosen = None
        if where is None or constant:
            # No one `while` to name, or one whose condition is a literal (a validator has no
            # branch to match there): the run of the replay, done again on the C program.
            if not a.clang_dir or not a.work:
                again = "the run was not done again on the C program: no --clang-dir and --work"
            else:
                import cycle
                chosen = cycle.from_report(report, a.program, a.data_model, a.clang_dir, a.work,
                                           a.events, a.seconds, a.conversion_note)
                again = chosen.get("reason")
                if again:
                    chosen = None
            if chosen is None and where is None:
                return dict(status, witness="none", reason=why + "; and " + again)
        more = {}
        if chosen is None:
            at = where
            segments = [("cycle", "true", where)]
            more.update(method="the one `while` of the program")
            if constant:
                more.update(note="its condition is a literal; " + again)
        else:
            at = (chosen["line"], chosen["column"])
            word = lambda v: "true" if v else "false"
            segments = [("follow", word(v), at) for v in chosen["stem"]] + \
                       [("cycle", word(v), at) for v in chosen["cycle"]]
            more.update(method="the run of the replay, done again on the C program",
                        statement=chosen["keyword"], recorded_conditions=chosen["recorded"],
                        run_period=chosen["run_period"], periods_seen=chosen["periods_seen"],
                        input_calls=chosen["input_calls"], run_ended_by=chosen["run_ended_by"])
            if chosen.get("entry"):
                more.update(note=chosen["entry"])
        content = [{"segment": [{"waypoint": {
            "type": "branching", "constraint": {"value": value},
            "location": dict(location, line=at[0], column=at[1]), "action": action}}]}
            for action, value, at in segments]
        entry = {"entry_type": "violation_sequence", "metadata": metadata, "content": content}
        status.update(witness="violation",
                      cycle_segments=sum(1 for s in segments if s[0] == "cycle"),
                      stem_segments=sum(1 for s in segments if s[0] == "follow"),
                      location=f"{at[0]}:{at[1]}", **more)
    else:
        return dict(status, witness="none", reason=f"no witness for the verdict {verdict}")
    lines = dump([entry])
    # input_file_hashes: its keys are file names, which the subset's keys cannot spell.
    mark = next(i for i, line in enumerate(lines) if line.strip().startswith("input_file_hashes:"))
    pad = " " * (len(lines[mark]) - len(lines[mark].lstrip()))
    lines[mark:mark + 1] = [f"{pad}input_file_hashes:",
                            f"{pad}  {json.dumps(name)}: {json.dumps(hashlib.sha256(data).hexdigest())}"]
    with open(a.witness_out, "w") as f:
        f.write("\n".join(lines) + "\n")
    if a.evidence_out:
        with open(a.evidence_out, "w") as f:
            f.write(evidence_text(report) + "\n")
    return status


# ---- Check -----------------------------------------------------------------------------

def load(path):
    """The witness as data. The line of input_file_hashes has a quoted key: read apart."""
    text = open(path).read()
    hashes = {}
    kept = []
    for line in text.splitlines():
        match = re.match(r'^\s+("(?:[^"\\]|\\.)*"): ("(?:[^"\\]|\\.)*")\s*$', line)
        if match:
            hashes[json.loads(match.group(1))] = json.loads(match.group(2))
        else:
            kept.append(re.sub(r"^(\s*input_file_hashes):\s*$", r"\1: {}", line))
    document = parse("\n".join(kept))
    if not isinstance(document, list):
        raise ValueError("a witness is a sequence of entries")
    for entry in document:
        task = entry.get("metadata", {}).get("task") if isinstance(entry, dict) else None
        if isinstance(task, dict) and task.get("input_file_hashes") == {}:
            task["input_file_hashes"] = dict(hashes)
    return document


def keys(errors, where, value, required, optional=()):
    if not isinstance(value, dict):
        errors.append(f"{where}: not a mapping")
        return False
    for key in required:
        if key not in value:
            errors.append(f"{where}: {key} is missing")
    for key in value:
        if key not in required and key not in optional:
            errors.append(f"{where}: unknown key {key}")
    return all(key in value for key in required)


def check_location(errors, where, location, program):
    if not keys(errors, where, location, ["file_name", "line"], ["column", "function"]):
        return None
    if not isinstance(location["file_name"], str):
        errors.append(f"{where}: file_name is not a string")
    for key in ("line", "column"):
        if key in location and not (isinstance(location[key], int) and location[key] >= 1):
            errors.append(f"{where}: {key} is not a positive integer")
            return None
    if program is None:
        return None
    lines = program.split("\n")
    if location["line"] > len(lines) or location.get("column", 1) > len(lines[location["line"] - 1]) + 1:
        errors.append(f"{where}: {location['line']}:{location.get('column', 1)} is outside the program")
        return None
    return lines[location["line"] - 1][location.get("column", 1) - 1:]


def check(document, program=None, digest=None):
    errors = []
    if not isinstance(document, list) or not document:
        return ["a witness is a non-empty sequence of entries"], None
    kinds = set()
    for number, entry in enumerate(document):
        at = f"entry {number}"
        if not keys(errors, at, entry, ["entry_type", "metadata", "content"]):
            continue
        metadata = entry["metadata"]
        if keys(errors, at + ".metadata", metadata,
                ["format_version", "uuid", "creation_time", "producer", "task"]):
            if not re.fullmatch(r"2\.\d+", str(metadata["format_version"])):
                errors.append(f"{at}: format_version {metadata['format_version']!r} is not 2.x")
            try:
                uuid.UUID(str(metadata["uuid"]))
            except ValueError:
                errors.append(f"{at}: uuid is not a UUID")
            if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(Z|[+-]\d\d:\d\d)",
                                str(metadata["creation_time"])):
                errors.append(f"{at}: creation_time is not an ISO 8601 date-time")
            keys(errors, at + ".producer", metadata["producer"], ["name", "version"],
                 ["configuration", "command_line", "description"])
            task = metadata["task"]
            if keys(errors, at + ".task", task,
                    ["input_files", "input_file_hashes", "specification", "language"],
                    ["data_model"]):
                if task["language"] != "C":
                    errors.append(f"{at}: language {task['language']!r}: only C is written here")
                elif task.get("data_model") not in ("ILP32", "LP64"):
                    errors.append(f"{at}: a C task needs data_model ILP32 or LP64")
                files = task["input_files"]
                if not (isinstance(files, list) and files and all(isinstance(f, str) for f in files)):
                    errors.append(f"{at}: input_files is not a list of names")
                hashes = task["input_file_hashes"]
                if not isinstance(hashes, dict) or not all(
                        isinstance(h, str) and re.fullmatch(r"[0-9a-f]{64}", h) for h in hashes.values()):
                    errors.append(f"{at}: input_file_hashes are not SHA-256 digests")
                elif isinstance(files, list) and set(hashes) != set(files):
                    errors.append(f"{at}: input_file_hashes does not name the input_files")
                elif digest is not None and digest not in hashes.values():
                    errors.append(f"{at}: no input file has the hash of the program given")
        content = entry["content"]
        if entry["entry_type"] == "invariant_set":
            kinds.add("correctness")
            if not isinstance(content, list):
                errors.append(f"{at}: content is not a sequence")
                continue
            for k, item in enumerate(content):
                here = f"{at}.content[{k}]"
                if not (isinstance(item, dict) and len(item) == 1 and "invariant" in item):
                    errors.append(f"{here}: only `invariant` items are read here")
                    continue
                invariant = item["invariant"]
                if keys(errors, here, invariant, ["type", "location", "value", "format"], ["labels"]):
                    if invariant["type"] not in INVARIANT_TYPES:
                        errors.append(f"{here}: type {invariant['type']!r}")
                    if invariant["format"] not in ("c_expression", "ext_c_expression"):
                        errors.append(f"{here}: format {invariant['format']!r}")
                    rest = check_location(errors, here, invariant["location"], program)
                    if rest is not None and invariant["type"].startswith("loop") and \
                            not re.match(r"(while|for|do)\b", rest):
                        errors.append(f"{here}: a loop invariant is not at an iteration statement")
        elif entry["entry_type"] == "violation_sequence":
            kinds.add("violation")
            if not isinstance(content, list) or not content:
                errors.append(f"{at}: content is not a non-empty sequence of segments")
                continue
            shape = []
            for k, item in enumerate(content):
                here = f"{at}.segment[{k}]"
                if not (isinstance(item, dict) and list(item) == ["segment"] and
                        isinstance(item["segment"], list) and item["segment"]):
                    errors.append(f"{here}: not a segment of waypoints")
                    shape.append("?")
                    continue
                actions, targets = [], 0
                for j, wrapped in enumerate(item["segment"]):
                    there = f"{here}.waypoint[{j}]"
                    if not (isinstance(wrapped, dict) and list(wrapped) == ["waypoint"]):
                        errors.append(f"{there}: not a waypoint")
                        continue
                    w = wrapped["waypoint"]
                    if not keys(errors, there, w, ["type", "action", "location"],
                                ["constraint", "thread_id"]):
                        continue
                    if w["type"] not in WAYPOINT_TYPES:
                        errors.append(f"{there}: type {w['type']!r}")
                    if w["action"] not in ("follow", "avoid", "cycle"):
                        errors.append(f"{there}: action {w['action']!r}")
                    actions.append(w["action"])
                    constraint = w.get("constraint")
                    if constraint is not None:
                        keys(errors, there + ".constraint", constraint, ["value"], ["format"])
                    form = constraint.get("format") if isinstance(constraint, dict) else None
                    if w["type"] in ("target", "function_enter"):
                        if constraint is not None:
                            errors.append(f"{there}: a {w['type']} waypoint has no constraint")
                        if w["type"] == "target":
                            targets += 1
                            if w["action"] != "follow":
                                errors.append(f"{there}: a target waypoint has the action follow")
                    elif constraint is None:
                        errors.append(f"{there}: a {w['type']} waypoint needs a constraint")
                    elif w["type"] == "assumption" and form != "c_expression":
                        errors.append(f"{there}: an assumption has the format c_expression")
                    elif w["type"] == "function_return" and form not in ("ext_c_expression", "acsl_expression"):
                        errors.append(f"{there}: a function_return has the format ext_c_expression")
                    elif w["type"] == "branching":
                        if form is not None:
                            errors.append(f"{there}: a branching waypoint has no format")
                        if not re.fullmatch(r"true|false|default|-?\d+", str(constraint.get("value"))):
                            errors.append(f"{there}: a branching constraint is true, false, "
                                          "default or an integer")
                    rest = check_location(errors, there, w["location"], program)
                    if rest is not None and w["type"] == "branching" and \
                            not re.match(r"(while|for|do|if|switch)\b|\?", rest):
                        errors.append(f"{there}: a branching waypoint is not at an iteration or "
                                      "selection statement")
                follow, cycle = actions.count("follow"), actions.count("cycle")
                if actions and actions[-1] not in ("follow", "cycle"):
                    errors.append(f"{here}: the last waypoint is neither follow nor cycle")
                if cycle == 1 and follow == 0:
                    shape.append("cycle")
                elif cycle == 0 and follow == 1:
                    shape.append("final" if targets else "follow")
                elif cycle == 0 and follow > 1 and targets == follow:
                    shape.append("final")
                else:
                    errors.append(f"{here}: {follow} follow and {cycle} cycle waypoints")
                    shape.append("?")
            if "cycle" in shape:
                first = shape.index("cycle")
                if any(s != "cycle" for s in shape[first:]):
                    errors.append(f"{at}: a segment after the first cycle segment is not a cycle segment")
                if any(s != "follow" for s in shape[:first]):
                    errors.append(f"{at}: the stem is not made of follow segments")
            elif "final" not in shape:
                errors.append(f"{at}: neither a cycle nor a target waypoint")
            elif shape.index("final") != len(shape) - 1:
                errors.append(f"{at}: the segment with a target is not the last")
        else:
            errors.append(f"{at}: entry_type {entry['entry_type']!r} is not written here")
    if len(kinds) > 1:
        errors.append("correctness and violation entries in one witness")
    return errors, (kinds.pop() if len(kinds) == 1 else None)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("export")
    e.add_argument("--report", required=True)
    e.add_argument("--function")
    e.add_argument("--program", required=True)
    e.add_argument("--program-name", help="the name written for the program (default: --program)")
    e.add_argument("--property")
    e.add_argument("--data-model", required=True, choices=["ILP32", "LP64"])
    e.add_argument("--witness-out", required=True)
    e.add_argument("--evidence-out")
    e.add_argument("--format-version", default="2.1",
                   help="2.1 is the highest version SV-COMP 2026's rules name (rules.php, read "
                        "2026-12-22: \"version 1.0 based on GraphML and versions 2.0 and 2.1 based "
                        "on YAML\"); the cycle segments written here are in the format since 2.1")
    e.add_argument("--uuid")
    e.add_argument("--creation-time")
    e.add_argument("--producer-version", default="unknown")
    e.add_argument("--clang-dir", help="with --work: for an answer false, the run of the replay is "
                                       "done again on the C program where that is needed (cycle.py)")
    e.add_argument("--work", help="a directory for the files of that run; they are kept")
    e.add_argument("--conversion-note", default="", help="the notes of convert.py for the program")
    e.add_argument("--events", type=int, default=1 << 20)
    e.add_argument("--seconds", type=int, default=20)
    c = sub.add_parser("check")
    c.add_argument("witness")
    c.add_argument("--program")
    a = ap.parse_args()
    if a.command == "export":
        print(json.dumps(export(a)))
        return 0
    try:
        document = load(a.witness)
    except (ValueError, OSError) as error:
        print(f"FAULTY: {error}")
        return 1
    program = digest = None
    if a.program:
        data = open(a.program, "rb").read()
        program, digest = data.decode(errors="replace"), hashlib.sha256(data).hexdigest()
    errors, kind = check(document, program, digest)
    for error in errors:
        print(f"FAULTY: {error}")
    if not errors:
        print(f"OK: a {kind} witness, {len(document)} entry")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
