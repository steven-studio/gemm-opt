#!/usr/bin/env python3
"""SV-COMP witnesses (YAML, format version 2) from a report of
generalized-gemm-termination-report. Not trusted and not part of the analysis: it reads
the JSON the driver printed and never changes a verdict.

    witness.py export --report REPORT.json [--function NAME] --program FILE.c
                      --data-model LP64|ILP32 [--property termination.prp]
                      --witness-out WITNESS.yml [--evidence-out EVIDENCE.json]
                      [--format-version 2.1] [--uuid U] [--creation-time T]
                      [--producer-version V]
    witness.py check WITNESS.yml [--program FILE.c]

The format is that of https://gitlab.com/sosy-lab/benchmarking/sv-witnesses (read at
commit 3863cda7, 2026-12-15: format/schemas/*.yml and user-guide/Witness-Format.md).
Its schemas reject unknown keys and every invariant and waypoint needs a location in the
C program. The analysis runs on MLIR and has neither C locations nor C names, so:

  * PROVEN_TERMINATING: a correctness witness (`invariant_set`) with an EMPTY content. It
    is valid by the format, which does not ask a witness to be useful; a validator learns
    nothing from it. The rank and the invariants are not translated to C.
  * REFUTED_NONTERMINATING: a violation witness (`violation_sequence`) of one cycle
    segment with one waypoint, ONLY where the text of the program leaves exactly one loop
    that can repeat without end: of the loops in the functions `main` reaches (no
    recursion, no `goto` to a label before it), those that are seen to count up to a
    bound nothing writes are left out, and one is left. Every infinite run then goes
    round that loop infinitely often, and the waypoint is its condition as true
    (`branching` at its `while` or `for`); for a constant condition, which a validator
    does not take as a branch, the `if` its body begins with where one branch of it only
    leaves the loop (`branching`, the branch that stays), else the first statement of the
    body (`assumption`, `1`). See cycle_waypoint. The choice is made by the text alone:
    the report says that a run does not end and not where it repeats (the analysis has
    no C locations), so the witness is a claim for a validator to decide, as before. No
    stem is written: the entry values of the replay are parameters of the MLIR function,
    not C locations. Any other program gets no witness, and the reason is printed.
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


CONSTANT_TRUE = re.compile(r"[\s(]*(1|true|[1-9]\d*[uUlL]*)[\s)]*")
ASSIGNED = r"\b{0}\s*(?:=(?!=)|\+\+|--|(?:[-+*/%&|^]|<<|>>)=)|(?:\+\+|--)\s*{0}\b"
TYPE = re.compile(r"\b(int|long|short|char|unsigned|signed|_Bool)\b")


def closing(code, i):
    """The offset of what closes the bracket at i, or -1."""
    pairs = {"(": ")", "{": "}"}
    depth = 0
    for j in range(i, len(code)):
        if code[j] == code[i]:
            depth += 1
        elif code[j] == pairs[code[i]]:
            depth -= 1
            if depth == 0:
                return j
    return -1


def skip(code, i):
    while i < len(code) and code[i].isspace():
        i += 1
    return i


def functions(code):
    """name -> (offset of `{`, offset of `}`) of every function defined at the top level, or None
    where a definition is not read with certainty."""
    out, i = {}, 0
    while i < len(code):
        if code[i] != "{":
            i += 1
            continue
        end = closing(code, i)
        if end < 0:
            return None
        j = i - 1
        while j >= 0 and code[j].isspace():
            j -= 1
        if j >= 0 and code[j] == ")":
            depth, k = 0, j
            while k >= 0:
                depth += (code[k] == ")") - (code[k] == "(")
                if depth == 0:
                    break
                k -= 1
            name = re.search(r"([A-Za-z_]\w*)\s*$", code[:max(k, 0)])
            if not name or name.group(1) in out or name.group(1) in (
                    "__attribute__", "__attribute", "if", "while", "for", "switch", "sizeof"):
                return None
            out[name.group(1)] = (i, end)
        i = end + 1
    return out


def statement_end(code, i):
    """One past the end of the simple statement or block at i; -1 for anything else."""
    if code[i:i + 1] == "{":
        end = closing(code, i)
        return end + 1 if end >= 0 else -1
    if re.match(r"(if|while|for|do|switch)\b", code[i:]):
        return -1
    end = code.find(";", i)
    return end + 1 if end >= 0 and "{" not in code[i:end] else -1


def label_of(code, function, name):
    """The offset of the label `name` in the function, or -1 (also where there are two)."""
    found = [m.start(1) for m in re.finditer(r"[;{}:]\s*(" + re.escape(name) + r")\s*:(?!:)",
                                             code[function[0]:function[1]])]
    return function[0] + found[0] if len(found) == 1 else -1


def loops_of(code, function):
    """(loops, why) of one function. A loop: kind, at (offset of its keyword), condition (text; None:
    none written), body ((`{`, `}`) of a block, or None), single (offset of a body that is no block and
    not empty, or None). why: not empty where something of the function is not read as a loop with
    certainty, a `goto` to a label before it included (a repetition this script has no location for)."""
    start, end = function
    words = [(m.group(1), start + m.start()) for m in re.finditer(r"\b(while|for|do|goto)\b", code[start:end])]
    loops, tails = [], set()

    def body_at(i):
        i = skip(code, i)
        if code[i:i + 1] == "{":
            return (i, closing(code, i)), None
        return None, (None if code[i:i + 1] == ";" else i)

    for word, at in words:
        if word == "do":
            body, single = body_at(at + 2)
            if body is None or body[1] < 0:
                return None, "a `do` whose body is not a block"
            tail = skip(code, body[1] + 1)
            if not re.match(r"while\s*\(", code[tail:]):
                return None, "a `do` without its `while`"
            opening = code.index("(", tail)
            tails.add(tail)
            loops.append({"kind": "do", "at": at, "condition": code[opening + 1:closing(code, opening)],
                          "body": body, "single": None})
    for word, at in words:
        if word == "goto":
            name = re.match(r"goto\s+([A-Za-z_]\w*)\s*;", code[at:])
            label = label_of(code, function, name.group(1)) if name else -1
            if label < 0:
                return None, "a `goto` whose label is not found"
            if label < at:
                return None, "a `goto` to a label before it: a repetition that is not a loop statement"
        elif word in ("while", "for") and at not in tails:
            opening = skip(code, at + len(word))
            close = closing(code, opening) if code[opening:opening + 1] == "(" else -1
            if close < 0:
                return None, f"`{word}` is not followed by a condition"
            condition = code[opening + 1:close]
            step = None
            if word == "for":
                parts = condition.split(";")
                if len(parts) != 3:
                    return None, "a `for` whose three parts are not read"
                condition, step = (parts[1] if parts[1].strip() else None), parts[2]
            body, single = body_at(close + 1)
            if body is not None and body[1] < 0:
                return None, "a block that does not end"
            loops.append({"kind": word, "at": at, "condition": condition, "step": step,
                          "body": body, "single": single})
    return loops, ""


def leading(code, function, body):
    """What a block that is the body of a loop begins with, every time it is entered: labels, empty
    statements, blocks opened without a condition and assignments of an expression without a call
    are passed (the assignments returned as temporaries: name -> expression), and then
      first: the offset of the first statement of the body that is not a label or empty (None: none);
      branch: (offset of `if`, "true" or "false", condition) where what follows is an `if` of which
              exactly one branch does nothing but leave the loop (`break`, `return`, or a `goto` to a
              label outside the body): the value is the branch that stays. None otherwise."""
    i, first, temporaries = body[0] + 1, None, {}
    while True:
        i = skip(code, i)
        label = re.match(r"(?!(?:case|default)\b)[A-Za-z_]\w*\s*:(?!:)", code[i:])
        if label:
            i += label.end()
        elif code[i] in "{;":
            i += 1
        else:
            first = i if first is None else first
            assignment = re.match(r"([A-Za-z_]\w*)\s*=(?!=)\s*([^;{}()=]*?)\s*;", code[i:])
            if not assignment or assignment.group(1) in ("return", "goto"):
                break
            temporaries[assignment.group(1)] = assignment.group(2)
            i += assignment.end()
    if code[i] == "}" and first == i:
        first = None if i == body[1] else first
    branch = None
    if re.match(r"if\s*\(", code[i:]):
        opening = code.index("(", i)
        close = closing(code, opening)
        then = skip(code, close + 1)
        then_end = statement_end(code, then)
        if then_end >= 0:
            other = skip(code, then_end)
            other_end = None
            if re.match(r"else\b", code[other:]):
                other = skip(code, other + 4)
                other_end = statement_end(code, other)

            def leaves(a, b):
                text = code[a:b].strip()
                while text.startswith("{") and text.endswith("}"):
                    text = text[1:-1].strip()
                if re.fullmatch(r"break\s*;|return\b[^;{}]*;", text):
                    return True
                jump = re.fullmatch(r"goto\s+([A-Za-z_]\w*)\s*;", text)
                if not jump:
                    return False
                label = label_of(code, function, jump.group(1))
                return label >= 0 and not body[0] < label < body[1]
            if other_end is None or other_end >= 0:
                out_then = leaves(then, then_end)
                out_else = other_end is not None and leaves(other, other_end)
                if out_then != out_else:
                    branch = (i, "false" if out_then else "true", code[opening + 1:close])
    return first, branch, temporaries


def fixed(code, name):
    """No statement of the program writes `name` (a declaration with a value apart) and nothing takes its
    address."""
    if re.search(r"&\s*" + name + r"\b", code):
        return False
    for m in re.finditer(ASSIGNED.format(name), code):
        before = code[max(code.rfind(";", 0, m.start()), code.rfind("{", 0, m.start()),
                          code.rfind("}", 0, m.start())) + 1:m.start()]
        before = "\n".join(line for line in before.split("\n") if not line.lstrip().startswith("#"))
        if not (re.match(name + r"\s*=(?!=)", code[m.start():]) and TYPE.search(before) and "(" not in before):
            return False
    return True


def counted(code, function, loop):
    """True where the loop is seen to end every time it is entered: its condition (that of a `while` or
    `for`, or of the `if` its body begins with, which leaves the loop otherwise) is `i < B` or `i <= B`;
    i is an integer local of the function whose address is not taken, written in the loop once and only by
    `i = i + 1` (or `i++`, `++i`, `i += 1`), in every round: in the third part of the `for`, or in the body
    under no condition, the body having no `continue` and no `goto` that stays in it; and B is made of
    integer literals, `+`, `-`, `*` and names that no statement of the program writes and whose address is
    not taken. Anything else: False, which says nothing about the loop."""
    body = loop["body"]
    if loop["kind"] == "do" or body is None:
        return False
    inside = code[body[0]:body[1] + 1]
    condition, temporaries = loop["condition"], {}
    if condition is None or CONSTANT_TRUE.fullmatch(condition):
        _, branch, temporaries = leading(code, function, body)
        if branch is None or branch[1] != "true":
            return False
        condition = branch[2]
    shape = re.fullmatch(r"[\s(]*([A-Za-z_]\w*)\s*<=?\s*([^<>=!&|?:,]+?)[\s)]*", condition)
    if not shape or condition.count("(") != condition.count(")"):
        return False
    i, bound = shape.group(1), shape.group(2)
    text = code[function[0]:function[1] + 1]
    declared = [s for s in re.split(r"[;{}]", text)
                if TYPE.match(s.strip()) and re.search(r"\b" + i + r"\b", s.split("=")[0])]
    if len(declared) != 1 or re.search(r"[*\[(]|\b(static|extern|volatile)\b", declared[0].split("=")[0]):
        return False
    if re.search(r"&\s*" + i + r"\b", text):
        return False
    step = r"\s*(?:{0}\s*=\s*{0}\s*\+\s*1|{0}\s*\+\+|\+\+\s*{0}|{0}\s*\+=\s*1)\s*".format(i)
    writes = [m.start() for m in re.finditer(ASSIGNED.format(i), inside)]
    if loop["kind"] == "for":
        if writes or not re.fullmatch(step, loop["step"]):
            return False
    else:
        if len(writes) != 1 or re.search(r"\bcontinue\b", inside):
            return False
        at = body[0] + writes[0]
        begin = max(code.rfind(c, 0, at) for c in ";{}") + 1
        if not re.fullmatch(step + ";", code[begin:code.index(";", at) + 1]):
            return False
        depth, k = 0, at - 1  # every block around the step, up to the body, is opened under no condition
        while k > body[0]:
            if code[k] == "}":
                depth += 1
            elif code[k] == "{":
                if depth:
                    depth -= 1
                else:
                    j = k - 1
                    while code[j].isspace():
                        j -= 1
                    if code[j] not in ";{}":
                        return False
            k -= 1
        for jump in re.finditer(r"\bgoto\s+([A-Za-z_]\w*)", inside):
            label = label_of(code, function, jump.group(1))
            if label < 0 or body[0] < label < body[1]:
                return False
    seen = set()

    def invariant(expression):
        if re.search(r"[A-Za-z_]\w*\s*\(", expression):  # a call
            return False
        for word in re.findall(r"[A-Za-z_]\w*|\d+[uUlL]*|\s+|.", expression):
            if word.isspace() or word in "+-*()" or re.fullmatch(r"\d+[uUlL]*", word):
                continue
            if not re.fullmatch(r"[A-Za-z_]\w*", word) or word == i:
                return False
            if word in temporaries:
                if word in seen or len(re.findall(ASSIGNED.format(word), inside)) != 1 or \
                        re.search(r"&\s*" + word + r"\b", text):
                    return False
                seen.add(word)
                if not invariant(temporaries[word]):
                    return False
            elif not fixed(code, word):
                return False
        return True
    return invariant(bound)


def cycle_waypoint(text):
    """(waypoint, note) for a program of which a run does not end: the type, constraint and (line, column)
    of one cycle waypoint that such a run passes infinitely often, or (None, why).

    By the text of the program alone. Of the functions `main` reaches by name (no recursion among them), the
    loops are listed; those `counted` sees to end are left out. Where exactly one is left, a run that does
    not end goes round it infinitely often (it can repeat nothing else infinitely often), and the waypoint is
      * its condition as true (`branching` at the `while` or `for`), where it has one that is not a constant;
      * else, where its body begins with an `if` of which one branch only leaves the loop: the other branch
        (`branching` at that `if`);
      * else the first statement of its body (`assumption`, the constraint `1`).
    A loop with a constant condition and an empty body: `branching` at its `while`, as before."""
    code = blank(text)
    defined = functions(code)
    if defined is None or "main" not in defined:
        return None, "the functions of the program are not read with certainty, or there is no main"
    calls = {name: {m.group(0) for m in re.finditer(r"[A-Za-z_]\w*", code[span[0]:span[1]])
                    if m.group(0) in defined} for name, span in defined.items()}
    reached, path = [], []

    def visit(name):
        if name in path:
            return False
        if name in reached:
            return True
        path.append(name)
        if not all(visit(callee) for callee in sorted(calls[name])):
            return False
        path.pop()
        reached.append(name)
        return True
    if not visit("main"):
        return None, "a function that main reaches is named in itself or in one it calls: recursion"
    left, total = [], 0
    for name in reached:
        loops, why = loops_of(code, defined[name])
        if loops is None:
            return None, f"{name}: {why}"
        total += len(loops)
        left += [(name, loop) for loop in loops if not counted(code, defined[name], loop)]
    note = f"{total} loops in the {len(reached)} functions main reaches, {total - len(left)} of them counted"
    if len(left) != 1:
        return None, (f"{note}: {len(left)} are left, and a cycle waypoint is written only where exactly one "
                      "loop can repeat")
    name, loop = left[0]
    if loop["kind"] == "do":
        return None, f"{note}: the one left is a `do`, for which no waypoint is written"
    constant = loop["condition"] is None or CONSTANT_TRUE.fullmatch(loop["condition"])
    kind, value, offset = "branching", "true", loop["at"]
    if constant and loop["body"] is not None:
        first, branch, _ = leading(code, defined[name], loop["body"])
        if branch is not None:
            offset, value = branch[0], branch[1]
        elif first is not None:
            kind, value, offset = "assumption", "1", first
        elif loop["kind"] == "for":
            return None, f"{note}: the one left is a `for` with no condition and an empty body"
    elif constant and loop["single"] is not None:
        kind, value, offset = "assumption", "1", loop["single"]
    elif constant and loop["kind"] == "for":
        return None, f"{note}: the one left is a `for` with no condition and no body"
    return {"type": kind, "value": value, "where": position(text, offset)}, note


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
        found, note = cycle_waypoint(program)
        if found is None:
            return dict(status, witness="none", reason=note)
        where = found["where"]
        constraint = {"value": found["value"]}
        if found["type"] == "assumption":
            constraint["format"] = "c_expression"
        waypoint = {"type": found["type"], "constraint": constraint,
                    "location": {"file_name": name, "line": where[0], "column": where[1]},
                    "action": "cycle"}
        entry = {"entry_type": "violation_sequence", "metadata": metadata,
                 "content": [{"segment": [{"waypoint": waypoint}]}]}
        status.update(witness="violation", cycle_segments=1, stem_segments=0,
                      location=f"{where[0]}:{where[1]}", waypoint=found["type"], loops=note)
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
