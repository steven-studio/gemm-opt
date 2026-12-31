#!/usr/bin/env python3
"""The branches of a C program on a run that does not end, by running the program.

    cycle.py --program FILE.c --data-model ILP32|LP64 --report REPORT.json --clang-dir DIR
             --work DIR [--events N] [--seconds S] [--conversion-note TEXT]
        prints one JSON object: what choose() returns, or {"reason": ...}.

Used by witness.py for a verdict REFUTED_NONTERMINATING whose report has the replayed run
(`witness.inputs`: the values the input calls return, in the order of the run; written by
the driver since 2026-12-29). The analysis runs on MLIR and has no C locations, so this is
a second run, of the C program itself, and nothing here is trusted or changes a verdict:

  1. instrument(): every `if (C)`, `while (C)`, `do ... while (C);` and `for (;C;)` whose C
     is not an integer literal gets C replaced by `__gg_b(ID, (C) != 0)`, which records
     (ID, value) and returns the value. No line is added or removed. Not instrumented:
     `switch`, `?:`, `&&`, `||`, a condition that is an integer literal, anything in a
     preprocessor directive, a keyword that comes from a macro.
  2. The program is compiled with clang (-O0, -m32 for ILP32, --rtlib=compiler-rt) and
     linked with a runtime written here: `__VERIFIER_nondet_*` and `nondet` return the
     values of the replay in order, the prefix and then the period again and again; the
     run is ended after N recorded events, after S seconds, when the program ends, or at
     a signal.
  3. choose(): if the run was ended by the limit of N events (or by a signal after at
     least 4096 events, as when a program that calls itself for ever fills its stack; then
     16 periods are asked for) and the second half of the
     events repeats with a period P at least three times, the events are taken as
     e[0:s] (e[s:s+P])^w with the least s. That the run repeats for ever is the claim of
     the analysis (its replay repeats a complete configuration); here it is only seen for
     as long as the run was watched. A witness made from it is a claim for a validator.
  4. One instrumented statement that is evaluated in the period is chosen, and its values
     over the run are written down: the values before the period, then one period.

What it cannot do, and says so in `reason`: a program that does not compile or link this
way; an entry of the replay with values that are not returns of input calls (function
arguments, memory other than the tables of a tabled stack): the C run cannot be started
there; a run that ends, or that goes on without evaluating an instrumented condition; a
period that is not seen.

The program is run on this machine, as the user. Run it under limits (witness.py is, in
run_termination.py --task-budget), or not at all (run_termination.py --witness-no-run).
"""
import argparse
import array
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# name suffix after __VERIFIER_nondet_ -> C type of the value returned
NONDET = {
    "bool": "_Bool", "char": "char", "schar": "signed char", "uchar": "unsigned char",
    "short": "short", "ushort": "unsigned short", "int": "int", "uint": "unsigned int",
    "unsigned": "unsigned int", "long": "long", "ulong": "unsigned long",
    "longlong": "long long", "ulonglong": "unsigned long long", "size_t": "__SIZE_TYPE__",
    "loff_t": "long long", "sector_t": "unsigned long", "pointer": "void *", "pchar": "char *",
    "u8": "unsigned char", "u16": "unsigned short", "u32": "unsigned int",
    "u64": "unsigned long long", "s8": "signed char", "s16": "short", "s32": "int",
    "s64": "long long", "unsigned_char": "unsigned char", "unsigned_int": "unsigned int",
    "pthread_t": "unsigned long",
}
LITERAL = re.compile(r"^[\s(]*-?(0[xX][0-9a-fA-F]+|\d+)[uUlL]*[\s)]*$")


def blank(text):
    import witness
    return witness.blank(text)


def directives(code):
    """The offsets [a, b) of preprocessor directives, continuation lines included."""
    spans, offset, lines, i = [], 0, code.split("\n"), 0
    while i < len(lines):
        start = offset
        if lines[i].lstrip().startswith("#"):
            while lines[i].rstrip().endswith("\\") and i + 1 < len(lines):
                offset += len(lines[i]) + 1
                i += 1
            spans.append((start, offset + len(lines[i])))
        offset += len(lines[i]) + 1
        i += 1
    return spans


def closing(code, opened, pair="()"):
    depth = 0
    for i in range(opened, len(code)):
        if code[i] == pair[0]:
            depth += 1
        elif code[i] == pair[1]:
            depth -= 1
            if depth == 0:
                return i
    return -1


def instrument(text):
    """(the text with its conditions recorded, the sites). A site: id, keyword, offset of
    the first character of its statement, and `usable`: whether a waypoint may name it."""
    code = blank(text)
    skip = directives(code)
    inside = lambda o: any(a <= o < b for a, b in skip)
    # the `do` of each `}` that closes the body of a do statement
    do_of, bare_do = {}, False
    for m in re.finditer(r"\bdo\b", code):
        if inside(m.start()):
            continue
        rest = re.match(r"\s*", code[m.end():]).end() + m.end()
        if code[rest:rest + 1] != "{":
            bare_do = True
            continue
        end = closing(code, rest, "{}")
        if end >= 0:
            do_of[end] = m.start()
    sites, inserts = [], []
    for m in re.finditer(r"\b(if|while|for)\b", code):
        word, at = m.group(1), m.start()
        if inside(at):
            continue
        opened = re.match(r"\s*", code[m.end():]).end() + m.end()
        if code[opened:opened + 1] != "(":
            continue
        end = closing(code, opened)
        if end < 0:
            continue
        a, b = opened + 1, end
        statement, usable = at, True
        if word == "for":
            depth, cuts = 0, []
            for i in range(a, b):
                depth += code[i] in "([{"
                depth -= code[i] in ")]}"
                if code[i] == ";" and depth == 0:
                    cuts.append(i)
            if len(cuts) != 2:
                continue
            a, b = cuts[0] + 1, cuts[1]
        elif word == "while":
            before = code[:at].rstrip()
            after = code[end + 1:].lstrip()
            if before.endswith("}") and len(before) - 1 in do_of and after.startswith(";"):
                word, statement = "do", do_of[len(before) - 1]
            elif after.startswith(";") and bare_do:
                usable = False  # may be the end of a `do` without braces: its place is not known
        condition = code[a:b]
        if not condition.strip() or LITERAL.match(condition):
            continue
        number = len(sites)
        sites.append({"id": number, "keyword": word, "offset": statement, "usable": usable})
        inserts.append((a, f"__gg_b({number},("))
        inserts.append((b, ")!=0)"))
    out, last = [], 0
    for offset, piece in sorted(inserts, key=lambda x: x[0]):
        out.append(text[last:offset])
        out.append(piece)
        last = offset
    out.append(text[last:])
    return "".join(out), sites


RUNTIME = r"""
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#define GG_EVENTS %(events)d
static const unsigned long long gg_prefix[] = {%(prefix)s 0};
static const unsigned long long gg_period[] = {%(period)s 0};
static const unsigned long gg_np = %(np)d, gg_nq = %(nq)d;
static int gg_buffer[GG_EVENTS];
static unsigned long gg_n, gg_calls;
static int gg_done;
static void gg_end(const char *why) {
  if (gg_done) _exit(0);
  gg_done = 1;
  FILE *f = fopen("%(out)s", "wb");
  if (f) {
    fprintf(f, "%%s %%lu %%lu\n", why, gg_n, gg_calls);
    fwrite(gg_buffer, sizeof(int), gg_n, f);
    fclose(f);
  }
  _exit(0);
}
int __gg_b(int id, int value) {
  gg_buffer[gg_n++] = id * 2 + value;
  if (gg_n == GG_EVENTS) gg_end("EVENTS");
  return value;
}
static unsigned long long gg_next(void) {
  unsigned long n = gg_calls++;
  if (n < gg_np) return gg_prefix[n];
  if (!gg_nq) gg_end("INPUTS");
  return gg_period[(n - gg_np) %% gg_nq];
}
static void gg_signal(int s) {
  gg_end(s == SIGALRM ? "SECONDS" : s == SIGABRT ? "ABORT" : "SIGNAL");
}
static void gg_returned(void) { gg_end("ENDED"); }
__attribute__((constructor)) static void gg_begin(void) {
  static char stack[1 << 16];
  stack_t ss = {.ss_sp = stack, .ss_size = sizeof stack};
  sigaltstack(&ss, 0);
  struct sigaction sa = {.sa_handler = gg_signal, .sa_flags = SA_ONSTACK};
  int all[] = {SIGALRM, SIGABRT, SIGSEGV, SIGFPE, SIGILL, SIGBUS};
  for (unsigned i = 0; i < sizeof all / sizeof *all; ++i) sigaction(all[i], &sa, 0);
  atexit(gg_returned);
  alarm(%(seconds)d);
}
#define GG_WEAK __attribute__((weak))
%(nondet)s
GG_WEAK int nondet(void) { return (int)gg_next(); }
GG_WEAK float __VERIFIER_nondet_float(void) { gg_end("FLOAT"); return 0; }
GG_WEAK double __VERIFIER_nondet_double(void) { gg_end("FLOAT"); return 0; }
GG_WEAK void __VERIFIER_assume(int c) { if (!c) gg_end("ASSUME"); }
GG_WEAK void __VERIFIER_error(void) { gg_end("ERROR"); }
GG_WEAK void reach_error(void) { gg_end("ERROR"); }
GG_WEAK void __VERIFIER_atomic_begin(void) {}
GG_WEAK void __VERIFIER_atomic_end(void) {}
"""


def runtime(prefix, period, events, seconds, out):
    nondet = "\n".join(
        f"GG_WEAK {kind} __VERIFIER_nondet_{name}(void) {{ return ({kind})gg_next(); }}"
        for name, kind in NONDET.items())
    row = lambda values: "".join(f"{int(v)}ULL," for v in values)
    return RUNTIME % {"events": events, "prefix": row(prefix), "period": row(period),
                      "np": len(prefix), "nq": len(period), "seconds": seconds,
                      "nondet": nondet, "out": out.replace("\\", "\\\\").replace('"', '\\"')}


def run(program, data_model, prefix, period, clang_dir, work, events=1 << 20, seconds=20):
    """{"end": why, "events": [...], "sites": [...]} or {"reason": ...}. Files kept in work."""
    work = os.path.abspath(work)  # the program is started there: its own path and that of its record must hold there, too
    os.makedirs(work, exist_ok=True)
    text = open(program, "rb").read().decode(errors="replace")
    if any(int(v) >= 1 << 64 for v in list(prefix) + list(period)):
        return {"reason": "an input value of the replay has more than 64 bits"}
    changed, sites = instrument(text)
    if not sites:
        return {"reason": "the program has no condition that is recorded here"}
    source, extra, trace = (os.path.join(work, n) for n in ("program.c", "runtime.c", "events.bin"))
    binary, header = os.path.join(work, "program"), os.path.join(work, "declare.h")
    open(source, "w").write(changed)
    open(header, "w").write("int __gg_b(int, int);\n")
    open(extra, "w").write(runtime(prefix, period, events, seconds, trace))
    if os.path.exists(trace):
        os.remove(trace)
    relaxed = ["-Wno-error=implicit-function-declaration", "-Wno-error=implicit-int",
               "-Wno-error=int-conversion", "-Wno-error=incompatible-pointer-types",
               "-Wno-error=incompatible-function-pointer-types", "-Wno-error=return-type"]
    clang = [os.path.join(clang_dir, "clang"), "-O0", "-w", "--rtlib=compiler-rt",
             "--unwindlib=none", "-ftrivial-auto-var-init=zero"] + (["-m32"] if data_model == "ILP32" else [])
    steps = [clang + relaxed + ["-include", header, "-x", "c", "-c", source, "-o", binary + ".o"],
             clang + ["-c", extra, "-o", binary + ".runtime.o"],
             clang + [binary + ".o", binary + ".runtime.o", "-lm", "-o", binary]]
    with open(os.path.join(work, "build.log"), "w") as log:
        for step in steps:
            done = subprocess.run(step, capture_output=True, text=True)
            log.write("$ " + " ".join(step) + "\n" + done.stdout + done.stderr + f"exit {done.returncode}\n")
            if done.returncode != 0:
                lines = [l for l in done.stderr.splitlines() if "error" in l]
                return {"reason": "the program is not compiled and linked for a run: " +
                                  (lines[0][-200:] if lines else f"exit {done.returncode}")}
    try:
        done = subprocess.run([binary], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=seconds + 10, cwd=work)
        note = f"exit {done.returncode}"
    except subprocess.TimeoutExpired:
        note = "ended from outside"
    if not os.path.exists(trace):
        return {"reason": f"the run of the C program left no record ({note})"}
    with open(trace, "rb") as f:
        why, count, calls = f.readline().split()
        events_seen = array.array("i")
        events_seen.frombytes(f.read(int(count) * 4))
    return {"end": why.decode(), "events": events_seen, "calls": int(calls), "sites": sites,
            "text": text}


def least_period(t):
    """The least p with t[i] == t[i + p] for every i (KMP)."""
    n = len(t)
    fail, k = [0] * n, 0
    for i in range(1, n):
        while k and t[i] != t[k]:
            k = fail[k - 1]
        if t[i] == t[k]:
            k += 1
        fail[i] = k
    return n - fail[-1] if n else 0


def choose(result, most_segments=64):
    """From run(): the statement and its values, or {"reason": ...}."""
    if "reason" in result:
        return result
    events, end, sites = result["events"], result["end"], result["sites"]
    n = len(events)
    said = {"ENDED": "the program ended", "ABORT": "the program called abort",
            "SIGNAL": "the program was ended by a signal", "ERROR": "the program reached its error call",
            "ASSUME": "an assumption of the program did not hold",
            "INPUTS": "the program asked for more input values than the replay has",
            "FLOAT": "the program asked for a floating-point input"}
    stopped = end in ("SIGNAL",) and n >= 4096
    if end in said and not stopped:
        return {"reason": f"the run of the C program with the inputs of the replay does not go on: "
                          f"{said[end]} after {n} recorded conditions and {result['calls']} input calls"}
    if end != "EVENTS" and not stopped:
        return {"reason": f"the run of the C program was still going after its seconds with {n} recorded "
                          "conditions: it repeats without evaluating a condition that is recorded here"}
    tail = events[n // 2:]
    period = least_period(tail)
    if period * (16 if stopped else 3) > len(tail):
        return {"reason": (said["SIGNAL"] + f" after {n} recorded conditions, and " if stopped else "") +
                          f"no period seen in the last {len(tail)} of {n} recorded conditions"}
    start = n - period
    while start > 0 and events[start - 1] == events[start - 1 + period]:
        start -= 1
    in_period = events[start:start + period]
    text = result["text"]
    best = None
    for site in sites:
        if not site["usable"]:
            continue
        code = site["id"] * 2
        cycle = [e & 1 for e in in_period if e >> 1 == site["id"]]
        if not cycle:
            continue
        stem = [e & 1 for e in events[:start] if e >> 1 == site["id"]]
        cycle = cycle[:least_period(cycle)]
        while stem and stem[-1] == cycle[-1]:
            stem.pop()
            cycle = cycle[-1:] + cycle[:-1]
        cycle = cycle[:least_period(cycle)]
        key = (len(stem) + len(cycle), site["offset"])
        if best is None or key < best[0]:
            best = (key, site, stem, cycle)
    if best is None:
        return {"reason": "no recorded condition that a waypoint may name is evaluated in the period"}
    _, site, stem, cycle = best
    if len(stem) + len(cycle) > most_segments:
        return {"reason": f"the simplest statement of the period needs {len(stem)} + {len(cycle)} segments, "
                          f"more than {most_segments}"}
    offset = site["offset"]
    line = text.count("\n", 0, offset) + 1
    column = offset - (text.rfind("\n", 0, offset) + 1) + 1
    return {"keyword": site["keyword"], "line": line, "column": column, "stem": stem, "cycle": cycle,
            "recorded": n, "run_prefix": start, "run_period": period,
            "periods_seen": (n - start) // period, "input_calls": result["calls"],
            "sites": len(sites), "run_ended_by": "the limit of recorded conditions" if not stopped else
            "a signal (a full stack, where the program calls itself for ever; any other fault looks the same)"}


def from_report(report, program, data_model, clang_dir, work, events=1 << 20, seconds=20, note=""):
    """`note`: the notes of convert.py for the program (conversion.tsv), which say how many
    input calls it made parameters."""
    w, r = report.get("witness") or {}, report.get("recurrent_set") or {}
    if "inputs" in w:
        kinds = w.get("parameter_kinds") or []
        values = w.get("entry", {}).get("parameters") or []
        memory = w.get("entry", {}).get("memory") or []
        prefix, period = w["inputs"]["prefix"], w["inputs"]["period"]
    elif "parameter_kinds" in r:
        # A recurrent set: its run is from one entry, every call of an input returning the
        # value of its parameter (TerminationCertificate.h, RecurrentSetWitness). The run does
        # not repeat a configuration and the order of its calls is not in the report: it is
        # done again only where every input has the same value, whatever the order.
        kinds, values, memory = r["parameter_kinds"], r.get("parameters") or [], r.get("fill") or []
        inputs = sorted({v for v, k in zip(values, kinds) if k == "input"})
        if len(inputs) > 1:
            return {"reason": "a recurrent set whose input calls return different values: the order of "
                              "the calls of its run is not in the report"}
        prefix, period = [], inputs
    else:
        return {"reason": "the report has no run with its input values"}
    # The table of a tabled stack (convert.py --recursion-stack=tabled; "tables: N memory
    # arguments" in its notes) is where the converted program keeps the calls of a function
    # that calls itself: a memory and its number of rows (two numbers where the notes say so),
    # and nothing the C program has. Where the entry has these and no other, the C program
    # starts as it does without them.
    told = re.findall(r"(?:^|; )tables: (\d+) memory arguments(?: with (\d+) dimensions of rows)?", note or "")
    tables, rows = sum(int(n) for n, _ in told), sum(int(d or n) for n, d in told)
    if tables and len(memory) == tables and kinds.count("dimension") == rows and len(values) == len(kinds):
        values = [v for v, k in zip(values, kinds) if k != "dimension"]
        kinds, memory = [k for k in kinds if k != "dimension"], []
    if memory or "dimension" in kinds or len(values) != len(kinds):
        return {"reason": f"the entry of the run has {len(memory)} memory roots and "
                          f"{kinds.count('dimension')} dimensions: the C program cannot be started there"}
    # A scalar of the entry is an argument of the MLIR function. convert.py makes one of
    #   (a) a local that may be read before it is written (--allocas arguments), and
    #   (b) the result of an input call outside every cycle ("NAME() outside every cycle:
    #       parameter %nd.NAMEn" in its notes), which the program makes once at most.
    # Which C variable or which call a scalar is, is not in the report. What is done:
    #   only (b), as many notes as scalars: the scalars are the first values the input calls
    #       return, in their order, before the values of the replay. That the calls outside
    #       every cycle come first and in the order of the parameters is assumed, not known;
    #   only (a), no such note: the C run starts every such local at zero
    #       (-ftrivial-auto-var-init), one of the values it may have;
    #   both: nothing, which is which is not known.
    # Where the run here is then another run than the replay, it is still a run of the
    # program, and what is written is what was seen of it. The result says which was done.
    scalars = [v for v, k in zip(values, kinds) if k == "scalar"]
    made_parameters = len(re.findall(r"outside every cycle: parameter %nd\.", note or ""))
    how = ""
    if scalars and made_parameters == len(scalars):
        prefix = scalars + list(prefix)
        how = (f"the {len(scalars)} scalars of the entry are taken as the first values the input calls "
               "return (assumed: the calls outside every cycle come first, in the order of the parameters)")
    elif scalars and made_parameters == 0:
        how = (f"the entry has {len(scalars)} locals that may be read before they are written, "
               f"{sum(1 for v in scalars if int(v) != 0)} of them not zero in the run of the analysis; "
               "the C run starts every such local at zero")
    elif scalars:
        return {"reason": f"the entry of the run has {len(scalars)} scalars, {made_parameters} of them results "
                          "of input calls outside every cycle and the others locals: which is which is "
                          "not in the report"}
    result = run(program, data_model, prefix, period, clang_dir, work,
                 events, seconds)
    chosen = choose(result)
    if how:
        chosen["entry"] = how
    with open(os.path.join(work, "chosen.json"), "w") as f:
        json.dump(chosen, f)
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program", required=True)
    ap.add_argument("--data-model", required=True, choices=["ILP32", "LP64"])
    ap.add_argument("--report", required=True)
    ap.add_argument("--function")
    ap.add_argument("--clang-dir", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--events", type=int, default=1 << 20)
    ap.add_argument("--seconds", type=int, default=20)
    ap.add_argument("--conversion-note", default="")
    a = ap.parse_args()
    reports = json.load(open(a.report))
    if a.function:
        reports = [r for r in reports if r.get("function") == a.function]
    if len(reports) != 1:
        print(json.dumps({"reason": f"{len(reports)} functions in the report"}))
        return 0
    print(json.dumps(from_report(reports[0], a.program, a.data_model, a.clang_dir, a.work,
                                 a.events, a.seconds, a.conversion_note)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
