#!/usr/bin/env python3
"""C (the WDK termination benchmarks) -> LLVM IR -> MLIR (func, arith, cf, memref).

    convert.py --clang-dir DIR --out DIR [--nondet call|oracle] [--pure-input NAME]...
               [--signed-overflow wrap|stop] [--calls refuse|inline [--recursion refuse|loop]]
               [--mutual-recursion refuse|inline] [--recursion-returns keep|forward|slice]
               [--recursion-stack refuse|explicit|tabled]
               [--arrays memory|scalars [--arrays-limit N] [--out-of-range access|stop]]
               [--cells memory|typed]
               [--allocas memory|arguments] file.c ...

One MLIR function @wdk_<name> per C file, from its main(). What the conversion decides:

  * Target i386-pc-windows-msvc (long and pointers are 32 bits, as in the drivers the
    programs were cut from; S5933DK1.c itself declares size_t as unsigned int), -std=gnu89
    (the programs call nondet() without declaring it; a file gnu89 does not take is
    given to gnu99 with an undeclared function still let through), -fwrapv (signed overflow wraps: the
    semantics Falke, Kapur and Sinz state in their footnote 1), -O0 and then mem2reg only.
    --signed-overflow=stop instead (not for this benchmark): no -fwrapv, and after every
    add, sub and mul that clang then marks nsw a branch that ends the run where it
    overflowed. C leaves such a run undefined; what is said of the program is then said of
    its runs with no such overflow. Division, shifts and conversions are not looked at.
  * A local that is read before it is written ("// nondet" in the sources) is one function
    parameter: every scalar local gets a parameter stored into it at entry, and mem2reg
    leaves the parameter where no assignment came first.
    A value LLVM writes as undef or poison is refused (--undef=refuse, the default):
    each use of undef may see another value, and a branch on it is undefined.
    --undef=parameter makes it one more parameter, as this benchmark's files were made.
  * assume(c) is `if (!c) return 0;` (prelude.h): a run on which c is false ends at once.
  * A call to a function that has no body and returns an integer (nondet(),
    READ_PORT_UCHAR()):
      - a pure input (below) at a place the program passes once at most (no cycle): one
        more parameter, exactly. With --nondet=oracle every such function is read so, the
        benchmark's reading of its sources;
      - otherwise, --nondet=call: a call to an external MLIR function, as written. The
        declaration says what the function is, by one rule on its name and its call
        (pure_input below), the same for every file:
          * `gg.pure_input` where the name is on the list of pure inputs (nondet, and
            every --pure-input NAME; NAME* is every name that begins so): any value at each call and nothing else done, the
            benchmark's own reading of nondet(). The arguments of such a call are not
            passed on: the list says the result is any value whatever they are, and that
            the call does nothing to what they point at. For nondet this is the
            benchmark's; for a NAME it is the claim of whoever gives --pure-input, and
            conversion.tsv says where arguments were left out;
          * no attribute otherwise: min(a, b) is a function of its arguments and
            READ_PORT_UCHAR(port) reads a device, and nothing here says what either may
            do. The arguments are not passed on: such a call is refused by the analysis
            either way, in a cycle or not;
      - in a cycle, --nondet=oracle: memref.load of an unknown array of 2^32 elements at a
        32-bit counter that the call increments: never out of bounds, and the values come
        round again after 2^32 calls (an approximation: see README.md).
  * A call to a function that has no body and returns nothing, or something that is not
    an integer, is refused (it was dropped where it returned nothing, until 2026-12-22):
    that its result is not used says nothing of what it does. So are memset, memcpy and
    memmove (their writes are not converted), a pure input that returns nothing, and a
    pure input that is given a pointer. Only LLVM's markers are dropped (NO_EFFECT).
  * A call to a function the file defines is refused (--calls=refuse, the default: the
    benchmark has none). --calls=inline (not for this benchmark): LLVM's inliner puts the
    body in place of the call before anything else is done (a recursive function stays a
    call, and is refused), and a call that ends the run is main's return: to abort, exit,
    _Exit, _exit or __assert_fail, declared noreturn and without a body (PROCESS_ENDERS,
    and what the file must not name: signal, atexit), or to a function defined in one block
    with nothing but locals, stores and calls of which the first is such a call
    (reach_error). What is then not said: that the assertion failed. Only that the run
    ended there. A call to any other function declared noreturn is refused: the attribute
    says that the function does not come back, not that the process ends, and clang has
    already dropped what the program does after the call. Not so a pure input: the list
    says that it returns a value, so clang is given the file without the attribute of its
    declaration (inputs_return).
    A local of an inlined function is refused where main uses it outside its lifetime,
    reads it before the function has written it, or lets its address go where it is not
    followed (check_lifetimes, on the llvm.lifetime markers of LLVM's inliner).
  * --recursion=loop, with --calls=inline (not for this benchmark): a function that calls
    itself is first given to LLVM's tail call elimination (loop_recursion). Where that
    leaves it with no call to itself it is a loop, and is inlined; otherwise it is for
    --recursion-returns and --recursion-stack, and a call that they leave is refused.
    Functions that call each other are for --mutual-recursion.
  * --mutual-recursion=refuse|inline (inline where not given), with --recursion=loop (not
    for this benchmark): inline: of two functions that call each other, the whole of their
    cycle of calls and neither calling itself, one is put in place of its calls
    (merge_mutual), and the other calls itself. refuse: their calls stay, and are refused.
  * --recursion-returns=keep|forward|slice (slice where not given), with --recursion=loop
    (not for this benchmark): a function that still calls itself, and after each such call
    only works out what it returns, has the call made its last act (return_calls). forward:
    only where what is returned is the call's result, unchanged. slice: also where the
    value differs, and nothing reads it or main only chooses by it how it ends.
  * --recursion-stack=refuse|explicit|tabled (tabled where not given), with
    --recursion=loop (not for this benchmark): a function that still calls itself after
    all that is made one loop that keeps its calls itself: of each that has not come back
    where it goes on and the values it needs there, and the value of the one that has.
    Only where what the function does is decided by its arguments, integers of 32 bits
    together at most, for tabled of 64 (why_not_by_arguments). explicit: a stack of 2^32
    frames (explicit_stack). tabled: the stack and the calls that have returned are rows of
    one table, an argument of any contents and any number of rows; a call that was made
    before has the value it had, and a call inside of itself starts itself again
    (tabled_stack: the steps, and why a run is infinite exactly where the function's is).
  * --arrays=scalars (not for this benchmark): an array of 16 integers at most
    (--arrays-limit N: of N) that main
    only reads and writes by index, a local or a global of the file, is that many locals
    (scalar_arrays). An index that is not a constant is tested: in range, a select over
    the locals; out of range, the access as it was written, to an array of that size, so
    that what is said of the program is what was said with the array in memory.
    --out-of-range=stop instead ends the run there, with no access: another program,
    as --signed-overflow=stop is.
  * --cells=typed (not for this benchmark): `int *p = alloca(sizeof(int))`, K bytes with
    no type to clang, is a local of the integer type of that size where main only loads
    and stores that type at p (typed_cells). Anything else done with p leaves it as it was.
  * --allocas=arguments (not for this benchmark): `char *s = alloca(n)` is an argument of
    the function, a memory of n elements of any contents that no other memory overlaps;
    a pointer into it is an offset, and a store that a load is sure to come after, with
    no other store between, is forwarded to it (offset_pointers). That what was
    allocated holds any values where it was not written is this conversion's reading.
  * Arrays, address-taken locals, struct fields and globals are memrefs; a pointer is a
    (memref, index) pair followed through getelementptr. One address is one memref and one
    index, however it is written: a struct starts where its first field starts
    (Emitter.starts), and 4 bytes into an array of int is its second element
    (Emitter.elements). Anything else is refused, by name.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile


class Refused(Exception):
    pass


INT = re.compile(r"^i(\d+)$")
BINARY = {"add": "addi", "sub": "subi", "mul": "muli", "and": "andi", "or": "ori",
          "xor": "xori", "shl": "shli", "lshr": "shrui", "ashr": "shrsi", "udiv": "divui",
          "sdiv": "divsi", "urem": "remui", "srem": "remsi"}
CASTS = {"zext": "extui", "sext": "extsi", "trunc": "trunci"}
ORACLE = 1 << 32
# Functions without a body that return any value and do nothing else, whatever their
# arguments, by name. nondet is the benchmark's (Cook et al. write nondet() for an unknown
# value); --pure-input adds to it.
PURE_INPUTS = ("nondet",)
FLAGS = {"nsw", "nuw", "exact", "inbounds", "disjoint", "nneg", "volatile", "noundef",
         "zeroext", "signext", "dso_local", "samesign"}


def run(cmd):
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise Refused("command failed: " + " ".join(cmd) + "\n" + done.stderr[:400])
    return done.stdout


def main_body(text):
    """(lines before, header, body lines, lines after) of @main."""
    lines = text.split("\n")
    start = next((i for i, l in enumerate(lines) if re.match(r"define .*@main\(", l)), None)
    if start is None:
        raise Refused("no main()")
    end = next(i for i in range(start, len(lines)) if lines[i] == "}")
    return lines[:start], lines[start], lines[start + 1:end], lines[end:]


def blocks_of(body):
    """[(label, [instruction lines])], the entry block first under the name 'entry'."""
    out, label, cur = [], "entry", []
    for line in body:
        m = re.match(r"^([-\w.$]+):", line)
        if m:
            if cur or out or m.group(1) != "entry":
                out.append((label, cur))
            label, cur = m.group(1), []
            continue
        s = line.split(";")[0].strip()
        if s:
            cur.append(s)
    out.append((label, cur))
    if out and out[0][0] == "entry" and not out[0][1] and len(out) > 1 and out[1][0] == "entry":
        out.pop(0)
    return out


def successors(instructions):
    last = instructions[-1]
    if last.startswith("switch"):
        joined = " ".join(instructions[instructions.index(last):])
        return re.findall(r"label %([-\w.$]+)", joined)
    return re.findall(r"label %([-\w.$]+)", last)


def merge_switch(instructions):
    """A switch is printed over several lines: one instruction."""
    out, i = [], 0
    while i < len(instructions):
        if instructions[i].startswith("switch") and not instructions[i].rstrip().endswith("]"):
            j = i
            while not instructions[j].rstrip().endswith("]"):
                j += 1
            out.append(" ".join(instructions[i:j + 1]))
            i = j + 1
        else:
            out.append(instructions[i])
            i += 1
    return out


def in_cycle(blocks):
    succ = {label: successors(ins) for label, ins in blocks}
    cyclic = set()
    for label in succ:
        seen, stack = set(), list(succ[label])
        while stack:
            b = stack.pop()
            if b == label:
                cyclic.add(label)
                break
            if b not in seen:
                seen.add(b)
                stack.extend(succ.get(b, []))
    return cyclic


def functions_of(text):
    """name -> the lines of its body, for every function the module defines."""
    found = {}
    for m in re.finditer(r"^define [^@]*@([-\w.$]+)\(.*?\{\n(.*?)^\}", text, re.M | re.S):
        found[m.group(1)] = [l.strip() for l in m.group(2).splitlines() if l.strip()]
    return found


# The functions without a body a call to which ends the process, by what the C standard,
# POSIX and the C library say of them, and what a file must not name for that to hold:
#   abort           raises SIGABRT; ends the process "unless the signal SIGABRT is being
#                   caught and the signal handler does not return" (C11 7.22.4.1, POSIX)
#   __assert_fail   what glibc's assert calls: writes the message to stderr and calls abort
#                   (glibc assert/assert.c, sysdeps/posix/libc_fatal.c: "Kill the
#                   application. abort ();"), so as abort
#   exit            first calls the functions registered by atexit (C11 7.22.4.4), and the
#                   file's destructors (llvm.global_dtors), which may run for ever
#   _Exit, _exit    "shall not call functions registered with atexit() nor any registered
#                   signal handlers" (POSIX _Exit; C11 7.22.4.5)
# Assumed of the environment, and checked by nothing: these names are the C library's (the
# file only declares them); a function without a body that the file calls sets no signal
# handler and registers nothing with atexit (prepare refuses a call to one that returns no
# integer, and leaves one that does an external call, which the analysis refuses); a write
# to stderr comes back.
# That a function is declared noreturn is not on this list: it says the function does not
# come back, not that the process ends (void spin(void) { for (;;); } can be declared so).
HANDLERS = ("signal", "sigaction", "bsd_signal", "sysv_signal", "sigset", "sigvec")
# What makes code of the file run after main returns or exit is called (the functions that
# register one, and the list of the file's destructors), and before main is called (its
# constructors).
AT_EXIT = ("atexit", "on_exit", "__cxa_atexit", "llvm.global_dtors")
BEFORE_MAIN = ("llvm.global_ctors",)
PROCESS_ENDERS = {"abort": HANDLERS, "__assert_fail": HANDLERS, "exit": AT_EXIT, "_Exit": (), "_exit": ()}


def names(text, name):
    """Whether the module names the function: declares, defines, calls or takes its address."""
    return re.search(r"@" + re.escape(name) + r"(?![-\w.$])", text) is not None


def outside_main(text):
    """Refuses a file in which a run is more than main's: main's return is taken for the end
    of the run, and it is not where a function registered by atexit or a destructor is then
    called (C11 5.1.2.2.3: a return from main is a call of exit; 7.22.4.4), which may run
    for ever; nor is main's first instruction the start where a constructor runs before
    it. Such a function is not converted, so nothing can be said of it: the file is refused
    whatever the function does. (Not seen: a function without a body that registers one.)"""
    named = [n for n in AT_EXIT if names(text, n)]
    if named:
        raise Refused(f"main's return need not end the process: the file names {', '.join(named)}")
    named = [n for n in BEFORE_MAIN if names(text, n)]
    if named:
        raise Refused(f"main is not where the run starts: the file names {', '.join(named)}")


def noreturn_groups(text):
    return {m.group(1) for m in re.finditer(r"^attributes (#\d+) = \{[^}]*\bnoreturn\b", text, re.M)}


def declared_noreturn(text):
    """The functions without a body that are declared noreturn."""
    groups = noreturn_groups(text)
    return {m.group(1) for m in re.finditer(r"^declare [^@]*@([-\w.$]+)\(.*\)(.*)$", text, re.M)
            if "noreturn" in m.group(2).split() or groups & set(m.group(2).split())}


# A function and the attributes written after its parameters, int f(void) __attribute__((noreturn));
# these are its own (GCC: they apply to the declared function). Strings and comments are matched
# first, so that nothing in one is taken for a declaration.
ATTRIBUTES = re.compile(r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/'
                        r'|\b(\w+)\s*\([^()"]*\)((?:\s*__attribute__\s*\(\([^;{}"]*?\)\))+)', re.S)


def inputs_return(text, functions):
    """The C text with noreturn taken out of the attributes of these functions, spaces in its
    place: everything else stays as it is and where it is. For pure inputs that are declared so
    (extern int __VERIFIER_nondet_int () __attribute__ ((__noreturn__)); in termination-bwb/
    reverse-bits1 of sv-benchmarks). Whoever lists a pure input says that it returns a value, as
    SV-COMP's rules do of theirs ("can be assumed to return an arbitrary value of the indicated
    type"), and the attribute says that it does not: the list is what holds. Written in another
    way (before the name, as _Noreturn, by a macro) the attribute stays, and the call is refused."""
    def without(m):
        if m.group(1) not in functions:
            return m.group(0)
        plain = re.sub(r"\b(?:noreturn|__noreturn__)\b", lambda word: " " * len(word.group(0)), m.group(2))
        return m.group(0)[:m.start(2) - m.start(0)] + plain
    return ATTRIBUTES.sub(without, text)


def not_an_ender(text, name, listed=PURE_INPUTS):
    """Why a call to a function declared noreturn is not taken to end the process."""
    if pure_input(name, "", listed)[0]:
        return (f"{name} is a pure input and is declared noreturn: a call that returns a value "
                f"does return, and clang has dropped what follows the call")
    if name not in PROCESS_ENDERS:
        return f"{name} is declared noreturn and is not a function known to end the process"
    named = [n for n in PROCESS_ENDERS[name] if names(text, n)]
    return f"{name} need not end the process where the file names {', '.join(named)}"


def run_enders(text):
    """The functions a call to which ends the run (--calls=inline): those without a body that
    are declared noreturn and are known to end the process (PROCESS_ENDERS: abort, exit,
    __assert_fail, where the file names nothing that can keep them from it), and those defined
    with nothing in them but locals, stores and calls of which the first is to such a function
    (reach_error() { __assert_fail(...); }). Any other function declared noreturn is not one:
    inline_calls refuses a call to it."""
    enders = {name for name in declared_noreturn(text)
              if name in PROCESS_ENDERS and not any(names(text, n) for n in PROCESS_ENDERS[name])}
    bodies = functions_of(text)
    changed = True
    while changed:
        changed = False
        for name, lines in bodies.items():
            if name in enders or name == "main":
                continue
            calls, plain = [], True
            for line in lines:
                line = line.split(";")[0].strip()
                m = re.match(r"^(?:%[-\w.$]+ = )?(?:tail |notail |musttail )?call [^@]*@([-\w.$]+)\(", line)
                if m:
                    calls.append(m.group(1))
                elif not (re.match(r"^[-\w.$]+:$", line) or " = alloca " in line or line.startswith("store ")
                          or " = load " in line or line == "unreachable" or not line):
                    plain = False
            # one block, and the first call that is not to a function with no body is an ender
            if plain and sum(1 for l in lines if re.match(r"^[-\w.$]+:", l)) <= 1 and calls and calls[0] in enders:
                enders.add(name)
                changed = True
    return enders


def bytes_of(type_, pointer_bytes):
    """The size of an integer, a pointer, a float or an array of them; None for the rest."""
    type_ = type_.strip()
    m = INT.match(type_)
    if m:
        return (int(m.group(1)) + 7) // 8
    if type_ in ("ptr", "float", "double"):
        return {"ptr": pointer_bytes, "float": 4, "double": 8}[type_]
    m = re.match(r"^\[(\d+) x (.+)\]$", type_)
    if m:
        inner = bytes_of(m.group(2), pointer_bytes)
        return None if inner is None else int(m.group(1)) * inner
    return None


INT_ARRAY = re.compile(r"^\[([1-9]\d*) x (i\d+)\]$")
SIZE = {"i8": 1, "i16": 2, "i32": 4, "i64": 8}      # the bytes from one element of an array to the next


def types_in(text):
    """The types in a list of them, as LLVM writes the fields of a struct. A comma inside of
    brackets is not between two of them."""
    found, depth = [""], 0
    for c in text:
        depth += (c in "[{<(") - (c in ")>}]")
        if c == "," and depth == 0:
            found.append("")
        else:
            found[-1] += c
    return [t.strip() for t in found if t.strip()]


def lifetime_findings(text, through_cells=False):
    """What main does with each alloca that has llvm.lifetime markers (LLVM's inliner puts
    them round the locals of a function it inlines), by one pass over main's blocks:

      after end   a load, a store or any other use of a pointer into it that a run can reach
                  after its llvm.lifetime.end and before another llvm.lifetime.start;
      read first  a load that a run can reach from the llvm.lifetime.start (or from an end,
                  or from entry) with no store of the whole of it on the way. A store counts
                  only if it is to the alloca itself and of as many bytes as it has;
      escape      a pointer into it stored as a value, passed to a call, returned, compared
                  or made an integer: the pointers followed here are then not all of them;
      mixed       a phi or select of a pointer into it and of anything else.

    The pointers into an alloca are those made from it by getelementptr, bitcast, freeze,
    phi and select; with through_cells (the module before mem2reg, where a pointer variable
    is a cell) also what is loaded from a cell that a pointer into it was ever stored to.
    Returns [(alloca, finding, where)], at most one of a kind per alloca."""
    try:
        _, header, body, _ = main_body(text)
    except Exception:
        return []
    m = re.search(r"^target datalayout = \"[^\"]*?p:(\d+)", text, re.M)
    pointer_bytes = int(m.group(1)) // 8 if m else 8
    blocks = blocks_of(body)
    order = [l for l, _ in blocks]
    code = dict(blocks)
    V = r"%[-\w.$]+"
    succ = {l: [t for t in re.findall(r"label %([-\w.$]+)", ins[-1]) if t in code] if ins else [] for l, ins in blocks}
    size = {}
    for _, ins_ in blocks:
        for ins in ins_:
            am = re.match(rf"^({V}) = alloca ([^,]+)(?:, i\d+ (\d+))?", ins)
            if am:
                one = bytes_of(am.group(2), pointer_bytes)
                size[am.group(1)] = None if one is None else one * int(am.group(3) or 1)
    marker = rf"^call void @llvm\.lifetime\.(start|end)\.p0\((?:i64 [^,]+, )?ptr (?:nonnull )?({V})\)"
    marked = {mm.group(2) for _, ins_ in blocks for ins in ins_ for mm in [re.match(marker, ins)] if mm} & set(size)
    if not marked:
        return []
    root = {a: {a} for a in marked}

    def sources(op, rest):
        if op == "getelementptr":
            return re.findall(rf"ptr ({V}|@[-\w.$]+|null|undef|poison)", rest)[:1]
        if op == "phi":
            return re.findall(rf"\[ ({V}|@[-\w.$]+|null|undef|poison), ", rest) if rest.strip().startswith("ptr") else []
        if op == "select":
            return re.findall(rf"ptr ({V}|@[-\w.$]+|null|undef|poison)", rest)
        return re.findall(rf"ptr ({V})", rest)[:1]

    derived = rf"^({V}) = (getelementptr|bitcast|freeze|phi|select)\b(.*)$"
    kept = {}                                       # cell -> the pointers stored to it
    if through_cells:
        for _, ins_ in blocks:
            for ins in ins_:
                km = re.match(rf"^store ptr ({V}), ptr ({V})(?:,|$)", ins)
                if km:
                    kept.setdefault(km.group(2), []).append(km.group(1))
    changed = True
    while changed:
        changed = False
        for _, ins_ in blocks:
            for ins in ins_:
                km = re.match(rf"^({V}) = load ptr, ptr ({V})(?:,|$)", ins) if kept else None
                if km:
                    roots = set().union(*[root.get(o, set()) for o in kept.get(km.group(2), ())] or [set()])
                    if roots and not roots <= root.get(km.group(1), set()):
                        root[km.group(1)] = root.get(km.group(1), set()) | roots
                        changed = True
                    continue
                dm = re.match(derived, ins)
                if not dm:
                    continue
                roots = set().union(*[root.get(o, set()) for o in sources(dm.group(2), dm.group(3))] or [set()])
                if roots and not roots <= root.get(dm.group(1), set()):
                    root[dm.group(1)] = root.get(dm.group(1), set()) | roots
                    changed = True
    found, seen = [], set()

    def report(a, kind, where):
        if (a, kind) not in seen:
            seen.add((a, kind))
            found.append((a, kind, where))

    events = {l: [] for l in order}
    for label, ins_ in blocks:
        for i, ins in enumerate(ins_):
            mm = re.match(marker, ins)
            if mm:
                if mm.group(2) in marked:
                    events[label].append((i, mm.group(1), mm.group(2), ins))
                continue
            dm = re.match(derived, ins)
            if dm:
                ops = sources(dm.group(2), dm.group(3))
                into = [o for o in ops if o in root]
                if dm.group(2) in ("phi", "select") and into and (len(into) < len(ops) or len({frozenset(root[o]) for o in into}) > 1
                                                                 or any(len(root[o]) > 1 for o in into)):
                    for a in root[dm.group(1)]:
                        report(a, "mixed", ins)
                continue
            sm = re.match(rf"^store (.+?) ({V}|[-\w.@]+), ptr ({V})(?:,|$)", ins)
            if sm:
                type_, value, pointer = sm.groups()
                for a in root.get(value, ()):
                    report(a, "escape", ins)
                    events[label].append((i, "use", a, ins))
                for a in root.get(pointer, ()):
                    whole = pointer == a and size[a] is not None and bytes_of(type_, pointer_bytes) == size[a]
                    events[label].append((i, "write" if whole else "use", a, ins))
                continue
            ld = re.match(rf"^({V}) = load (.+?), ptr ({V})(?:,|$)", ins)
            if ld:
                for a in root.get(ld.group(3), ()):
                    events[label].append((i, "read", a, ins))
                continue
            if re.match(rf"^({V}) = alloca\b", ins):
                continue
            for p in re.findall(V, ins.split(" = ", 1)[-1]):
                for a in root.get(p, ()):
                    report(a, "escape", ins)
                    events[label].append((i, "use", a, ins))
    for a in sorted(marked):
        state = {order[0]: (True, True)}            # (may be dead, may be unwritten) at the block's start

        def run(label, say):
            dead, unwritten = state[label]
            for _, kind, x, ins in sorted(events[label]):
                if x != a:
                    continue
                if kind == "start":
                    dead, unwritten = False, True
                elif kind == "end":
                    dead, unwritten = True, True
                else:
                    if say and dead:
                        report(a, "after end", ins)
                    elif say and kind == "read" and unwritten:
                        report(a, "read first", ins)
                    if kind == "write":
                        unwritten = False
            return dead, unwritten

        work = [order[0]]
        while work:
            label = work.pop()
            out = run(label, False)
            for t in succ[label]:
                new = out if t not in state else (state[t][0] or out[0], state[t][1] or out[1])
                if state.get(t) != new:
                    state[t] = new
                    work.append(t)
        for label in order:
            if label in state:
                run(label, True)
    return found


WHY_LIFETIME = {
    "after end": "is used after the function it is a local of has returned (llvm.lifetime.end)",
    "read first": "is read before it is written in the function it is a local of: C gives no value, and here "
                  "it would be what an earlier call left, or one value for the whole run",
    "escape": "has its address stored, passed on, compared or made an integer, so that what reads and "
              "writes it is not known",
    "mixed": "is pointed to by a pointer that may point elsewhere too",
}


def check_lifetimes(text, clang_dir):
    """--calls=inline, before the markers are dropped: refuses a file in which a local of an
    inlined function is used outside its lifetime, read before it is written, or has its
    address go where it is not followed (lifetime_findings). Twice: on the module as the
    inliner left it, for the locals that mem2reg makes values (they are only loaded and
    stored there), and after mem2reg, which keeps the markers of the locals it leaves in
    memory and makes the pointers to them values."""
    done = subprocess.run([os.path.join(clang_dir, "opt"), "-S", "-passes=mem2reg", "-o", "-"],
                          input=text, capture_output=True, text=True)
    if done.returncode != 0:
        raise Refused("opt (mem2reg, for the lifetimes): " + done.stderr[:400])
    try:
        in_memory = set(re.findall(r"^\s*(%[-\w.$]+) = alloca ", "\n".join(main_body(done.stdout)[2]), re.M))
    except Exception:
        return
    for module, keep in ((text, lambda a: a not in in_memory), (done.stdout, lambda a: True)):
        for a, kind, where in lifetime_findings(module):
            if a.startswith((FRAME, TABLE)):
                # The stack's own. explicit_stack reads its frames only under sp, where one was
                # written; what tabled_stack reads of its table it believes only where it was.
                continue
            if keep(a) and (kind in ("after end", "read first") or a in in_memory):
                raise Refused(f"lifetime: {a}, a local of an inlined function, {WHY_LIFETIME[kind]} ({where.strip()[:80]})")


VOLATILE = re.compile(r"\b(?:load|store)(?: atomic)? volatile\b|\b(?:atomicrmw|cmpxchg(?: weak)?) volatile\b"
                      r"|@llvm\.mem(?:set|cpy|move)\.[^(]*\([^)]*, i1 true\)")


def no_volatile(text):
    """Refuses a file with an access to a volatile object anywhere in it. C (N1570 6.7.3p7):
    such an object "may be modified in ways unknown to the implementation", so two reads
    of it need not agree, and a store to it need not be what is read next; a value or a
    cell in memory, which is all there is here, keeps what was last stored. clang marks
    every such access (`load volatile`, `store volatile`, the last argument of llvm.memcpy
    and the like, atomicrmw and cmpxchg), in a function that main does not call too."""
    m = VOLATILE.search(text)
    if m:
        line = text[text.rfind("\n", 0, m.start()) + 1:text.find("\n", m.end())].strip()
        raise Refused(f"volatile: an access to an object that may change between two reads of it ({line[:80]})")


def scope_findings(text):
    """On the module clang makes with the scope of every local marked (-O1 with LLVM's
    passes off: llvm.lifetime.start where a block is entered or the declaration is
    reached, llvm.lifetime.end where the block is left), for every function of the file:
    [(function, alloca, finding, where)] with the findings of lifetime_findings

      after end   a load, a store or a call with a pointer to a local after its block was left;
      read first  only for a local whose llvm.lifetime.start is in a cycle: a read that a
                  run can reach from that start with no store of the whole of it on the
                  way. The local of a loop's body is a new one each time round (N1570
                  6.2.4p6: its value "becomes indeterminate each time the declaration is
                  reached"); at -O0 it is one alloca for the whole run, which keeps what
                  the time before left there.

    A local that is read before it is written and whose scope is entered once (main's own
    `int x; while (x)`) is not reported: it is one parameter, as before."""
    datalayout = re.search(r"^target datalayout = .*$", text, re.M)
    found = []
    for m in re.finditer(r"^define [^@\n]*@([-\w.$]+)\(.*?\{\n(.*?)^\}", text, re.M | re.S):
        body = re.sub(r"(call void @llvm\.lifetime\.(?:start|end)\.p0\([^)\n]*\))[^\n]*", r"\1", m.group(2))
        body = "\n".join(line.split(", !")[0] for line in body.split("\n"))
        one = (datalayout.group(0) + "\n" if datalayout else "") + "define i32 @main() {\n" + body + "}\n"
        findings = lifetime_findings(one, through_cells=True)
        if not findings:
            continue
        blocks = blocks_of(main_body(one)[2])
        cyclic = in_cycle(blocks)
        restarted = {sm.group(1) for label, ins_ in blocks if label in cyclic for ins in ins_
                     for sm in [re.match(r"^\s*call void @llvm\.lifetime\.start\.p0\((?:i64 [^,]+, )?ptr (?:nonnull )?(%[-\w.$]+)\)", ins)] if sm}
        for a, kind, where in findings:
            # after end: a load, a store or a call; that the pointer is returned or compared is no use
            access = re.match(r"^(?:%[-\w.$]+ = )?(?:load|store|call|invoke)\b", where.strip())
            if (kind == "after end" and access) or (kind == "read first" and a in restarted):
                found.append((m.group(1), a, kind, where))
    return found


WHY_SCOPE = {
    "after end": "is used after its block was left",
    "read first": "is a new object each time its block is entered, and is read there before it is "
                  "written: C gives no value, and here it would be what the time before left",
}


def check_scopes(text):
    for function, a, kind, where in scope_findings(text):
        raise Refused(f"scope: {a}, a local of {function}, {WHY_SCOPE[kind]} ({where.strip()[:80]})")


ENDING = re.compile(r"^(\s*%[-\w.$]+ = )(add|sub|mul|shl|udiv|sdiv|urem|srem) ((?:nuw |nsw |exact )*)(i\d+) ([^,\n]+), (\S+)$", re.M)
HIDDEN = re.compile(r"^(\s*%[-\w.$]+ = )(?:tail |notail )?call i\d+ @cv\.ends\.(\w+)((?:\.(?:nuw|nsw|exact))*)\.(i\d+)"
                    r"\(i\d+ ([^,\n]+), i\d+ ([^,\n)]+)\)(?: #\d+)?$", re.M)


def opt_keeping_ends(text, clang_dir, *passes, overflow="stop"):
    """LLVM's opt with these passes, on the module with each operation where a run can end
    (ends_a_run: one that is not to overflow, a division) written as a call to a function
    LLVM knows nothing of, and made that operation again after. For the inliner and tail
    call elimination: LLVM may give such an operation any value where C leaves the run
    undefined, and here the run ends there. Its inliner works out what it copies
    (CloneFunction.cpp: simplifyInstruction): 2147483647 + 1 comes out as -2147483648, and
    x + (y - x) as y; tail call elimination puts what stands after a call before it
    (canMoveAboveCall). A call is neither worked out, moved nor dropped. mem2reg and
    reg2mem need none of this: they simplify phis and nothing else."""
    names_ = {}

    def hide(m):
        result, op, flags, type_, a, b = m.groups()
        if op in ("add", "sub", "mul", "shl") and (not flags or overflow != "stop"):
            return m.group(0)
        name = "cv.ends." + ".".join([op] + flags.split() + [type_])
        names_[name] = f"declare {type_} @{name}({type_}, {type_})"
        return f"{result}call {type_} @{name}({type_} {a}, {type_} {b})"

    hidden = ENDING.sub(hide, text)
    done = subprocess.run([os.path.join(clang_dir, "opt"), "-S", *passes, "-o", "-"],
                          input=hidden + "\n" + "\n".join(names_.values()) + "\n", capture_output=True, text=True)
    if done.returncode == 0:
        done.stdout = HIDDEN.sub(lambda m: f"{m.group(1)}{m.group(2)} {''.join(f + ' ' for f in m.group(3).split('.') if f)}"
                                           f"{m.group(4)} {m.group(5)}, {m.group(6)}", done.stdout)
        done.stdout = re.sub(r"^declare i\d+ @cv\.ends\..*\n", "", done.stdout, flags=re.M)
        if "@cv.ends." in done.stdout:
            raise Refused("opt: an operation where a run can end did not come back")
    return done


def check_recursive_locals(text):
    """--recursion=loop, before anything is made of a function that is called again before
    it has returned (the functions in a cycle of calls). Each such call has locals of its
    own, of no value at first (N1570 6.2.4p6: "If the block is entered recursively, a new
    instance of the object is created each time. The initial value of the object is
    indeterminate."). What is made of the function goes through LLVM's mem2reg, which
    writes undef for one that is read before it is written, or takes the value of the path
    that did write it. So such a read is refused here, as check_lifetimes refuses it in a
    function that is inlined. A result that some way through the function does not write is
    one (clang's %retval) only where a caller uses what a call returns (6.9.1p12)."""
    datalayout = re.search(r"^target datalayout = .*$", text, re.M)
    graph, bodies = calls_of(text), functions_of(text)
    for name, lines in bodies.items():
        if name == "main" or name not in reached(graph, name):
            continue
        marked = []
        for line in lines:
            m = re.match(r"^(%[-\w.$]+) = alloca ", line)
            marked += [line] + ([f"call void @llvm.lifetime.start.p0(i64 -1, ptr {m.group(1)})"] if m else [])
        one = "\n".join([datalayout.group(0)] * bool(datalayout) + ["define i32 @main() {"] + marked + ["}", ""])
        for a, kind, where in lifetime_findings(one, through_cells=True):
            if kind == "read first" and not (a == "%retval" and result_unused(bodies, name, itself=True)):
                raise Refused(f"recursion: {a}, a local of {name}, which is called again before it returns, "
                              f"{WHY_LIFETIME[kind]} ({where.strip()[:80]})")


def inline_calls(text, clang_dir, listed=PURE_INPUTS):
    """--calls=inline: every call to a function the file defines is replaced by its body,
    by LLVM's inliner, where the function is not recursive. A call that ends the run
    (run_enders) becomes main's return, and what follows it in the block is dropped.
    Any other call that is noreturn (by the declaration of what it calls, or by the call's
    own attributes) is refused: clang has written `unreachable` after it and dropped what
    the program does next, and nothing says that the run ends there."""
    text = re.sub(r"^(attributes #\d+ = \{[^}]*?)\bnoinline\b ?", r"\1", text, flags=re.M)
    done = opt_keeping_ends(text, clang_dir, "-passes=cgscc(inline)", "-inline-threshold=100000000")
    if done.returncode != 0:
        raise Refused("opt (inline): " + done.stderr[:400])
    text = done.stdout
    check_lifetimes(text, clang_dir)
    enders = run_enders(text)
    never_back, groups = declared_noreturn(text), noreturn_groups(text)
    before, header, body, after = main_body(text)
    ret = re.match(r"^define (?:[\w()]+ )*?(i\d+|void) @main\(", header)
    if not ret:
        raise Refused("main returns neither an integer nor void")
    leave = "ret void" if ret.group(1) == "void" else f"ret {ret.group(1)} 0"
    out, skip, ended = [], False, 0
    for line in body:
        stripped = line.split(";")[0].strip()
        if re.match(r"^[-\w.$]+:", stripped):
            skip = False
        if skip:
            continue
        m = re.match(r"^(?:%[-\w.$]+ = )?(?:tail |notail |musttail )?call (.*?)@([-\w.$]+)\((.*)\)( #\d+)?$", stripped)
        if m and m.group(2) in enders:
            out.append("  " + leave)
            skip = True
            ended += 1
            continue
        if m and m.group(2) in never_back:
            raise Refused("call that does not return: " + not_an_ender(text, m.group(2), listed))
        if m and (m.group(4) or "").strip() in groups:
            raise Refused(f"call that does not return: the call to {m.group(2)} is marked noreturn, "
                          f"and {m.group(2)} is not a function known to end the process")
        if m and m.group(2).startswith("llvm.lifetime."):
            continue
        out.append(re.sub(r"\) #\d+$", ")", line) if m else line)
    return "\n".join(before + [header] + out + after) + "\n", ended


def calls_itself(text):
    """The functions beside main with a call to themselves in their own body."""
    return {name for name, lines in functions_of(text).items() if name != "main"
            and any(re.search(r"\bcall [^@]*@" + re.escape(name) + r"\(", l.split(";")[0]) for l in lines)}


def loop_recursion(text, clang_dir, overflow="wrap", back=False):
    """--recursion=loop, before the calls are inlined: a function that calls itself is given
    to LLVM's tail call elimination (after mem2reg, which it needs), and to nothing else.
    Where every such call is the last thing the function does, or is followed only by an
    operation LLVM can carry in an accumulator (n * fact(n - 1)), the function comes back
    a loop with no call to itself, and the inliner then puts it in main. A function that
    still calls itself afterwards is as it was for the rest: its call stays, and is refused.
    With back=True (--recursion-stack, which keeps those calls) it is given back as it was,
    and not with some of its calls made jumps.
    No other function is touched (each is optnone while the passes run), so a file with no
    such function converts as without the option. Functions that call each other are not
    looked at.

    With --signed-overflow=stop a function is left as it was where LLVM's loop carries an
    accumulator through an operation marked nsw: n + sum(n - 1) is then added up in the
    other order, the partial results are not the ones the program computes, and where one
    of them overflows says nothing of where the program does. (With wrapping arithmetic
    the order does not matter.)
    Returns (text, the functions made loops, the functions that still call themselves)."""
    before_ = calls_itself(text)
    if not before_:
        return text, [], []

    def passes(which):
        def mark(m):
            return m.group(0) if m.group(2) in which else m.group(1) + " noinline optnone" + m.group(3)
        marked = re.sub(r"^(define [^@]*@([-\w.$]+)\(.*\))((?: #\d+)? \{)$", mark, text, flags=re.M)
        done = opt_keeping_ends(marked, clang_dir, "-passes=function(mem2reg,tailcallelim)", overflow=overflow)
        if done.returncode != 0:
            raise Refused("opt (tailcallelim): " + done.stderr[:400])
        out = re.sub(r"^(attributes #\d+ = \{[^}]*?)\boptnone\b ?", r"\1", done.stdout, flags=re.M)
        return re.sub(r"\b(?:tail|notail) call\b", "call", out)

    out = passes(before_)
    if overflow == "stop":
        reordered = {name for name, lines in functions_of(out).items() if name in before_
                     and any("%accumulator" in l and "nsw" in l.split() for l in lines)}
        if reordered:
            out = passes(before_ - reordered) if before_ - reordered else text
    looped, still = before_ - calls_itself(out), before_ & calls_itself(out)
    if still and back:
        out = passes(looped) if looped else text
    return out, sorted(looped), sorted(still)


CALL_TO = re.compile(r"\bcall [^@]*@([-\w.$]+)\(")
VALUE = re.compile(r"%[-\w.$]+")
DEFINES = re.compile(r"^(%[-\w.$]+) = (\w+)")
# What computes a value from values and does nothing else. With nsw or nuw, and for a
# division, the operation is also where a run can end (--signed-overflow=stop; a division
# by zero): ends_a_run below.
VALUE_ONLY = {"add", "sub", "mul", "shl", "lshr", "ashr", "and", "or", "xor", "zext", "sext", "trunc",
              "icmp", "select", "phi", "udiv", "sdiv", "urem", "srem"}


def ends_a_run(ins):
    m = DEFINES.match(ins)
    return bool(m) and (m.group(2) in ("udiv", "sdiv", "urem", "srem")
                        or (m.group(2) in ("add", "sub", "mul", "shl") and bool(re.search(r" n[su]w ", ins))))


def may_trap(ins):
    """A division, but not one by a number above 0 that is written there. For some operands the
    run stops at it whether or not anything reads the value, and the analysis then says no
    more than PROVEN_TERMINATING_IF_DEFINED. So it may not go from the program: with it that
    condition would go."""
    m = DEFINES.match(ins)
    return bool(m) and m.group(2) in ("udiv", "sdiv", "urem", "srem") and not re.search(r", [1-9]\d*$", ins)


def may_have_no_value(ins):
    """A shift, but not one by a number of bits that is written there and less than the width,
    or what reads undef or poison. A run goes on after it, but a branch by such a value, or by
    one made of it, is undefined: the analysis then says no more than
    PROVEN_TERMINATING_IF_DEFINED, or the file is refused (--undef=refuse)."""
    m = DEFINES.match(ins)
    if m and m.group(2) in ("shl", "lshr", "ashr"):
        by = re.match(r"^\S+ = \w+ i(\d+) %[^,]+, (\d+)$", ins)
        return by is None or int(by.group(2)) >= int(by.group(1))
    return re.search(r"\b(undef|poison)\b", ins) is not None


def calls_of(text):
    """name -> the functions the module defines that its body calls by name."""
    bodies = functions_of(text)
    return {name: {c for l in lines for c in CALL_TO.findall(l.split(";")[0]) if c in bodies}
            for name, lines in bodies.items()}


def reached(graph, start):
    """What is reached from start by one edge or more."""
    seen, stack = set(), list(graph.get(start, ()))
    while stack:
        n = stack.pop()
        if n not in seen:
            seen.add(n)
            stack.extend(graph.get(n, ()))
    return seen


def only_called(text, name):
    """Every mention of @name is its definition or the callee of a call: its address goes
    nowhere, so the calls by name are all the calls there are."""
    at = re.escape(name)
    mentions = len(re.findall(r"@" + at + r"(?![-\w.$])", text))
    direct = len(re.findall(r"\bcall [^@\n]*@" + at + r"\(", text))
    defined = len(re.findall(r"^define [^@\n]*@" + at + r"\(", text, re.M))
    return defined == 1 and mentions == direct + defined


def function_lines(lines, name):
    """(the line of its define, the line of its closing brace) of @name, or None."""
    start = next((i for i, l in enumerate(lines)
                  if re.match(r"define [^@]*@" + re.escape(name) + r"\(", l)), None)
    if start is None:
        return None
    return start, next(i for i in range(start, len(lines)) if lines[i] == "}")


def mutual_pair(text, tried):
    """(kept, inlined) for two functions that call each other and are in no other cycle of
    calls, or None. Asked of the pair, by the call graph alone and never by a name: main
    reaches it; the two are the whole of their strongly connected component; neither calls
    itself (so the body of one, put once in the other, holds no call to what was inlined,
    and one inlining is all there is: no depth to choose); neither is main, takes a variable
    number of arguments, or has its address taken. Kept is the one of the two that is called
    from outside the pair where only one is, and otherwise the one defined first."""
    bodies, graph = functions_of(text), calls_of(text)
    if "main" not in graph:
        return None
    from_main = reached(graph, "main")
    lines = text.split("\n")
    for f in bodies:
        if f == "main" or f not in from_main or f in graph[f]:
            continue
        component = {g for g in reached(graph, f) if f in reached(graph, g)} | {f}
        if len(component) != 2 or "main" in component or frozenset(component) in tried:
            continue
        g = next(x for x in component if x != f)
        if g in graph[g] or not (only_called(text, f) and only_called(text, g)):
            continue
        if any("..." in lines[function_lines(lines, x)[0]] for x in (f, g)):
            continue
        outside = {x: any(x in graph[h] for h in bodies if h not in component) for x in (f, g)}
        first = next(x for x in bodies if x in component)
        kept = first if outside[f] == outside[g] else (f if outside[f] else g)
        return kept, (g if kept == f else f)
    return None


def merge_mutual(text, clang_dir):
    """--mutual-recursion=inline, before loop_recursion: of two functions that call each
    other (mutual_pair) one is put in place of every call to it, by LLVM's always-inline
    pass and by nothing else. The other then calls itself and no longer the first, which
    nothing calls any more and which is taken out of the module, so that --recursion-returns
    does not ask what it did with a result of the other. Inlining a call changes no run of
    the program, so nothing is said here that was not said before: what the kept function is
    then made of is for loop_recursion to decide, and where that leaves a call to itself the
    call is refused as it was. A pair this does not apply to, and one LLVM does not inline,
    is left as it was. Returns (text, [(kept, inlined)])."""
    made, tried = [], set()
    while True:
        pair = mutual_pair(text, tried)
        if pair is None:
            return text, made
        kept, gone = pair
        tried.add(frozenset(pair))
        marked = re.sub(r"^(attributes #\d+ = \{[^}]*?)\bnoinline\b ?", r"\1", text, flags=re.M)
        marked, n = re.subn(r"^(define [^@]*@" + re.escape(gone) + r"\(.*\))((?: #\d+)? \{)$",
                            r"\1 alwaysinline\2", marked, flags=re.M)
        if n != 1:
            continue
        done = opt_keeping_ends(marked, clang_dir, "-passes=always-inline")
        if done.returncode != 0:
            continue
        out = re.sub(r"^(attributes #\d+ = \{[^}]*?)\balwaysinline\b ?", r"\1", done.stdout, flags=re.M)
        graph = calls_of(out)
        if kept in graph and gone in graph and gone not in graph[kept] and gone not in graph[gone] \
                and kept in graph[kept]:
            text = out
            made.append((kept, gone))
            if len(re.findall(r"@" + re.escape(gone) + r"(?![-\w.$])", text)) == 1:      # its definition alone
                lines = text.split("\n")
                start, end = function_lines(lines, gone)
                text = "\n".join(lines[:start] + lines[end + 1:])


def returns_the_call(blocks, succ, label, call):
    """On every way from the call to a `ret`, what is returned is the result of the call
    itself, passed on by phis and by nothing else."""
    body, seen = dict(blocks), {}

    def walk(pred, block, same):
        key = (pred, block, same)
        if key not in seen:
            seen[key] = True            # the blocks after the call are in no cycle
            now = set(same)
            for ins in body[block]:
                m = re.match(r"^(%[-\w.$]+) = phi (.*)$", ins)
                if m:
                    for value, source in re.findall(r"\[ (\S+), %([-\w.$]+) \]", m.group(2)):
                        if source == pred and value in same:
                            now.add(m.group(1))
            last = body[block][-1]
            if last.startswith("ret "):
                seen[key] = last.split()[-1] in now
            else:
                seen[key] = bool(succ[block]) and all(walk(block, s, frozenset(now)) for s in succ[block])
        return seen[key]

    last = body[label][-1]
    if last.startswith("ret "):
        return last.split()[-1] == call
    return bool(succ[label]) and all(walk(label, s, frozenset([call])) for s in succ[label])


def calls_before_return(lines, name):
    """Of a function in SSA form (its body after mem2reg): [(result, block, exact, dropped,
    ending)] for its calls to itself, where after each of them the function does nothing
    but work out what it returns; None where that is not so of one of them. Asked of a call
    %c in block B:

      * the blocks reached from B are in no cycle and B is not one of them;
      * every instruction after the call, in B and in those blocks, makes a value of values
        (VALUE_ONLY) and is no division a run may stop at (may_trap), or is a br, a switch or
        a ret: no call, no store, no load.

    So whatever %c is, what follows is a finite walk to a ret, or to an operation that ends
    the run, and all that is seen of it outside is what the function returns.

    exact: every way to a ret returns %c unchanged (returns_the_call) and none of the
    instructions after the call can end a run. dropped: how many instructions after the
    call make a value; ending: how many of them can end a run (ends_a_run). chooses: there is
    a branch with a condition, or a switch, after the call."""
    blocks = [(l, merge_switch(i)) for l, i in blocks_of(lines)]
    if any(not i for _, i in blocks):
        return None
    succ = {l: successors(i) for l, i in blocks}
    cyclic = in_cycle(blocks)
    itself = re.compile(r"^(?:(%[-\w.$]+) = )?(?:tail |notail |musttail )?call [^@]*@" + re.escape(name) + r"\(")
    found = []
    for label, instructions in blocks:
        for i, ins in enumerate(instructions):
            m = itself.match(ins)
            if not m:
                continue
            call = m.group(1)
            if call is None:
                return None
            after = reached(succ, label)
            if label in after or after & cyclic or any(b not in succ for b in after):
                return None
            dropped, ending, chooses = 0, 0, False
            for later in instructions[i + 1:] + [x for l, b in blocks if l in after for x in b]:
                d = DEFINES.match(later)
                if d and d.group(2) in VALUE_ONLY and not may_trap(later):
                    dropped += 1
                    ending += ends_a_run(later)
                elif not re.match(r"^(br|switch|ret) ", later):
                    return None
                chooses = chooses or later.startswith(("br i1 ", "switch "))
            exact = ending == 0 and returns_the_call(blocks, succ, label, call)
            found.append((call, label, exact, dropped, ending, chooses))
    return found or None


def result_unused(bodies, name, itself=False):
    """No function but @name itself (itself=True: nor @name) uses what a call to @name
    returns."""
    call = re.compile(r"^(?:(%[-\w.$]+) = )?(?:tail |notail |musttail )?call [^@]*@" + re.escape(name) + r"\(")
    for other, lines in bodies.items():
        if other == name and not itself:
            continue
        for ins in lines:
            m = call.match(ins.split(";")[0].strip())
            if m and m.group(1) and sum(len(re.findall(re.escape(m.group(1)) + r"(?![-\w.$])", l.split(";")[0]))
                                       for l in lines) != 1:
                return False
    return True


def after_in_main(bodies, name):
    """In the module after mem2reg: [the instructions that can come after it in main] for each
    call to @name in main; None unless @name is called by itself and by main only, nothing
    calls main, and main does not go round after such a call: the blocks reached from it are
    in no cycle, and the block of the call is not one of them."""
    graph = {f: {c for l in lines for c in CALL_TO.findall(l.split(";")[0]) if c in bodies}
             for f, lines in bodies.items()}
    if "main" not in bodies or any("main" in called for called in graph.values()):
        return None
    if any(name in called for f, called in graph.items() if f not in (name, "main")):
        return None
    blocks = [(l, merge_switch(i)) for l, i in blocks_of(bodies["main"])]
    if any(not i for _, i in blocks):
        return None
    succ = {l: successors(i) for l, i in blocks}
    cyclic = in_cycle(blocks)
    call = re.compile(r"^(?:%[-\w.$]+ = )?(?:tail |notail |musttail )?call [^@]*@" + re.escape(name) + r"\(")
    found = []
    for label, instructions in blocks:
        for i, ins in enumerate(instructions):
            if not call.match(ins):
                continue
            after = reached(succ, label)
            if label in after or after & cyclic or any(b not in succ for b in after):
                return None
            found.append(instructions[i + 1:] + [x for l, b in blocks if l in after for x in b])
    return found


def ends_after(bodies, name, enders):
    """After each call to @name main comes to its end whatever the values are: it does not go
    round (after_in_main), and it calls no function the module defines but one of `enders`,
    which end the run (run_enders)."""
    after = after_in_main(bodies, name)
    return after is not None and not any(c in bodies and c not in enders
                                         for later in after for ins in later for c in CALL_TO.findall(ins))


def only_the_end(bodies, name, enders):
    """After each call to @name main does nothing but come to its end, and what the call
    returned decides at most which end that is: main does not go round (after_in_main), and
    each instruction makes a value of values, is a br, a switch or a ret, calls one of
    `enders`, or is the unreachable that stands after such a call. With another result main
    may take another way, so none of them is one that may only be met with some results: a
    division a run may stop at (may_trap), an unreachable of the program's own."""
    def allowed(ins, last):
        d, c = DEFINES.match(ins), CALL_TO.search(ins)
        if c:
            return c.group(1) in enders
        if d:
            return d.group(2) in VALUE_ONLY and not may_trap(ins)
        if ins == "unreachable":
            c = CALL_TO.search(last)
            return c is not None and c.group(1) in enders
        return re.match(r"^(br|switch|ret)\b", ins) is not None
    after = after_in_main(bodies, name)
    return after is not None and all(allowed(ins, last) for later in after for last, ins in zip([""] + later, later))


def return_the_call(text, name, calls):
    """The module with `ret` put right after each of the given calls of @name to itself
    (the function as clang wrote it, before mem2reg: no phi has to be changed), and what
    followed the call in its block dropped. None where the text is not as expected."""
    lines = text.split("\n")
    span = function_lines(lines, name)
    if span is None:
        return None
    start, end = span
    ret = re.match(r"^define (?:[\w()]+ )*?(i\d+) @", lines[start])
    if not ret:
        return None
    itself = re.compile(r"^\s*(%[-\w.$]+) = (?:tail |notail |musttail )?call [^@]*@" + re.escape(name) + r"\(")
    out, label, skip, cut, seen = [], "entry", False, set(), []
    for line in lines[start + 1:end]:
        m = re.match(r"^([-\w.$]+):", line)
        if m:
            label, skip = m.group(1), False
        if skip:
            continue
        out.append(line)
        m = itself.match(line)
        if m and m.group(1) in calls:
            out.append(f"  ret {ret.group(1)} {m.group(1)}")
            skip = True
            cut.add(label)
            seen.append(m.group(1))
    if sorted(seen) != sorted(calls):
        return None
    if any(" = phi " in l and re.search(r", %" + re.escape(b) + r" \]", l) for l in out for b in cut):
        return None
    return "\n".join(lines[:start + 1] + out + lines[end:])


def return_calls(text, clang_dir, name, mode):
    """--recursion-returns, for one function that loop_recursion left calling itself: where
    after every call to itself the function only works out what it returns
    (calls_before_return), each such call is made the last thing it does: `ret` of the
    call's result is put after it. LLVM's tail call elimination then has a call it takes.
    The function returns what its innermost call returned, and not what it worked out
    after: that is the same value, or a value nothing reads, or one that main only looks at
    to choose how it ends.

      forward  only where every call is exact: what is returned is the result of the call,
               passed on by phis, and nothing after the call can end a run. The function
               returns the value it returned before; nothing is asked of who calls it.
      slice    also where the value worked out after the call differs (n * fact(n - 1)).
               Then asked: no other function uses what a call to it returns (result_unused)
               and its address is taken nowhere, so the value is read by nothing. Or main
               alone calls it, and what it returns decides nothing but which of its ends
               main comes to (only_the_end): with another value main ends, too. And where
               an operation dropped after a call can end a run (an overflow under
               --signed-overflow=stop), the program has, after the innermost
               call returned, runs that end there and are no longer seen. Then asked as
               well: main alone calls the function, and after the call main ends whatever
               happens (ends_after). The dropped operations are all after the innermost
               call (a function with one of them makes no second call: there is no call
               after a call), each call's way back is a finite walk with no cycle, and what
               follows in main ends: so a run of the program is infinite exactly where the
               run of what is made here is, the calls going down without end, on the same
               instructions, none of which was dropped.

    A run may also stop because C leaves it undefined, and then the analysis is to say so. A
    division stays (may_trap). And where a branch goes with what follows the call, or main
    may take another way after it, no value in the module may be one that C does not define
    (may_have_no_value): the branch by it that the analysis has to see might be among those.

    Returns (text, (name, how, calls, dropped, ending, whether main reads the result of a
    slice)) or None where it does not apply."""
    if not only_called(text, name):
        return None
    done = subprocess.run([os.path.join(clang_dir, "opt"), "-S", "-passes=mem2reg", "-o", "-"],
                          input=text, capture_output=True, text=True)
    if done.returncode != 0:
        return None
    bodies = functions_of(done.stdout)
    if name not in bodies:
        return None
    calls = calls_before_return(bodies[name], name)
    if not calls:
        return None
    exact = all(c[2] for c in calls)
    ending = sum(c[4] for c in calls)
    read = not exact and not result_unused(bodies, name)
    if (read or any(c[5] for c in calls)) and any(may_have_no_value(ins) for lines in bodies.values() for ins in lines):
        return None
    if not exact:
        enders = run_enders(done.stdout)
        if mode != "slice" or read and not only_the_end(bodies, name, enders):
            return None
        if ending and not ends_after(bodies, name, enders):
            return None
    out = return_the_call(text, name, [c[0] for c in calls])
    if out is None:
        return None
    return out, (name, "forward" if exact else "slice", len(calls), sum(c[3] for c in calls), ending, read)


def loop_returns(text, clang_dir, overflow, mode, back=False):
    """loop_recursion, and with --recursion-returns=forward or slice once more for each
    function it left calling itself, after return_calls: the change is kept only where the
    function then comes back a loop with no call to itself (every call to itself was its
    last act); otherwise the function is as it was, and its call is refused as before.
    Returns (text, looped, still, what return_calls made)."""
    out, looped, still = loop_recursion(text, clang_dir, overflow, back)
    if mode == "keep" or not still:
        return out, looped, still, []
    current, made = text, []
    for name in still:
        tried = return_calls(current, clang_dir, name, mode)
        if tried is None:
            continue
        try:
            _, now, _ = loop_recursion(tried[0], clang_dir, overflow)
        except Refused:
            continue
        if name in now:
            current = tried[0]
            made.append(tried[1])
    if made:
        out, looped, still = loop_recursion(current, clang_dir, overflow, back)
    return out, looped, still, made


# --recursion-stack: the calls of a function that calls itself kept by the converted program.
# explicit: the memory of the frames has as many elements as a 32-bit index has values, so an
# index is never out of range, and the machine is full at the last of them.
# tabled: a table of rows for the frames, the calls that have returned and where each argument is
# in them; as many rows as the arguments have values are enough for every run: 2^32 of them, or
# for arguments of more bits, up to 64, 2^32 times as many, and a row then has two numbers.
STACK_BITS = 32
FRAME = "%rs.frame."          # the names of the arrays the frames are kept in (explicit)
TABLE = "%rs.table"           # the name of the table (tabled)
ROWS = "rs.rows"              # a call of this is the number of rows of the table it is given (ROWS.0, ROWS.1: of
                              # a table whose rows have two numbers, how many values each of them has)
NO_ROW = "rs.no.row"          # a call of this ends the run: the table has no row for it
PROCESS_ENDERS[NO_ROW] = ()
OWN_NAMES = re.compile(r"@(?:" + re.escape(ROWS) + r"(?:\.[01])?|" + re.escape(NO_ROW) + r"|cv\.ends\.[-\w.$]*)(?![-\w.$])")


def why_not_by_arguments(text, name, lines, most=STACK_BITS):
    """Why what @name does need not be decided by its arguments alone, or None where it is:
    integers for arguments, of `most` bits together at most, no memory but its own
    promoted locals, and no call but to itself and to functions that end the run. `lines` is
    its body after mem2reg. Two calls with the same arguments then do the same: the same
    calls in the same order, and the same value, the same end of the run, or no end."""
    header = next((l for l in text.split("\n") if re.match(r"define [^@]*@" + re.escape(name) + r"\(", l)), "")
    inside = header[header.index("("):header.rindex(")") + 1] if "(" in header else ""
    parameters = [q.split() for q in inside[1:-1].split(",") if q.strip()]
    if any(not q or not INT.match(q[0]) or not q[-1].startswith("%") for q in parameters):
        return "an argument that is not an integer"
    if sum(int(q[0][1:]) for q in parameters) > most:
        return f"arguments of more than {most} bits"
    enders = run_enders(text)
    for line in lines:
        ins = line.split(";")[0].strip()
        if re.search(r"\b(?:undef|poison)\b", ins) and not (ins.startswith("ret ") and result_unused(functions_of(text), name, True)):
            return "a value that is not one: " + ins[:60]
        if re.search(r"(?:^| = )(?:load|store|alloca|atomicrmw|cmpxchg|fence|invoke|freeze|va_arg)\b", ins) or "@" in \
                re.sub(r"\bcall [^@]*@[-\w.$]+\(", "", ins):
            return "memory that is not a local of its own: " + ins[:60]
        m = CALL_TO.search(ins)
        if m and m.group(1) != name and m.group(1) not in enders:
            return "a call to " + m.group(1)
        if " call " in " " + ins and not m:
            return "a call that is not by name"
    return None


class Pieces:
    """A function that calls itself, taken apart for a machine that keeps its calls itself.
      before, header, after   the module's lines round the function's body
      result, parameters      what it returns; [(type, name)]
      slots                   {slot: type}: a cell for each value that another block reads, and
                              one for each argument (own_cell)
      order, code             the labels; {label: instructions}. A block that ends in call i has
                              what comes before the call, `rs.back.i` what comes after
      calls                   {i: (label, value or None, [(type, operand)])}
      needed                  {i: the slots read after call i before they are written}"""


QUOTED = re.compile(r'[%@]"(?!reg2mem alloca point")')     # a name LLVM writes in quotes: not only letters, digits, - . _ $


def own_cell(parameter):
    return "%rs.a." + parameter[1:]


def take_apart(text, clang_dir, name, most=STACK_BITS):
    """(Pieces, None) for one function that calls itself, or (None, why not): SSA form, each
    call to itself in a block of its own, then LLVM's reg2mem, which gives every value that
    another block reads a cell (a phi too), so that a block needs nothing but the cells."""
    done = subprocess.run([os.path.join(clang_dir, "opt"), "-S", "-passes=mem2reg", "-o", "-"],
                          input=text, capture_output=True, text=True)
    if done.returncode != 0:
        raise Refused("opt (mem2reg, for the stack): " + done.stderr[:400])
    body = functions_of(done.stdout).get(name)
    if body is None or not only_called(text, name):
        return None, "its address is taken"
    why = why_not_by_arguments(done.stdout, name, body, most)
    if why:
        return None, why
    lines = done.stdout.split("\n")
    start, end = function_lines(lines, name)
    # a result that is not written is one nobody reads (why_not_by_arguments): any value will do
    lines[start:end] = [re.sub(r"^(\s*ret i\d+) undef$", r"\1 0", l) for l in lines[start:end]]
    itself = re.compile(r"^\s*(?:(%[-\w.$]+) = )?(?:tail |notail |musttail )?call ([^@]*)@" + re.escape(name) + r"\((.*)\)")
    out, serial, label, moved = [], 0, "entry", {}
    for line in lines[start + 1:end]:
        m = re.match(r"^([-\w.$]+):", line)
        if m:
            label = m.group(1)
        if itself.match(line):
            serial += 1
            out += [f"  br label %rs.call.{serial}", f"rs.call.{serial}:", line, f"  br label %rs.after.{serial}",
                    f"rs.after.{serial}:"]
            moved[label] = f"rs.after.{serial}"
        else:
            out.append(line)
    # a phi names the block an edge comes from: now the last piece of it
    out = [re.sub(r", %([-\w.$]+) \]", lambda m: f", %{moved.get(m.group(1), m.group(1))} ]", l)
           if re.match(r"^\s*%[-\w.$]+ = phi ", l) else l for l in out]
    split = "\n".join(lines[:start + 1] + out + lines[end:])
    split = re.sub(r"^(define [^@]*@([-\w.$]+)\(.*\))((?: #\d+)? \{)$",
                   lambda m: m.group(0) if m.group(2) == name else m.group(1) + " noinline optnone" + m.group(3),
                   split, flags=re.M)
    done = subprocess.run([os.path.join(clang_dir, "opt"), "-S", "-passes=reg2mem", "-o", "-"],
                          input=split, capture_output=True, text=True)
    if done.returncode != 0:
        raise Refused("opt (reg2mem, for the stack): " + done.stderr[:400])
    lines = done.stdout.split("\n")
    start, end = function_lines(lines, name)
    header = lines[start]
    found = Pieces()
    found.before, found.header, found.after = lines[:start], header, lines[end:]
    returned = re.match(r"^define (?:[\w()]+ )*?(i\d+|void) @", header)
    if not returned:
        return None, "it returns neither an integer nor nothing"
    found.result = returned.group(1)
    found.parameters = [(q.split()[0], q.split()[-1]) for q in
                        header[header.index("(") + 1:header.rindex(")")].split(",") if q.strip()]
    found.slots, blocks = {}, []
    for label, instructions in [(l, merge_switch(i)) for l, i in blocks_of(lines[start + 1:end])]:
        kept = []
        for ins in instructions:
            m = re.match(r"^(%[-\w.$]+) = alloca (i\d+), align \d+$", ins)
            if m:
                found.slots[m.group(1)] = m.group(2)
            elif " = alloca " in ins and '%"reg2mem alloca point"' not in ins or QUOTED.search(ins):
                return None, "a value that is not an integer, or of a name that is not followed: " + ins[:60]
            elif '%"reg2mem alloca point"' not in ins:
                kept.append(ins)
        blocks.append((label, kept))
    # an argument has a cell too, read at the start of each block that needs it
    fresh = 0
    for k, (label, instructions) in enumerate(blocks):
        for type_, parameter in found.parameters:
            use = re.compile(re.escape(parameter) + r"(?![-\w.$])")
            if any(use.search(ins) for ins in instructions):
                fresh += 1
                instructions = [f"%rs.p{fresh} = load {type_}, ptr {own_cell(parameter)}"] + \
                               [use.sub(f"%rs.p{fresh}", ins) for ins in instructions]
        blocks[k] = (label, instructions)
    for type_, parameter in found.parameters:
        found.slots[own_cell(parameter)] = type_
    # where each call goes on, and the cells read there before they are written
    LOAD, STORE = re.compile(r" = load i\d+, ptr (%[-\w.$]+)"), re.compile(r"^store i\d+ \S+, ptr (%[-\w.$]+)")
    found.order, found.code, found.calls = [label for label, _ in blocks], {}, {}
    for label, instructions in blocks:
        at = next((i for i, ins in enumerate(instructions) if itself.match(ins)), None)
        if at is None:
            found.code[label] = instructions
            continue
        m = itself.match(instructions[at])
        number = int(label.rsplit(".", 1)[1])
        before = {d.group(1) for ins in instructions[:at] for d in [DEFINES.match(ins)] if d}
        if any(v in before for ins in instructions[at + 1:] for v in VALUE.findall(ins)):
            raise Refused(f"the stack: a value of {label} is needed after the call and is in no cell")
        found.code[label] = instructions[:at]
        found.code[f"rs.back.{number}"] = instructions[at + 1:]
        given = [q.split() for q in m.group(3).split(",") if q.strip()]
        if [q[0] for q in given] != [type_ for type_, _ in found.parameters]:
            return None, "a call to itself with other arguments than it has: " + instructions[at][:60]
        found.calls[number] = (label, m.group(1), [(q[0], q[-1]) for q in given])
    succ = {label: successors(instructions) for label, instructions in found.code.items() if instructions
            and re.match(r"^(br|switch) ", instructions[-1])}
    live = {label: set() for label in found.code}
    changed = True
    while changed:
        changed = False
        for label, instructions in found.code.items():
            now = set().union(*(live[s] for s in succ.get(label, ())))
            if label.startswith("rs.call."):
                now |= live["rs.back." + label.rsplit(".", 1)[1]]
            for ins in reversed(instructions):
                stored, loaded = STORE.match(ins), LOAD.search(ins)
                if stored:
                    now.discard(stored.group(1))
                if loaded:
                    now.add(loaded.group(1))
            if now != live[label]:
                live[label], changed = now, True
    found.needed = {number: sorted(live[f"rs.back.{number}"]) for number in found.calls}
    return found, None


def put_together(found, made, clang_dir):
    """The module with the lines `made` for the body of the function that was taken apart."""
    text = "\n".join(found.before + [found.header] + made + found.after)
    text = re.sub(r"^(define .*) noinline optnone((?: #\d+)? \{)$", r"\1\2", text, flags=re.M)
    text = re.sub(r"^(attributes #\d+ = \{[^}]*?)\boptnone\b ?", r"\1", text, flags=re.M)
    done = subprocess.run([os.path.join(clang_dir, "opt"), "-S", "-passes=verify", "-o", "-"],
                          input=text, capture_output=True, text=True)
    if done.returncode != 0:
        raise Refused("opt (verify, the stack): " + done.stderr[:400])
    return done.stdout


def body_of(found):
    """The lines of the blocks as they were (rows 1 and 5 of both machines), but for the calls:
    (label, lines) with the line `ret` made a store into %rs.value and a branch to rs.return,
    and for a block that ends in call i (label, lines, i)."""
    for label in found.order:
        number = next((i for i, (at, _, _) in found.calls.items() if at == label), None)
        lines = []
        for ins in found.code[label]:
            m = re.match(r"^ret (?:(i\d+) (\S+)|void)$", ins)
            if m and m.group(1):
                lines.append(f"  store {m.group(1)} {m.group(2)}, ptr %rs.value")
            lines.append("  br label %rs.return" if m else "  " + ins)
        yield label, lines, number


def explicit_stack(text, clang_dir, name, bits=STACK_BITS):
    """--recursion-stack=explicit, for one function that still calls itself: the function made
    one loop that keeps its calls on a stack of its own, and nothing left out. The state is
    where the function is (the block), its arguments and the values it still needs, what the
    last call returned, the number of frames sp, and the frames: of each call that has not
    come back, where it goes on (the number of the call) and the values needed there.

      1. an instruction that is no call to itself and no `ret`: as it was;
      2. a call i with arguments a: the frame (i, the values live after it) is written at sp,
         sp is one more, the arguments are a, and the function starts again;
      3. `ret v` with sp > 0: sp is one less, the frame there is read, the call i it names
         has the result v, and the function goes on after call i;
      4. `ret v` with sp = 0: the function returns v;
      5. what ends a run (an overflow under --signed-overflow=stop, abort) ends it, whatever
         sp is: those instructions are left as they are;
      6. a call where the frames are full: a loop with nothing in it. Asked first
         (why_not_by_arguments): what the function does is decided by its arguments, and they
         have no more than 2^STACK_BITS values. Then 2^STACK_BITS + 1 calls are inside one
         another, two of them have the same arguments, and the program does not come back
         from them either.

    So a run of the result is infinite exactly where that of the function is, and returns the
    same value where it is not. `bits` is for the tests alone, which run the result.
    Returns (text, None) or (None, why it does not apply)."""
    if bits not in (8, 16, 32):
        raise ValueError("a stack of 8, 16 or 32 bits")
    found, why = take_apart(text, clang_dir, name)
    if why:
        return None, why
    slots, result, size, sp = found.slots, found.result, 1 << bits, f"i{bits}"
    # the frames: an array for each value a frame has, by type, and one for the number of the call
    arrays, places = {}, {}
    for number, needed in found.needed.items():
        count = {}
        for slot in needed:
            k = count[slots[slot]] = count.get(slots[slot], 0) + 1
            places[(number, slot)] = f"{FRAME}{slots[slot]}.{k}"
            arrays[f"{FRAME}{slots[slot]}.{k}"] = slots[slot]
    if len(found.calls) > 1:
        arrays[FRAME + "call"] = "i8" if len(found.calls) < 256 else "i32"

    def element(array, index, tag):
        return f"  %rs.at.{tag} = getelementptr inbounds [{size} x {arrays[array]}], ptr {array}, i64 0, i64 {index}"

    made = ["rs.start:"]
    made += [f"  {slot} = alloca {type_}, align 4" for slot, type_ in slots.items()]
    made += [f"  %rs.sp = alloca {sp}, align 4"] + ([f"  %rs.value = alloca {result}, align 4"] if result != "void" else [])
    made += [f"  {array} = alloca [{size} x {type_}], align 4" for array, type_ in arrays.items()]
    made += [f"  store {sp} 0, ptr %rs.sp"]
    made += [f"  store {type_} {parameter}, ptr {own_cell(parameter)}" for type_, parameter in found.parameters]
    made += [f"  br label %{found.order[0]}"]
    tag = 0
    for label, lines, number in body_of(found):
        made += [f"{label}:"] + lines
        if number is None:
            continue
        _, value, given = found.calls[number]
        made += [f"  %rs.sp.{number} = load {sp}, ptr %rs.sp",
                 f"  %rs.full.{number} = icmp eq {sp} %rs.sp.{number}, -1",
                 f"  br i1 %rs.full.{number}, label %rs.full, label %rs.push.{number}",
                 f"rs.push.{number}:",
                 f"  %rs.ix.{number} = zext {sp} %rs.sp.{number} to i64"]
        for slot in found.needed[number]:
            tag += 1
            made += [f"  %rs.save.{tag} = load {slots[slot]}, ptr {slot}",
                     element(places[(number, slot)], f"%rs.ix.{number}", tag),
                     f"  store {slots[slot]} %rs.save.{tag}, ptr %rs.at.{tag}"]
        if FRAME + "call" in arrays:
            tag += 1
            made += [element(FRAME + "call", f"%rs.ix.{number}", tag),
                     f"  store {arrays[FRAME + 'call']} {number}, ptr %rs.at.{tag}"]
        made += [f"  %rs.more.{number} = add {sp} %rs.sp.{number}, 1", f"  store {sp} %rs.more.{number}, ptr %rs.sp"]
        made += [f"  store {type_} {token}, ptr {own_cell(parameter)}"
                 for (type_, token), (_, parameter) in zip(given, found.parameters)]
        made += [f"  br label %{found.order[0]}", f"rs.back.{number}:"]
        for slot in found.needed[number]:
            tag += 1
            made += [element(places[(number, slot)], "%rs.under", tag),
                     f"  %rs.saved.{tag} = load {slots[slot]}, ptr %rs.at.{tag}",
                     f"  store {slots[slot]} %rs.saved.{tag}, ptr {slot}"]
        if value:
            made += [f"  {value} = load {result}, ptr %rs.value"]
        made += ["  " + ins for ins in found.code[f"rs.back.{number}"]]
    first, *others = sorted(found.calls)
    made += ["rs.return:", f"  %rs.sp.r = load {sp}, ptr %rs.sp", f"  %rs.empty = icmp eq {sp} %rs.sp.r, 0",
             "  br i1 %rs.empty, label %rs.done, label %rs.pop",
             "rs.pop:", f"  %rs.less = sub {sp} %rs.sp.r, 1", f"  store {sp} %rs.less, ptr %rs.sp",
             f"  %rs.under = zext {sp} %rs.less to i64"]
    if others:
        type_ = arrays[FRAME + "call"]
        made += [element(FRAME + "call", "%rs.under", "call"),
                 f"  %rs.which = load {type_}, ptr %rs.at.call",
                 f"  switch {type_} %rs.which, label %rs.back.{first} [ "
                 + " ".join(f"{type_} {number}, label %rs.back.{number}" for number in others) + " ]"]
    else:
        made += [f"  br label %rs.back.{first}"]
    made += ["rs.full:", "  br label %rs.full", "rs.done:"]
    made += ["  ret void"] if result == "void" else [f"  %rs.result = load {result}, ptr %rs.value",
                                                    f"  ret {result} %rs.result"]
    return put_together(found, made, clang_dir), None


def tabled_stack(text, clang_dir, name, bits=STACK_BITS):
    """--recursion-stack=tabled, for one function that still calls itself: as explicit_stack,
    one loop that keeps the calls that have not come back, each with where it goes on and the
    values needed there; and beside them the calls that have come back, with what they returned.
    Asked, as there: what the function does is decided by its arguments (why_not_by_arguments).

    The state is pc (0: a call starts; i: call i has come back), s (the calls waiting are
    0..s-1, the one running is s), a (its arguments, as one number), n (the calls that have
    returned are 0..n-1), and a table of rows t, which holds anything at first:

      t.returned[r(a)]  where the call with arguments a is among those that have returned
      t.key[k], t.value[k]       the arguments and the value of the k-th that returned
      t.running[r(a)]   where the call with arguments a is among those that have not
      t.argument[j], t.call[j], t.local[j]..   call j: its arguments, the number of the call it
                     waits for, the values it needs after it

    What t holds at first is never taken for anything: a row k of t.returned is believed only
    where k < n and t.key[k] is a itself, one of t.running only where it is at most s and
    t.argument there is a itself; rows 0..n-1 and 0..s were written by this run.

    r(a), the row of the arguments a, is another one for every a. Of several arguments it is a.
    Of one argument, of w bits, it is (a << 1) xor (a >> w-1), the sign shifted in: 0, -1, 1,
    -2, 2 have the rows 0 to 4 (the lowest bit of the row is the sign, and the others are then
    those of a or of its complement). What is said below asks no more of r than that. A table
    of few rows then has one for each small number of either sign, and small tables are where
    the analysis looks for a run without an end; -1 as it is would be the last row of 2^w.
    (Several arguments are left as they were: with such a row for each of the two, of three
    tasks that were tried one lost its answer, and one got one.)

      0. the function is called with x: s = 0, n = 0, a = x, t.argument[0] = x, t.running[r(x)] = 0;
      1. an instruction that is no call to itself and no `ret`: as it was;
      2. call i with arguments b,
         a. where b is among the calls that have returned: has the value kept there, and the
            function goes on after call i;
         b. where b is among the calls that have not (itself, or one it is inside of): b is
            started again, nothing is written and nobody is made to wait for it;
         c. otherwise: call s waits for its call i, with the values needed after it, and
            call s + 1 is b;
      3. `ret v` with s > 0: a is among those that have returned, with v; call s - 1 is the one
         running, and goes on after the call it waited for, with v for its result;
      4. `ret v` with s = 0: the function returns v;
      5. what ends a run ends it: those instructions are left as they are;
      6. where t has no row for what 0, 2 or 3 would write: the run ends (NO_ROW).

    Why this says of the function what is so, both ways:
      * 2a: the call was made before with the same arguments, and returned. Made again it does
        the same: it returns, with the same value.
      * 2b: b starts again inside of b, on the same arguments, so the function never returns
        from it, and neither does the machine: started again, b finds each call it made before
        the one it was waiting for among those that have returned, comes to the same call, and
        so on down to this one, which starts b again, with nothing written on the way.
      * 6: a call that is made to wait or that returns is one the table does not have, so with
        a row for every value of the arguments there is always one left.
        With fewer rows the run may end early, and up to there it is the same. So where every
        number of rows is looked at, as the analysis does (the number is that of a memory given
        to the program): if all runs end for every number of rows they end for one for every
        value, and the function returns; and a run that does not end, for any number of rows, is
        one of the function that does not. Nothing is cut off at a depth.

    Arguments of more than STACK_BITS bits, up to twice as many: a, n, s and what t says of rows
    are numbers of 64 bits, and the row r of t is t[r >> STACK_BITS][r mod 2^STACK_BITS], a
    memory with two dimensions of rows. No index has 2^64 values, and two of them have.

    `bits` is for the tests alone, which run the result.
    Returns (text, None) or (None, why it does not apply)."""
    found, why = take_apart(text, clang_dir, name, 2 * bits)
    if why:
        return None, why
    slots, result = found.slots, found.result
    own = {own_cell(parameter) for _, parameter in found.parameters}
    needed = {number: [slot for slot in cells if slot not in own] for number, cells in found.needed.items()}
    parts = 1 if sum(int(type_[1:]) for type_, _ in found.parameters) <= bits else 2     # of the number of a row
    count = "i32" if parts == 1 else "i64"      # a, n, s and what the table says of rows
    widest = max([int(count[1:])] + [int(slots[slot][1:]) for cells in needed.values() for slot in cells]
                 + ([int(result[1:])] if result != "void" else []))
    if widest > 64:
        return None, f"a value of {widest} bits"
    if len(found.calls) > 127:
        return None, f"{len(found.calls)} calls to itself"
    word = "i32" if widest == 32 else "i64"
    RETURNED, KEY, VALUE_, RUNNING, ARGUMENT, CALL, LOCAL = range(7)
    columns = LOCAL + max(len(cells) for cells in needed.values())
    row_type = f"[{1 << bits} x " * parts + f"[{columns} x {word}]" + "]" * parts
    made, tag = [], 0

    def new():
        nonlocal tag
        tag += 1
        return f"%rs.t{tag}"

    def line(*lines):
        made.extend("  " + l for l in lines)

    def value(expression):
        name_ = new()
        line(f"{name_} = {expression}")
        return name_

    def cast(token, from_, to):
        if from_ == to:
            return token
        return value(f"{'zext' if int(from_[1:]) < int(to[1:]) else 'trunc'} {from_} {token} to {to}")

    def numbers(row):
        """The number of a row, or the two parts of it."""
        if parts == 1 or row == "0":
            return [row] * parts
        return [value(f"lshr i64 {row}, {bits}"), value(f"and i64 {row}, {(1 << bits) - 1}")]

    def place(row, column):
        inbounds = "inbounds " if parts == 1 else ""        # LLVM's number of bytes for the whole of it is more than 2^64
        return value(f"getelementptr {inbounds}{row_type}, ptr {TABLE}, i64 0, "
                     + "".join(f"i64 {k}, " for k in numbers(row)) + f"i64 {column}")

    def read(row, column, type_=count):
        return cast(value(f"load {word}, ptr {place(row, column)}, align 4"), word, type_)

    def write(row, column, token, type_=count):
        token = cast(token, type_, word)
        line(f"store {word} {token}, ptr {place(row, column)}, align 4")

    def cell(which, type_=count):
        return value(f"load {type_}, ptr %rs.{which}")

    def keep(which, token, type_=count):
        line(f"store {type_} {token}, ptr %rs.{which}")

    def has_row(*rows):
        """i1: every one of these rows is one of the table's."""
        tests = [value(f"icmp ult i64 {k}, {limit}") for row in rows for k, limit in zip(numbers(row), limits)]
        for other in tests[1:]:
            tests[0] = value(f"and i1 {tests[0]}, {other}")
        return tests[0]

    def pack(tokens):
        """The arguments as one number: side by side, the first in the low bits."""
        total, shift = None, 0
        for (type_, _), token in zip(found.parameters, tokens):
            wide = cast(token, type_, count)
            if shift:
                wide = value(f"shl {count} {wide}, {shift}")
            total = wide if total is None else value(f"or {count} {total}, {wide}")
            shift += int(type_[1:])
        return total if total is not None else "0"

    def row_of(a):
        """r(a), as i64."""
        if len(found.parameters) == 1 and found.parameters[0][0] != "i1":
            type_ = found.parameters[0][0]
            v = cast(a, count, type_)
            twice, sign = value(f"shl {type_} {v}, 1"), value(f"ashr {type_} {v}, {int(type_[1:]) - 1}")
            a = cast(value(f"xor {type_} {twice}, {sign}"), type_, count)
        return cast(a, count, "i64")

    def among(row, column, limit, below, key_column, key):
        """(i1: t[row][column] is the row of `key` among those up to limit, that row, or row 0
        where it is not): the row it names is one of them, and has the key itself."""
        k = read(row, column)
        near = value(f"icmp {below} {count} {k}, {limit}")
        wide = cast(k, count, "i64")
        inside = value(f"and i1 {near}, {has_row(wide)}")
        chosen = value(f"select i1 {inside}, i64 {wide}, i64 0")
        same = value(f"icmp eq {count} {read(chosen, key_column)}, {key}")
        return value(f"and i1 {inside}, {same}"), chosen

    made.append("rs.start:")
    line(*(f"{slot} = alloca {type_}, align 4" for slot, type_ in slots.items()))
    line(*(f"%rs.{which} = alloca {type_}, align 4" for which, type_ in
           [("pc", "i8"), ("s", count), ("a", count), ("n", count)] + ([("value", result)] if result != "void" else [])))
    asked = [ROWS] if parts == 1 else [f"{ROWS}.{d}" for d in range(parts)]     # and the names of the answers
    limits = ["%" + which for which in asked]
    line(f"{TABLE} = alloca {row_type}, align 4", *(f"%{which} = call i64 @{which}(ptr {TABLE})" for which in asked))
    a = pack([parameter for _, parameter in found.parameters])
    row = row_of(a)
    line(f"br i1 {has_row(row)}, label %rs.first, label %rs.none")
    made.append("rs.first:")
    write(row, RUNNING, "0")
    write("0", ARGUMENT, a)
    for which, token, type_ in (("pc", "0", "i8"), ("s", "0", count), ("a", a, count), ("n", "0", count)):
        keep(which, token, type_)
    line("br label %rs.head")
    # the one place every call comes by, to start or to go on
    made.append("rs.head:")
    a, shift = cell("a"), 0
    for type_, parameter in found.parameters:
        token = value(f"lshr {count} {a}, {shift}") if shift else a
        line(f"store {type_} {cast(token, count, type_)}, ptr {own_cell(parameter)}")
        shift += int(type_[1:])
    pc = cell("pc", "i8")
    line(f"br i1 {value(f'icmp eq i8 {pc}, 0')}, label %{found.order[0]}, label %rs.resume")
    made.append("rs.resume:")
    mine = cast(cell("s"), count, "i64")
    last = cast(value(f"sub {count} {cell('n')}, 1"), count, "i64")
    line(f"br i1 {has_row(mine, last)}, label %rs.again, label %rs.none")
    made.append("rs.again:")
    if result != "void":
        line(f"store {result} {read(last, VALUE_, result)}, ptr %rs.value")
    first, *others = sorted(found.calls)
    line(f"switch i8 {pc}, label %rs.back.{first} [ " + " ".join(f"i8 {i}, label %rs.back.{i}" for i in others) + " ]")
    for label, lines, number in body_of(found):
        made += [f"{label}:"] + lines
        if number is None:
            continue
        _, given_name, given = found.calls[number]
        b = pack([token for _, token in given])
        row = row_of(b)
        line(f"br i1 {has_row(row)}, label %rs.look.{number}, label %rs.none")
        made.append(f"rs.look.{number}:")
        known, k = among(row, RETURNED, cell("n"), "ult", KEY, b)
        if result != "void":
            line(f"store {result} {read(k, VALUE_, result)}, ptr %rs.value")
        line(f"br i1 {known}, label %rs.on.{number}, label %rs.enter.{number}")
        made.append(f"rs.enter.{number}:")
        s = cell("s")
        inside, _ = among(row, RUNNING, s, "ule", ARGUMENT, b)
        keep("pc", "0", "i8")
        keep("a", b)
        line(f"br i1 {inside}, label %rs.head, label %rs.wait.{number}")
        made.append(f"rs.wait.{number}:")
        more = value(f"add {count} {s}, 1")
        above, mine = cast(more, count, "i64"), cast(s, count, "i64")
        line(f"br i1 {has_row(above, mine)}, label %rs.push.{number}, label %rs.none")
        made.append(f"rs.push.{number}:")
        write(mine, CALL, str(number), "i32")
        for k, slot in enumerate(needed[number]):
            write(mine, LOCAL + k, value(f"load {slots[slot]}, ptr {slot}"), slots[slot])
        write(row, RUNNING, more)
        write(above, ARGUMENT, b)
        keep("s", more)
        line("br label %rs.head")
        made.append(f"rs.back.{number}:")
        for k, slot in enumerate(needed[number]):
            line(f"store {slots[slot]} {read(cast(cell('s'), count, 'i64'), LOCAL + k, slots[slot])}, ptr {slot}")
        line(f"br label %rs.on.{number}")
        made.append(f"rs.on.{number}:")
        if given_name:
            line(f"{given_name} = load {result}, ptr %rs.value")
        line(*found.code[f"rs.back.{number}"])
    made.append("rs.return:")
    s = cell("s")
    line(f"br i1 {value(f'icmp eq {count} {s}, 0')}, label %rs.done, label %rs.record")
    made.append("rs.record:")
    a, n, less = cell("a"), cell("n"), value(f"sub {count} {s}, 1")
    row, last, under = row_of(a), cast(n, count, "i64"), cast(less, count, "i64")
    left = value(f"icmp ne {count} {n}, -1")
    line(f"br i1 {value(f'and i1 {left}, {has_row(row, last, under)}')}, label %rs.pop, label %rs.none")
    made.append("rs.pop:")
    write(row, RETURNED, n)
    write(last, KEY, a)
    if result != "void":
        write(last, VALUE_, cell("value", result), result)
    keep("n", value(f"add {count} {n}, 1"))
    keep("a", read(under, ARGUMENT))
    keep("pc", read(under, CALL, "i8"), "i8")
    keep("s", less)
    line("br label %rs.head")
    made += ["rs.none:", f"  call void @{NO_ROW}()", "  unreachable", "rs.done:"]
    line(*(["ret void"] if result == "void" else [f"%rs.result = load {result}, ptr %rs.value",
                                                 f"ret {result} %rs.result"]))
    for declared in (*(f"declare i64 @{which}(ptr)" for which in asked), f"declare void @{NO_ROW}() noreturn"):
        if declared.split("(")[0] not in "\n".join(found.after):
            found.after = found.after + [declared]
    return put_together(found, made, clang_dir), None


def typed_cells(text):
    """--cells=typed, on the module after mem2reg: `alloca i8, iW K` in main() (what
    `int *p = alloca(sizeof(int))` is to clang: K bytes with no type) becomes `alloca iN`,
    a local, where N = 8 K and main only ever loads an iN from the pointer and stores an
    iN to it: every access is then to the whole cell at its own type, and the bytes are
    one integer. Not touched: a cell whose pointer goes anywhere else (an offset, a phi,
    a call, a comparison, a store of the pointer itself), one read at two types, one of
    a size that is no integer's, and an alloca in a cycle, which is a new cell at each
    pass. An alloca outside every cycle is passed once at most, and is moved to entry.
    As any other local, the cell starts as a parameter: read before it is written, it
    holds any value. Returns (text, the cells made locals)."""
    before, header, body, after = main_body(text)
    blocks = [(l, merge_switch(i)) for l, i in blocks_of(body)]
    cyclic = in_cycle(blocks)
    cells = {}                      # pointer -> [bytes, type or None, good]
    moved = []                      # those not in entry
    for i, (label, instructions) in enumerate(blocks):
        for ins in instructions:
            m = re.match(r"^(%[-\w.$]+) = alloca i8, i\d+ (\d+)(?:, align \d+)?$", ins)
            if m and label not in cyclic and int(m.group(2)) in (1, 2, 4, 8):
                cells[m.group(1)] = [int(m.group(2)), None, True]
                if i:
                    moved.append(m.group(1))
    if not cells:
        return text, 0
    NAME = re.compile(r"%[-\w.$]+")
    for label, instructions in blocks:
        for ins in instructions:
            used = [n for n in NAME.findall(ins) if n in cells]
            if not used or re.match(r"^%[-\w.$]+ = alloca i8, ", ins):
                continue
            m = (re.match(r"^%[-\w.$]+ = load (i\d+), ptr (%[-\w.$]+)(?:, align \d+)?$", ins)
                 or re.match(r"^store (i\d+) \S+, ptr (%[-\w.$]+)(?:, align \d+)?$", ins))
            if m and len(used) == 1 and used[0] == m.group(2):
                cell = cells[used[0]]
                if int(m.group(1)[1:]) != 8 * cell[0] or cell[1] not in (None, m.group(1)):
                    cell[2] = False
                cell[1] = m.group(1)
            else:
                for n in used:
                    cells[n][2] = False
    good = {n: c[1] for n, c in cells.items() if c[2] and c[1]}
    if not good:
        return text, 0
    # A value with a number for a name cannot be defined before the numbers under it:
    # a cell that moves to entry gets a name.
    names = {n: f"%nd.cell.{n[1:]}" for n in moved if n in good and n[1:].isdigit()}
    if names:
        swap = lambda ins: re.sub(r"%[-\w.$]+", lambda m: names.get(m.group(0), m.group(0)), ins)
        blocks = [(label, [swap(ins) for ins in instructions]) for label, instructions in blocks]
        good = {names.get(n, n): t for n, t in good.items()}
    params, allocas, stores = [], [], []
    for k, (n, type_) in enumerate(good.items()):
        allocas.append(f"{n} = alloca {type_}, align {int(type_[1:]) // 8}")
        params.append(f"{type_} %nd.bytes{k}")
        stores.append(f"store {type_} %nd.bytes{k}, ptr {n}, align {int(type_[1:]) // 8}")
    lines = []
    for i, (label, instructions) in enumerate(blocks):
        lines.append(f"{label}:")
        kept = [ins for ins in instructions if ins.split(" = ")[0] not in good or " = alloca " not in ins]
        if i == 0:
            k = 0
            while k < len(kept) and " = alloca " in kept[k]:
                k += 1
            kept = allocas + kept[:k] + stores + kept[k:]
        lines += ["  " + ins for ins in kept]
    m = re.search(r"@main\(([^)]*)\)", header)
    header = header[:m.start()] + "@main(" + ", ".join(([m.group(1)] if m.group(1) else []) + params) + ")" \
        + header[m.end():]
    return "\n".join(before + [header] + lines + after), len(good)


def offset_pointers(text):
    """--allocas=arguments, on the module after mem2reg. Three things, on main():

    1. An `alloca` of a number of bytes that is not a constant (`char *s = alloca(n)`),
       outside every cycle, is written `alloca E, i64 count`, which the emitter makes an
       argument of the function: a memory of `count` elements of E whose contents are any
       values (what was allocated is not initialized), separate from every other memory
       (llvm.noalias: in the source they are two allocations), and of the extent the
       caller gave it, so that a run goes on only where count is that extent. Every count
       has its caller, so no run is lost. E is the one integer type the memory is read
       and written at; count is the bytes divided by the size of E.
    2. A pointer into such a memory is its offset, in elements, a 64-bit integer: a
       getelementptr adds, a phi of pointers into one memory is a phi of offsets, two
       pointers into one memory compare as their offsets do, and against null a pointer
       into an alloca is not null. A load or a store is at (memory, offset).
    3. A store of v at offset e that every run passes once at most, and before a load
       (it dominates the load), with no other store to that memory on any way from it
       to the load, is forwarded: the load's value is v where its offset is e, and what
       is read otherwise. The load stays, so an access out of range is still one.
       Where other stores to the memory are on the way, each of them passed only after
       that store, a local holds what the memory holds at offset e instead: each of them
       gives it its value where its offset is e (step 3b).

    A memory is left as it was, and refused by the emitter as before, where a pointer
    into it does anything else: is passed to a call, stored, converted to an integer,
    selected, compared with a pointer into another memory, joined by a phi with one, read
    at two types, or moved by a getelementptr of another element size.

    What main returns is not used by the conversion: `ret` is given 0 first, and then
    what nothing that stays uses is dropped (phi, getelementptr, casts, select, icmp,
    and arithmetic without nsw or nuw: none of them can stop a run), which is where a
    returned pointer goes, and the difference of two pointers that is only returned.
    Returns (text, the allocas made arguments, loads a store was forwarded to)."""
    before, header, body, after = main_body(text)
    blocks = [(l, merge_switch(i)) for l, i in blocks_of(body)]
    cyclic = in_cycle(blocks)
    NAME = r"%[-\w.$]+"

    # 0. ret 0, and what is dead after it
    blocks = [(l, [re.sub(r"^ret (i\d+) .*$", r"ret \1 0", ins) for ins in instructions])
              for l, instructions in blocks]
    # What is dropped computes a value and can do nothing else. Arithmetic with nsw or nuw
    # stays: under --signed-overflow=stop it is where a run ends. A division stays: it can trap.
    DEAD = re.compile(rf"^({NAME}) = (?:phi|getelementptr|ptrtoint|inttoptr|bitcast|select|icmp|sext|zext|trunc"
                      rf"|(?:add|sub|mul|shl)(?! n[su]w)|and|or|xor|lshr|ashr) ")
    # Used is what an instruction that stays reads, and what those read in turn: values
    # that only read each other (two phis of a pointer that is only returned) are not used.
    made, used, work = {}, set(), []
    for _, instructions in blocks:
        for ins in instructions:
            m = DEAD.match(ins)
            if m:
                made[m.group(1)] = ins
            else:
                names = re.findall(NAME, ins)
                work += names[1:] if re.match(rf"^({NAME}) = ", ins) else names
    while work:
        n = work.pop()
        if n not in used:
            used.add(n)
            if n in made:
                work += re.findall(NAME, made[n])[1:]
    blocks = [(l, [ins for ins in instructions
                   if not (DEAD.match(ins) and DEAD.match(ins).group(1) not in used)])
              for l, instructions in blocks]

    # 1. the memories, and the pointers into each
    root_of, size_of = {}, {}
    for label, instructions in blocks:
        for ins in instructions:
            m = re.match(rf"^({NAME}) = alloca i8, (i\d+) ({NAME})(?:, align \d+)?$", ins)
            if m and label not in cyclic:
                root_of[m.group(1)] = m.group(1)
                size_of[m.group(1)] = (m.group(2), m.group(3))
    if not size_of:
        return text, [], 0
    geps, phis = {}, {}
    for label, instructions in blocks:
        for ins in instructions:
            m = re.match(rf"^({NAME}) = getelementptr (?:inbounds )?(?:nuw )?(i\d+), ptr ({NAME}), (i\d+) (\S+)$", ins)
            if m:
                geps[m.group(1)] = (m.group(2), m.group(3), m.group(4), m.group(5))
            m = re.match(rf"^({NAME}) = phi ptr (.*)$", ins)
            if m:
                phis[m.group(1)] = re.findall(r"\[\s*([^,\]]+?),\s*%([-\w.$]+)\s*\]", m.group(2))
    changed = True
    while changed:                  # a phi is in the memory of any incoming pointer, for now
        changed = False
        for p, (_, base, _, _) in geps.items():
            if p not in root_of and base in root_of:
                root_of[p], changed = root_of[base], True
        for p, incoming in phis.items():
            known = [root_of[v] for v, _ in incoming if v in root_of]
            if p not in root_of and known:
                root_of[p], changed = known[0], True
    bad = set()
    for p, incoming in phis.items():
        if p in root_of and any(root_of.get(v) != root_of[p] for v, _ in incoming):
            bad.add(root_of[p])
            bad.update(root_of[v] for v, _ in incoming if v in root_of)
    element = {}
    def read_at(root, type_):
        if type_ not in SIZE or element.setdefault(root, type_) != type_:
            bad.add(root)
    for label, instructions in blocks:
        for ins in instructions:
            here = [n for n in re.findall(NAME, ins) if n in root_of]
            if not here:
                continue
            result = re.match(rf"^({NAME}) = ", ins)
            if result and result.group(1) in size_of and " = alloca " in ins:
                continue
            m = re.match(rf"^{NAME} = load (i\d+), ptr ({NAME})(?:, align \d+)?$", ins) \
                or re.match(rf"^store (i\d+) \S+, ptr ({NAME})(?:, align \d+)?$", ins)
            if m and here == [m.group(2)]:
                read_at(root_of[m.group(2)], m.group(1))
                continue
            if result and result.group(1) in geps and here[1:] == [geps[result.group(1)][1]]:
                continue            # the element size is looked at below
            if result and result.group(1) in phis and \
                    all(v in root_of for v, _ in phis[result.group(1)]):
                continue
            m = re.match(rf"^{NAME} = icmp (eq|ne|ult|ule|ugt|uge) ptr ({NAME}), (\S+)$", ins)
            if m and (m.group(3) == "null" and m.group(1) in ("eq", "ne") and here == [m.group(2)]
                      or root_of.get(m.group(3)) == root_of[m.group(2)]):
                continue
            bad.update(root_of[n] for n in here)
    for p, (type_, base, _, _) in geps.items():
        if p in root_of and SIZE.get(type_) != SIZE.get(element.get(root_of[p])):
            bad.add(root_of[p])
    good = [r for r in size_of if r not in bad and r in element]
    if not good:
        return text, [], 0

    # 2. offsets
    tag = lambda n: re.sub(r"^%", "", n)
    def off(p):
        return "0" if p in size_of else f"%off.{tag(p)}"
    SIGNED = {"eq": "eq", "ne": "ne", "ult": "slt", "ule": "sle", "ugt": "sgt", "uge": "sge"}
    accesses = []                   # (root, "load"|"store", block, position, offset, value or result)
    out, serial = [], 0
    for label, instructions in blocks:
        new = []
        for ins in instructions:
            result = re.match(rf"^({NAME}) = ", ins)
            r = result.group(1) if result else None
            if r in size_of and r in good and " = alloca " in ins:
                width, bytes_ = size_of[r]
                count = bytes_
                if width != "i64":
                    new.append(f"%cnt.{tag(r)}.w = zext {width} {bytes_} to i64")
                    count = f"%cnt.{tag(r)}.w"
                if SIZE[element[r]] != 1:
                    new.append(f"%cnt.{tag(r)} = udiv i64 {count}, {SIZE[element[r]]}")
                    count = f"%cnt.{tag(r)}"
                new.append(f"{r} = alloca {element[r]}, i64 {count}")
                continue
            if r in geps and root_of.get(r) in good:
                _, base, width, k = geps[r]
                if k.startswith("%") and width != "i64":
                    new.append(f"%off.{tag(r)}.k = sext {width} {k} to i64")
                    k = f"%off.{tag(r)}.k"
                new.append(f"{off(r)} = add i64 {off(base)}, {k}")
                continue
            if r in phis and root_of.get(r) in good:
                new.append(f"{off(r)} = phi i64 " + ", ".join(f"[ {off(v)}, %{b} ]" for v, b in phis[r]))
                continue
            m = re.match(rf"^({NAME}) = load (i\d+), ptr ({NAME})(?:, align \d+)?$", ins)
            if m and root_of.get(m.group(3)) in good:
                serial += 1
                root = root_of[m.group(3)]
                new.append(f"%at.{serial} = getelementptr {m.group(2)}, ptr {root}, i64 {off(m.group(3))}")
                accesses.append((root, "load", label, len(new), off(m.group(3)), m.group(1)))
                new.append(f"{m.group(1)} = load {m.group(2)}, ptr %at.{serial}")
                continue
            m = re.match(rf"^store (i\d+) (\S+), ptr ({NAME})(?:, align \d+)?$", ins)
            if m and root_of.get(m.group(3)) in good:
                serial += 1
                root = root_of[m.group(3)]
                new.append(f"%at.{serial} = getelementptr {m.group(1)}, ptr {root}, i64 {off(m.group(3))}")
                accesses.append((root, "store", label, len(new), off(m.group(3)), m.group(2)))
                new.append(f"store {m.group(1)} {m.group(2)}, ptr %at.{serial}")
                continue
            m = re.match(rf"^({NAME}) = icmp (\w+) ptr ({NAME}), (\S+)$", ins)
            if m and root_of.get(m.group(3)) in good:
                if m.group(4) == "null":
                    new.append(f"{m.group(1)} = icmp {'ne' if m.group(2) == 'eq' else 'eq'} i64 0, 0")
                else:
                    new.append(f"{m.group(1)} = icmp {SIGNED[m.group(2)]} i64 {off(m.group(3))}, {off(m.group(4))}")
                continue
            new.append(ins)
        out.append((label, new))

    # 3. forwarding
    succ = {label: successors(ins) for label, ins in out}
    after_block = {}                # label -> the blocks a run can be in after leaving it
    for label in succ:
        seen, stack = set(), list(succ[label])
        while stack:
            b = stack.pop()
            if b not in seen:
                seen.add(b)
                stack.extend(succ.get(b, []))
        after_block[label] = seen
    labels = [l for l, _ in out]
    preds = {l: [a for a in labels if l in succ[a]] for l in labels}
    dom = {l: set(labels) for l in labels}
    dom[labels[0]] = {labels[0]}
    changed = True
    while changed:
        changed = False
        for l in labels[1:]:
            new = {l} | (set.intersection(*(dom[a] for a in preds[l])) if preds[l] else set())
            if new != dom[l]:
                dom[l], changed = new, True
    def later(a, b):                # a run can be at point b after point a
        return (a[0] == b[0] and a[1] < b[1]) or b[0] in after_block[a[0]]
    forward = {}                    # (block, position of the load) -> (offset, value)
    for root, kind, label, position, at, value in accesses:
        if kind != "store" or label in cyclic:
            continue
        s = (label, position)
        for root2, kind2, label2, position2, at2, _ in accesses:
            if root2 != root or kind2 != "load":
                continue
            l = (label2, position2)
            if not (label in dom[label2] and (label != label2 or position < position2)):
                continue
            if any(r3 == root and k3 == "store" and (b3, p3) != s and later(s, (b3, p3)) and later((b3, p3), l)
                   for r3, k3, b3, p3, _, _ in accesses):
                continue
            forward[l] = (at, value)
    # 3b. the same through a cell, where other stores are on the way. For a store S as
    # above, every other store to the memory that a run can pass after S being one that S
    # dominates: a local holds what the memory holds at S's offset from S on. S gives it
    # its value; each of those stores gives it its own where its offset is S's, and leaves
    # it otherwise; a load that S dominates reads it where its offset is S's. (No store
    # to the memory is passed after S without S having been passed, S being passed once
    # at most; and no other memory overlaps this one.) mem2reg makes the local a value.
    def dominates(a, b):
        return a[0] in dom[b[0]] and (a[0] != b[0] or a[1] < b[1])
    cells, updates, shadow = {}, {}, {}   # S -> cell; store -> [(cell, S's offset)]; load -> (cell, S's offset)
    for root, kind, label, position, at, value in accesses:
        if kind != "store" or label in cyclic:
            continue
        s = (label, position)
        others = [(b3, p3) for r3, k3, b3, p3, _, _ in accesses
                  if r3 == root and k3 == "store" and (b3, p3) != s and later(s, (b3, p3))]
        if not others or not all(dominates(s, o) for o in others):
            continue
        loads = [(b2, p2) for r2, k2, b2, p2, _, _ in accesses
                 if r2 == root and k2 == "load" and dominates(s, (b2, p2))
                 and (b2, p2) not in forward and (b2, p2) not in shadow]
        if not loads:
            continue
        cell = cells[s] = (f"%shd.{len(cells) + 1}", element[root], value)
        for o in others:
            updates.setdefault(o, []).append((cell[0], at))
        for l in loads:
            shadow[l] = (cell[0], at)
    access_at = {(b, p): (o, v) for _, _, b, p, o, v in accesses}
    lines = []
    for label, instructions in out:
        lines.append(f"{label}:")
        if label == labels[0]:
            lines.extend(f"  {name} = alloca {type_}" for name, type_, _ in cells.values())
        for position, ins in enumerate(instructions):
            here = (label, position)
            if here in shadow:
                cell, at = shadow[here]
                m = re.match(rf"^({NAME}) = load (i\d+), ptr ({NAME})$", ins)
                r, type_ = m.group(1), m.group(2)
                lines.append(f"  %fwd.{tag(r)}.mem = load {type_}, ptr {m.group(3)}")
                lines.append(f"  %fwd.{tag(r)}.cell = load {type_}, ptr {cell}")
                lines.append(f"  %fwd.{tag(r)}.hit = icmp eq i64 {access_at[here][0]}, {at}")
                lines.append(f"  {r} = select i1 %fwd.{tag(r)}.hit, {type_} %fwd.{tag(r)}.cell, {type_} %fwd.{tag(r)}.mem")
                continue
            if here in cells or here in updates:
                lines.append("  " + ins)
                type_ = ins.split()[1]
                if here in cells:
                    lines.append(f"  store {type_} {cells[here][2]}, ptr {cells[here][0]}")
                for n, (cell, at) in enumerate(updates.get(here, [])):
                    u = f"{cell}.u.{label}.{position}"
                    lines.append(f"  {u}.old = load {type_}, ptr {cell}")
                    lines.append(f"  {u}.hit = icmp eq i64 {access_at[here][0]}, {at}")
                    lines.append(f"  {u}.new = select i1 {u}.hit, {type_} {access_at[here][1]}, {type_} {u}.old")
                    lines.append(f"  store {type_} {u}.new, ptr {cell}")
                continue
            if (label, position) in forward:
                at, value = forward[(label, position)]
                m = re.match(rf"^({NAME}) = load (i\d+), ptr ({NAME})$", ins)
                r, type_ = m.group(1), m.group(2)
                root_at = instructions[position - 1].rsplit("i64 ", 1)[1]
                lines.append(f"  %fwd.{tag(r)}.mem = load {type_}, ptr {m.group(3)}")
                lines.append(f"  %fwd.{tag(r)}.hit = icmp eq i64 {root_at}, {at}")
                lines.append(f"  {r} = select i1 %fwd.{tag(r)}.hit, {type_} {value}, {type_} %fwd.{tag(r)}.mem")
            else:
                lines.append("  " + ins)
    return "\n".join(before + [header] + lines + after), good, len(forward) + len(shadow)


def scalar_arrays(text, limit=16, out_of_range="access", unwritten="fixed"):
    """--arrays=scalars, on the module after mem2reg: an array of `limit` integers at most
    that main() only reads and writes by index (a local `int a[N]`, or a global of the
    file with its initial values) becomes N locals. Not touched, and left to the emitter:
    an array whose address goes anywhere else (a call, a phi, a comparison, a store of the
    pointer, an offset from an offset).

    a[k], k a constant in range, is local k. a[i] is a test 0 <= i < N, then a select over
    the N locals for a read, and for a write a select between the old and the new value at
    each local. Where the test fails the access is left as it was written, to an array of
    N elements that nothing else uses, and main returns: an access out of range is still
    one, and what the tool says of it is unchanged. The elements of a local array start
    as parameters (any value), as a local that is read before it is written does.
    out_of_range="stop" instead: main returns where the test fails, with no access. That
    is not the same program: it says a run ends at an access out of range, which C leaves
    undefined, as --signed-overflow=stop says of an overflow.
    unwritten="fresh": each element of a local array has a second local of one bit, false
    at entry, true after a[k] = v, and after a[i] = v true where i is k and as it was
    elsewhere. A read of an element gives what it holds where the bit is true and a new
    value (a call of UNWRITTEN) where it is false; a[i] reads the element and the bit by
    the same select. A global has its initial values and no bits.
    Returns (text, the arrays made scalars, the tests written)."""
    before, header, body, after = main_body(text)
    blocks = [(l, merge_switch(i)) for l, i in blocks_of(body)]
    roots = {}                       # pointer -> (N, element type, initial values or None)
    for ins in blocks[0][1]:
        m = re.match(r"^(%[-\w.$]+) = alloca \[(\d+) x (i\d+)\]", ins)
        if m and 0 < int(m.group(2)) <= limit:
            roots[m.group(1)] = (int(m.group(2)), m.group(3), None)
    for m in re.finditer(r"^(@[-\w.$]+) = (?!external)(?:[\w()]+ )*?(?:global|constant) \[(\d+) x (i\d+)\] "
                         r"(zeroinitializer|\[[^\]]*\])(?:,|$)", text, re.M):
        n, type_, init = int(m.group(2)), m.group(3), m.group(4)
        values = [0] * n if init == "zeroinitializer" else \
            [int(v) for v in re.findall(rf"{type_} (-?\d+)", init)]
        if 0 < n <= limit and len(values) == n:
            roots[m.group(1)] = (n, type_, values)
    if not roots:
        return text, 0, 0
    NAME = r"[%@][-\w.$]+"
    CONST = re.compile(r"getelementptr (?:inbounds )?\(\[(\d+) x (i\d+)\], ptr (@[-\w.$]+), i\d+ 0, (i\d+) (-?\d+)\)")
    derived = {r: (r, None) for r in roots}     # pointer -> (root, None | (index type, index token))
    bad = set()

    def gep(ins):
        """(result, (root, index)) | (result, None) where the root is not followed | None."""
        s = " ".join(w for w in ins.split() if w != "inbounds")
        m = re.match(rf"^(%[-\w.$]+) = getelementptr \[(\d+) x (i\d+)\], ptr ({NAME}), i\d+ 0, (i\d+) (\S+)$", s)
        if m and m.group(4) in derived:
            root, at = derived[m.group(4)]
            if at is None and roots[root][:2] == (int(m.group(2)), m.group(3)):
                return m.group(1), (root, None if m.group(6) == "0" else (m.group(5), m.group(6)))
            return m.group(1), None
        m = re.match(rf"^(%[-\w.$]+) = getelementptr (i\d+), ptr ({NAME}), (i\d+) (\S+)$", s)
        if m and m.group(3) in derived:
            root, at = derived[m.group(3)]
            if roots[root][1] == m.group(2) and (at is None or m.group(5) == "0"):
                return m.group(1), (root, at if m.group(5) == "0" else (m.group(4), m.group(5)))
            return m.group(1), None
        return None

    changed = True
    while changed:                   # a pointer may be printed before the block that makes it
        changed = False
        for _, instructions in blocks:
            for ins in instructions:
                got = gep(ins)
                if got and got[1] and got[0] not in derived:
                    derived[got[0]] = got[1]
                    changed = True

    def access(ins):
        """(result or None, type, value or None, pointer text) of a load or a store."""
        m = re.match(r"^(%[-\w.$]+) = load (?:volatile )?(i\d+), ptr (.+?)(?:, align \d+)?$", ins)
        if m:
            return m.group(1), m.group(2), None, m.group(3)
        m = re.match(r"^store (?:volatile )?(i\d+) (\S+), ptr (.+?)(?:, align \d+)?$", ins)
        if m:
            return None, m.group(1), m.group(2), m.group(3)
        return None

    def place(pointer):
        """(root, index) for the pointer of a load or a store, None where it is not ours."""
        m = CONST.fullmatch(pointer)
        if m and m.group(3) in roots and roots[m.group(3)][:2] == (int(m.group(1)), m.group(2)):
            return m.group(3), None if m.group(5) == "0" else (m.group(4), m.group(5))
        return derived.get(pointer)

    for _, instructions in blocks:
        for ins in instructions:
            named = set(re.findall(NAME, ins.split(" = ", 1)[-1])) & set(derived)
            if not named:
                continue
            got, acc = gep(ins), access(ins)
            if got and got[1]:
                continue
            if acc and place(acc[3]) and place(acc[3])[0] in roots and roots[place(acc[3])[0]][1] == acc[1] \
                    and acc[2] not in derived and len(re.findall(NAME, acc[3])) == 1:
                continue
            bad |= {derived[n][0] for n in named}
    good = {r for r in roots if r not in bad}
    used = {derived[n][0] for _, ins_ in blocks for i in ins_
            for n in set(re.findall(NAME, i.split(" = ", 1)[-1])) & set(derived)}
    good &= used
    if not good:
        return text, 0, 0
    tag = {r: ("g_" if r[0] == "@" else "") + re.sub(r"[^\w]", "_", r[1:]) for r in good}
    ret = re.match(r"^define (?:[\w()]+ )*?(i\d+|void) @main\(", header)
    leave = "ret void" if not ret or ret.group(1) == "void" else f"ret {ret.group(1)} 0"
    params, entry_new, serial, tests = [], [], 0, 0
    marked = set()                   # the local arrays with a bit for each element
    for r in sorted(good):
        n, type_, values = roots[r]
        entry_new.append(f"%sa.{tag[r]}.mem = alloca [{n} x {type_}]")
        for k in range(n):
            entry_new.append(f"%sa.{tag[r]}.{k} = alloca {type_}")
        for k in range(n):
            if values is None:
                params.append(f"{type_} %nd.sa.{tag[r]}.{k}")
            entry_new.append(f"store {type_} {values[k] if values is not None else f'%nd.sa.{tag[r]}.{k}'}, "
                             f"ptr %sa.{tag[r]}.{k}")
        if values is None and unwritten == "fresh":
            marked.add(r)
            entry_new += [f"%sa.{tag[r]}.{k}.w = alloca i1" for k in range(n)]
            entry_new += [f"store i1 false, ptr %sa.{tag[r]}.{k}.w" for k in range(n)]
    out_blocks, last_piece, tail_blocks = [], {}, []
    for bi, (label, instructions) in enumerate(blocks):
        cur_label, cur = label, (list(entry_new) if bi == 0 else [])
        if bi == 0:                  # the new locals first, then what the entry block had
            pass
        for ins in instructions:
            if re.match(r"^(%[-\w.$]+) = alloca \[", ins) and ins.split(" = ")[0] in good:
                continue
            got = gep(ins)
            if got and got[1] and got[1][0] in good:
                continue
            acc = access(ins)
            at = place(acc[3]) if acc else None
            if not acc or not at or at[0] not in good:
                cur.append(ins)
                continue
            root, index = at
            n, type_, _ = roots[root]
            result, _, value, _ = acc
            cell = lambda k: f"%sa.{tag[root]}.{k}"
            constant = 0 if index is None else int(index[1]) if re.match(r"^-?\d+$", index[1]) else None
            if constant is not None and 0 <= constant < n:
                if root in marked and result:
                    serial += 1
                    u = f"%sa.u{serial}"
                    cur += [f"{u}.h = load {type_}, ptr {cell(constant)}", f"{u}.s = load i1, ptr {cell(constant)}.w",
                            f"{u}.a = call {type_} @{UNWRITTEN}.{type_}()",
                            f"{result} = select i1 {u}.s, {type_} {u}.h, {type_} {u}.a"]
                    continue
                cur.append(f"{result} = load {type_}, ptr {cell(constant)}" if result
                           else f"store {type_} {value}, ptr {cell(constant)}")
                if root in marked and not result:
                    cur.append(f"store i1 true, ptr {cell(constant)}.w")
                continue
            serial += 1
            tests += 1
            itype, token = index if index else ("i32", "0")
            s = f"%sa.t{serial}"
            inside, outside = f"{label}.sa{serial}", f"{label}.sa{serial}.out"
            cur.append(f"{s}.in = icmp ult {itype} {token}, {n}")
            cur.append(f"br i1 {s}.in, label %{inside}, label %{outside}")
            out_blocks.append((cur_label, cur))
            there = [f"{s}.p = getelementptr [{n} x {type_}], ptr %sa.{tag[root]}.mem, {itype} 0, {itype} {token}"]
            there.append(f"{s}.v = load {type_}, ptr {s}.p" if result else f"store {type_} {value}, ptr {s}.p")
            tail_blocks.append((outside, (there if out_of_range == "access" else []) + [leave]))
            cur_label, cur = inside, []
            if constant is not None:  # a constant out of range: this piece is never reached
                constant = None
            if result:
                held = f"{s}.held" if root in marked else result      # what the element holds
                olds = [f"{s}.l{k}" for k in range(n)]
                cur += [f"{olds[k]} = load {type_}, ptr {cell(k)}" for k in range(n)]
                acc_name = olds[0]
                for k in range(1, n):
                    cur.append(f"{s}.c{k} = icmp eq {itype} {token}, {k}")
                    name = held if k == n - 1 else f"{s}.s{k}"
                    cur.append(f"{name} = select i1 {s}.c{k}, {type_} {olds[k]}, {type_} {acc_name}")
                    acc_name = name
                if n == 1:
                    cur[-1] = f"{held} = load {type_}, ptr {cell(0)}"
                if root in marked:                                    # and whether it was written
                    cur += [f"{s}.w{k} = load i1, ptr {cell(k)}.w" for k in range(n)]
                    bit = f"{s}.w0"
                    for k in range(1, n):
                        name = f"{s}.set" if k == n - 1 else f"{s}.ws{k}"
                        cur.append(f"{name} = select i1 {s}.c{k}, i1 {s}.w{k}, i1 {bit}")
                        bit = name
                    cur.append(f"{s}.any = call {type_} @{UNWRITTEN}.{type_}()")
                    cur.append(f"{result} = select i1 {bit}, {type_} {held}, {type_} {s}.any")
            else:
                for k in range(n):
                    cur.append(f"{s}.c{k} = icmp eq {itype} {token}, {k}")
                    cur.append(f"{s}.l{k} = load {type_}, ptr {cell(k)}")
                    cur.append(f"{s}.n{k} = select i1 {s}.c{k}, {type_} {value}, {type_} {s}.l{k}")
                    cur.append(f"store {type_} {s}.n{k}, ptr {cell(k)}")
                    if root in marked:
                        cur.append(f"{s}.w{k} = load i1, ptr {cell(k)}.w")
                        cur.append(f"{s}.wn{k} = select i1 {s}.c{k}, i1 true, i1 {s}.w{k}")
                        cur.append(f"store i1 {s}.wn{k}, ptr {cell(k)}.w")
        out_blocks.append((cur_label, cur))
        last_piece[label] = cur_label
    lines = []
    for label, instructions in out_blocks + tail_blocks:
        lines.append(f"{label}:")
        for ins in instructions:
            if re.match(r"^%[-\w.$]+ = phi ", ins):   # the edge now leaves the last piece of its block
                ins = re.sub(r"%([-\w.$]+)(\s*\])", lambda m: "%" + last_piece.get(m.group(1), m.group(1)) + m.group(2), ins)
            lines.append("  " + ins)
    if params:
        m = re.search(r"@main\(([^)]*)\)", header)
        header = header[:m.start()] + "@main(" + ", ".join(([m.group(1)] if m.group(1).strip() else []) + params) \
            + ")" + header[m.end():]
    return declare_unwritten("\n".join(before + [header] + lines + after) + "\n"), len(good), tests


def pure_input(callee, arguments, listed):
    """Whether a call is a pure input, and what is to be said of it: why not when it is
    not, and that its arguments are left out when it has some. A listed name that ends in
    * stands for every name that begins so (__VERIFIER_nondet_*)."""
    if callee not in listed and not any(n.endswith("*") and callee.startswith(n[:-1]) for n in listed):
        return False, "not on the list of pure inputs"
    if arguments.strip():
        return True, "on the list of pure inputs, arguments not passed on"
    return True, ""


# Calls to functions without a body that do nothing to a run: markers for the optimiser.
NO_EFFECT = ("llvm.lifetime.", "llvm.dbg.", "llvm.donothing")
# Functions without a body whose only effect is a write to memory they are given, and that
# come back (the C library's, and LLVM's intrinsics of the same names). What they write is
# not converted yet, so a call is refused, by a reason of its own.
MEMORY_WRITERS = ("memset", "memcpy", "memmove", "llvm.memset.", "llvm.memcpy.", "llvm.memmove.")


def external_call(callee, ret, pure):
    """Why a call to a function without a body, with no result or one that is not an integer,
    is refused. It was dropped where it had no result until 2026-12-22."""
    if callee in MEMORY_WRITERS or callee.startswith(tuple(n for n in MEMORY_WRITERS if n.endswith("."))):
        return f"call to {callee}: it writes memory, and the write is not converted"
    if pure:
        return (f"call to {callee}, on the list of pure inputs, returns {ret}: a pure input returns "
                f"an integer and does nothing else")
    return (f"call to {callee}, a function without a body that returns {ret}: it may write memory, "
            f"register a function, set a signal handler, or not come back")


def prepare(text, nondet, listed=PURE_INPUTS):
    """The -O0 module with main()'s nondeterminism made explicit (see the module comment)."""
    declared = set(re.findall(r"^declare [^@]*@([-\w.$]+)\(", text, re.M))
    before, header, body, after = main_body(text)
    blocks = [(l, merge_switch(i)) for l, i in blocks_of(body)]
    cyclic = in_cycle(blocks)
    params, entry_allocas, entry_stores, notes = [], [], [], []
    uses_oracle = False
    out_blocks = []
    serial = 0
    for label, instructions in blocks:
        new = []
        for ins in instructions:
            m = re.match(r"^(%[-\w.$]+) = alloca (i\d+), align (\d+)$", ins)
            if m and label == "entry":
                new.append(ins)
                if m.group(1) != "%retval":
                    name = "%nd." + m.group(1)[1:]
                    params.append((m.group(2), name))
                    entry_stores.append(f"store {m.group(2)} {name}, ptr {m.group(1)}, align {m.group(3)}")
                continue
            m = re.match(r"^(?:(%[-\w.$]+) = )?call (.*?)@([-\w.$]+)\((.*)\)$", ins)
            if m and m.group(3) in declared:
                result, ret, callee = m.group(1), m.group(2), m.group(3)
                ret = " ".join(w for w in ret.replace("(...)", "").split() if w not in FLAGS)
                if re.fullmatch(re.escape(ROWS) + r"(?:\.[01])?", callee):     # tabled_stack's own: the extent of its table (Emitter)
                    new.append(ins)
                    continue
                pure, why = pure_input(callee, m.group(4), listed)
                if callee.startswith(NO_EFFECT):
                    notes.append(f"call to {callee} dropped (no effect on a run)")
                    continue
                if ret == "void" or result is None or not INT.match(ret):
                    # Nothing is left out because its result is not used: what the function
                    # does is not known from that.
                    raise Refused(external_call(callee, ret, pure))
                if pure and re.search(r"(?:^|, )ptr\b", m.group(4)):
                    raise Refused(f"call to {callee}, a pure input, with a pointer: a pure input does "
                                  f"nothing to memory, and this one is given some")
                serial += 1
                if label not in cyclic and (pure or nondet == "oracle"):
                    cell, name = f"%nd.cell{serial}", f"%nd.{callee}{serial}"
                    entry_allocas.append(f"{cell} = alloca {ret}, align 4")
                    entry_stores.append(f"store {ret} {name}, ptr {cell}, align 4")
                    params.append((ret, name))
                    new.append(f"{result} = load {ret}, ptr {cell}, align 4")
                    notes.append(f"{callee}() outside every cycle: parameter {name}")
                elif nondet == "oracle":
                    uses_oracle = True
                    new.append(f"%nd.k{serial} = load i32, ptr %nd.counter, align 4")
                    new.append(f"%nd.kn{serial} = add i32 %nd.k{serial}, 1")
                    new.append(f"store i32 %nd.kn{serial}, ptr %nd.counter, align 4")
                    new.append(f"{result} = call {ret} @__oracle(i32 %nd.k{serial})")
                    notes.append(f"{callee}() in a cycle: oracle read")
                elif pure:
                    new.append(f"{result} = call {ret} @__input_{callee}()")
                    notes.append(f"{callee}() in a cycle: pure input call" + (f" ({why})" if why else ""))
                else:
                    # Not a parameter outside a cycle either: that would say the call does
                    # nothing but return a value, and comes back.
                    new.append(f"{result} = call {ret} @__external_{callee}()")
                    notes.append(f"{callee}() {'in a cycle' if label in cyclic else 'outside every cycle'}"
                                 f": external call ({why})")
                continue
            new.append(ins)
        out_blocks.append((label, new))
    if uses_oracle:
        entry_allocas.append("%nd.counter = alloca i32, align 4")
        entry_stores.append("store i32 0, ptr %nd.counter, align 4")
    label, entry = out_blocks[0]
    k = 0
    while k < len(entry) and " = alloca " in entry[k]:
        k += 1
    out_blocks[0] = (label, entry_allocas + entry[:k] + entry_stores + entry[k:])
    header = re.sub(r"@main\(\)", "@main(" + ", ".join(f"{t} {n}" for t, n in params) + ")", header)
    lines = []
    for i, (label, instructions) in enumerate(out_blocks):
        lines.append(f"{label}:")
        lines += ["  " + ins for ins in instructions]
    helper = ["declare i32 @__oracle(i32)"]
    text = "\n".join(before + [header] + lines + after + helper) + "\n"
    # The helpers are called at more than one type; opaque declarations do not matter to
    # mem2reg, so the calls are hidden from the verifier as inline asm would be: instead
    # each (name, type) gets its own declaration.
    decls = set()

    def retype(m):
        name = f"{m.group(2)}.{m.group(1)}"
        decls.add((m.group(1), name, bool(m.group(3))))
        return f"call {m.group(1)} @{name}({m.group(3)})"

    text = re.sub(r"call (i\d+) @(__oracle|__external_[-\w.$]+|__input_[-\w.$]+)\(([^)]*)\)", retype, text)
    text = text.replace("declare i32 @__oracle(i32)\n", "")
    for ret, name, args in sorted(decls):
        text += f"declare {ret} @{name}({'i32' if args else ''})\n"
    return text, notes


UNWRITTEN = "__input___unwritten"     # the pure input a read of what was not written is


def declare_unwritten(text):
    """The declarations of the calls of UNWRITTEN in the text, one for each type."""
    for type_ in sorted(set(re.findall(rf"call (i\d+) @{UNWRITTEN}\.i\d+\(\)", text))):
        line = f"declare {type_} @{UNWRITTEN}.{type_}()\n"
        if line not in text:
            text = text.rstrip("\n") + "\n" + line
    return text


def fresh_locals(text):
    """--unwritten=fresh, before each mem2reg: a local of main that is given a parameter at
    entry (`store T %nd.x, ptr %x`: what it holds before the program writes it) and is only
    loaded and stored. Where every way from entry to a load passes a store, the load is
    left. Any other load reads what the local holds if it was written and a new value if
    not (a call of UNWRITTEN, a pure input): a second local, of one bit, is false at entry
    and true after every store. Locals that all loads leave are not touched, so a program
    that writes before it reads converts as it did.
    Returns (text, the loads made so)."""
    before, header, body, after = main_body(text)
    blocks = blocks_of(body)
    V = r"%[-\w.$]+"
    entry = blocks[0][1]
    locals_ = {}
    for ins in entry:
        m = re.match(rf"^\s*store (i\d+) (%nd\.[-\w.$]+), ptr ({V})(?:, align \d+)?$", ins)
        if m and is_initial(m.group(2), m.group(3)):
            locals_[m.group(3)] = (m.group(1), ins)
    if not locals_:
        return text, 0
    LOAD = re.compile(rf"^\s*({V}) = load (i\d+), ptr ({V})(?:, align \d+)?$")
    STORE = re.compile(rf"^\s*store (i\d+) (\S+), ptr ({V})(?:, align \d+)?$")
    for _, ins_ in blocks:
        for ins in ins_:
            for name in set(re.findall(V, ins)) & set(locals_):
                l, st = LOAD.match(ins), STORE.match(ins)
                direct = (l and l.group(3) == name and l.group(2) == locals_[name][0]) or \
                         (st and st.group(3) == name and st.group(2) != name and st.group(1) == locals_[name][0]) or \
                         re.match(rf"^\s*{re.escape(name)} = alloca ", ins)
                if not direct:
                    locals_.pop(name)
    if not locals_:
        return text, 0
    order = [l for l, _ in blocks]
    succ = {l: [t for t in successors(ins) if t in dict(blocks)] for l, ins in blocks}
    made, flagged = [], set()
    for name, (type_, first) in locals_.items():
        def run(label, written, note):
            for i, ins in enumerate(dict(blocks)[label]):
                l, st = LOAD.match(ins), STORE.match(ins)
                if l and l.group(3) == name and not written and note:
                    made.append((label, i, name))
                elif st and st.group(3) == name and ins is not first:
                    written = True
            return written
        state, work = {order[0]: False}, [order[0]]
        while work:
            label = work.pop()
            out = run(label, state[label], False)
            for t in succ[label]:
                new = out if t not in state else (state[t] and out)
                if state.get(t) != new:
                    state[t] = new
                    work.append(t)
        for label in order:
            if label in state:
                run(label, state[label], True)
    if not made:
        return text, 0
    flagged = {name for _, _, name in made}
    where = {(label, i) for label, i, _ in made}
    lines, serial = [], 0
    for label, ins_ in blocks:
        if label != "entry" or body and re.match(r"^entry:", body[0]):
            lines.append(f"{label}:")
        k = 0
        if label == order[0]:
            while k < len(ins_) and " = alloca " in ins_[k]:
                lines.append("  " + ins_[k].strip())
                k += 1
            for name in sorted(flagged):
                lines.append(f"  %uw.{name[1:]} = alloca i1")
            for name in sorted(flagged):
                lines.append(f"  store i1 false, ptr %uw.{name[1:]}")
        for i in range(k, len(ins_)):
            ins = ins_[i]
            l, st = LOAD.match(ins), STORE.match(ins)
            if (label, i) in where:
                serial += 1
                r, type_, name = l.group(1), l.group(2), l.group(3)
                lines.append(f"  %uw.h{serial} = load {type_}, ptr {name}")
                lines.append(f"  %uw.s{serial} = load i1, ptr %uw.{name[1:]}")
                lines.append(f"  %uw.a{serial} = call {type_} @{UNWRITTEN}.{type_}()")
                lines.append(f"  {r} = select i1 %uw.s{serial}, {type_} %uw.h{serial}, {type_} %uw.a{serial}")
                continue
            if st and st.group(3) in flagged and ins is locals_[st.group(3)][1]:
                # not written: what it holds is never read (the bit says so), and is not its parameter
                lines.append(f"  store {st.group(1)} 0, ptr {st.group(3)}")
                continue
            lines.append("  " + ins.strip())
            if st and st.group(3) in flagged:
                lines.append(f"  store i1 true, ptr %uw.{st.group(3)[1:]}")
    return declare_unwritten("\n".join(before + [header] + lines + after)), len(made)


def initial_values(text):
    """{parameter: local} for the stores at main's entry that give a local what it holds
    before the program writes it (prepare: %nd.x into %x; typed_cells: %nd.bytesN)."""
    out = {}
    for ins in blocks_of(main_body(text)[2])[0][1]:
        m = re.match(r"^\s*store i\d+ (%nd\.[-\w.$]+), ptr (%[-\w.$]+)(?:, align \d+)?$", ins)
        if m and is_initial(m.group(1), m.group(2)):
            out[m.group(1)] = m.group(2)
    return out


def read_unwritten(text, initial):
    """The first instruction of main that uses one of the parameters `initial` other than
    to store it into its local at entry: a read of a local before the program wrote it
    that is still one value for the whole run. None where there is none."""
    for line in main_body(text)[2]:
        used = set(re.findall(r"%nd\.[-\w.$]+", line.split(" = ", 1)[-1])) & set(initial)
        for p in used:
            if not re.match(rf"^\s*store i\d+ {re.escape(p)}, ptr {re.escape(initial[p])}(?:, align \d+)?$", line):
                return line.strip()
    return None


def promote_locals(text, clang_dir, unwritten, what="opt"):
    """mem2reg. --unwritten=fresh: where that leaves a read of a local before it is written
    as its parameter, once more from the start: first mem2reg with those locals kept in
    memory (a volatile load each, taken out again), which makes the pointers to them
    values and the accesses through them loads and stores of the local; then fresh_locals;
    then mem2reg. A program with no such read is promoted as before, to the same text.
    Returns (text, the loads fresh_locals made new values)."""
    def mem2reg(t):
        done = subprocess.run([os.path.join(clang_dir, "opt"), "-S", "-passes=mem2reg", "-o", "-"],
                              input=t, capture_output=True, text=True)
        if done.returncode != 0:
            raise Refused(what + ": " + done.stderr[:400])
        return done.stdout
    plain = mem2reg(text)
    if unwritten != "fresh":
        return plain, 0
    initial = initial_values(text)
    if not read_unwritten(plain, initial):
        return plain, 0
    before, header, body, after = main_body(text)
    k = 0
    while k < len(body) and (re.match(r"^[-\w.$]+:", body[k]) or " = alloca " in body[k]):
        k += 1
    keep = [f"  %uw.keep.{local[1:]} = load volatile {re.search(rf'{re.escape(local)} = alloca (i[0-9]+)', text).group(1)}, ptr {local}"
            for local in sorted(set(initial.values()))]
    kept = mem2reg("\n".join(before + [header] + body[:k] + keep + body[k:] + after))
    kept = "\n".join(l for l in kept.split("\n") if not re.match(r"^\s*%uw\.keep\.", l))
    marked, made = fresh_locals(kept)
    out = mem2reg(marked)
    left = read_unwritten(out, initial_values(marked))
    if left:
        raise Refused(f"unwritten: a local is read before it is written, in a way that is not followed ({left[:80]})")
    return out, made


def is_initial(value, pointer):
    """Whether `store T value, ptr pointer` at main's entry gives a local what it holds
    before the program writes it: prepare's %nd.x into %x, typed_cells' %nd.bytesN. The
    result of a pure input outside every cycle is a parameter too (%nd.NAMEn), and a
    store of that is a write."""
    return value == "%nd." + pointer[1:] or bool(re.match(r"^%nd\.bytes\d+$", value))


class Emitter:
    def __init__(self, name, text, notes, overflow="wrap", arguments=(), undef="refuse", unwritten="fixed"):
        self.name, self.notes = name, notes
        self.undef = undef
        # --unwritten: what a memory of main (an alloca, alloca(n)) holds where the program has
        # not written. "fixed": any contents, the same at every read. "fresh": each read
        # of an element not written since the allocation is a new value (a call of the
        # pure input UNWRITTEN); an element that was written reads what was stored.
        # Which is which is a second memory of the same extent, of marks: an element is
        # written where its mark is not 0, and every store sets it to 1. The marks hold
        # any contents at first (the driver gives every memory any contents: memVar): the
        # run of the program is the one where they are all 0, and the others (some
        # elements "written" from the start, so fixed) are runs that "fixed" has anyway.
        # A global has its initial values, and no marks.
        self.unwritten = unwritten
        self.shadows = {}     # name of a memory -> (name of its memory of marks, its type)
        self.marks_arguments = []
        self.unwritten_reads = 0
        self.arguments = set(arguments)   # the allocas offset_pointers made memories of i64 elements
        self.overflow, self.stops = overflow, 0
        self.globals = {}
        for m in re.finditer(r"^@([-\w.$]+) = .*?global (i\d+) (\S+),", text, re.M):
            self.globals["@" + m.group(1)] = (m.group(2), m.group(3))
        self.structs = {n: types_in(fields) for n, fields in re.findall(r"^(%[-\w.$]+) = type \{(.*)\}", text, re.M)}
        m = re.search(r"^target datalayout = \"[^\"]*?p:(\d+)", text, re.M)
        self.pointer_bytes = int(m.group(1)) // 8 if m else 8
        _, header, body, _ = main_body(text)
        self.params = re.findall(r"(i\d+) (?:noundef )?(%[-\w.$]+)", header[header.index("@main("):])
        self.blocks = [(l, merge_switch(i)) for l, i in blocks_of(body)]
        self.constants = {}   # (type, value) -> name
        self.roots = {}       # key -> (name, extent, element type)
        self.pointers = {}    # ssa pointer -> (root key, index operand or None)
        self.places = {}      # ssa pointer to a struct or to a field of one -> (key, type of what is there)
        self.types = {}       # ssa name -> type
        self.entry_lines = []
        self.externals = set()
        self.extra_params = []
        self.memories = []    # arguments that are memories (offset_pointers)
        self.frames = []      # arguments that are the frames of a stack (explicit_stack, tabled_stack)
        self.tables = {}      # key of a table of tabled_stack -> its type
        self.used = set()
        self.fresh = 0

    def v(self, name):
        text = "%" + re.sub(r"[^\w]", "_", name[1:])
        if re.match(r"^%\d", text):
            text = "%v" + text[1:]
        self.used.add(text)
        return text

    def block(self, label):
        return "^b_" + re.sub(r"[^\w]", "_", label)

    def constant(self, type_, value):
        key = (type_, value)
        if key not in self.constants:
            tag = re.sub(r"[^\w]", "m", str(value))
            self.constants[key] = f"%c_{type_}_{tag}"
        return self.constants[key]

    @staticmethod
    def no_value(token, type_):
        """Why undef and poison are refused (LLVM's Language Reference): undef "can arbitrarily
        change its value over its live range", so one parameter for it says too much (the same
        value at every use, and every time round a cycle), and "branching on an undefined
        value is undefined behavior"; poison is stronger, and is undefined behaviour as the
        condition of a br. freeze, which gives one arbitrary value, is not converted either."""
        if token == "poison":
            return (f"poison of type {type_}: a value no run may branch on, and that "
                    f"most instructions pass on")
        return (f"undef of type {type_}: each use may see another value, and a branch on it is "
                f"undefined (--undef=parameter: one parameter, the reading of cook_wdk's sources)")

    def operand(self, type_, token):
        token = token.strip()
        if token.startswith("%"):
            return self.v(token)
        if type_ == "index":
            return self.constant("index", int(token))
        if token in ("true", "false"):
            return self.constant("i1", token)
        if token in ("undef", "poison"):
            if self.undef != "parameter":
                raise Refused(self.no_value(token, type_))
            self.fresh += 1
            name = f"%undef{self.fresh}"
            self.extra_params.append((type_, name))
            self.notes.append(f"undef of type {type_}: parameter {name}")
            self.used.add(name)
            return name
        if re.match(r"^-?\d+$", token):
            if type_ == "i1":
                return self.constant("i1", "true" if int(token) & 1 else "false")
            return self.constant(type_, int(token))
        raise Refused(f"operand {token!r} of type {type_}")

    def starts(self, pointer):
        """[(key, type)] of all that starts at the address `pointer`, one of places: what it was
        made for, then the first field of that, then the first field of this one, and so on. It
        is one address, and LLVM writes it in several ways (its inliner puts p for
        `getelementptr %struct.S, ptr p, i32 0, i32 0`), so it is one memory: the last one's.
        The key of a field has a space in it, which no name of a local has."""
        found = [self.places[pointer]]
        while self.structs.get(found[-1][1]):
            key, type_ = found[-1]
            found.append((f"{key} f0_0", self.structs[type_][0]))
        return found

    def field(self, pointer, element):
        """(root key, extent) for an access of type `element` at the address `pointer`, one of
        places. One to more bytes than the field there has would be one to the next field as
        well, which is another memory, and is refused."""
        key, type_ = self.starts(pointer)[-1]
        array = INT_ARRAY.match(type_)
        if array:
            self.root(key, int(array.group(1)), array.group(2))
            return key, int(array.group(1))
        size = bytes_of(type_, self.pointer_bytes)
        if size is None or bytes_of(element, self.pointer_bytes) > size:
            raise Refused(f"memory {key}, a field of type {type_}, accessed at {element}")
        return key, 1

    def root(self, key, extent, element):
        if key not in self.roots:
            name = "%m_" + re.sub(r"[^\w]", "_", key)
            while any(name == taken for taken, _, _ in self.roots.values()):    # two keys may differ only in what is now a _
                name += "_"
            self.roots[key] = (name, extent, element)
            self.entry_lines.append(f"  {name} = memref.alloca() : memref<{extent}x{element}>")
            if self.unwritten == "fresh" and not key.startswith("g@"):
                marks = "%w_" + name[3:]
                self.shadows[name] = (marks, f"memref<{extent}xi8>")
                self.entry_lines.append(f"  {marks} = memref.alloca() : memref<{extent}xi8>")
        elif self.roots[key][2] != element:
            raise Refused(f"memory {key} read at {element} and at {self.roots[key][2]}")
        return self.roots[key]

    def index(self, out, operand_type, token):
        """An `index` value for an integer operand of a getelementptr."""
        token = token.strip()
        if not token.startswith("%"):
            return self.constant("index", int(token))
        self.fresh += 1
        name = f"%ix{self.fresh}"
        out.append(f"  {name} = arith.index_cast {self.v(token)} : {operand_type} to index")
        return name

    def address(self, out, pointer, element):
        """(memref name, memref type, index value) for a load or a store through `pointer`."""
        if pointer in self.globals:
            type_, init = self.globals[pointer]
            fresh = ("g" + pointer) not in self.roots
            name, extent, _ = self.root("g" + pointer, 1, type_)
            if fresh:
                zero = self.constant("index", 0)
                value = self.constant(type_, 0 if init == "zeroinitializer" else int(init))
                self.entry_lines.append(f"  memref.store {value}, {name}[{zero}] : memref<1x{type_}>")
            return name, f"memref<1x{type_}>", self.constant("index", 0)
        if pointer in self.places:
            key, extent, index = *self.field(pointer, element), None
        elif pointer in self.pointers:
            key, extent, index = self.pointers[pointer]
        else:
            raise Refused(f"pointer {pointer} is not followed")
        if key in self.tables:
            rows, column = index or ([("i64", "0")] * self.tables[key].count("?"), 0)   # LLVM writes the table itself for its first cell
            return self.roots[key][0], self.tables[key], "".join(self.index(out, *row) + ", " for row in rows) + self.constant('index', column)
        name, extent, element = self.root(key, extent, element)
        if index is None:
            index = self.constant("index", 0)
        elif isinstance(index, tuple):
            index = self.index(out, *index)
        return name, f"memref<{extent}x{element}>", index

    def gep(self, out, result, rest):
        rest = " ".join(w for w in rest.split() if w not in FLAGS)
        m = re.match(r"^(.*?), ptr ([^,]+)((?:, i\d+ [^,]+)+)$", rest)
        if not m:
            raise Refused("getelementptr " + rest)
        source, base, tail = m.group(1), m.group(2).strip(), m.group(3)
        indices = re.findall(r", (i\d+) ([^,]+)", tail)
        if base in ("undef", "null", "poison"):
            self.pointers[result] = None
            return
        if re.match(r"^(?:\[\d+ x ){2,3}i\d+\]{2,3}$", source) and self.pointers.get(base, ("",))[0] in self.tables:
            self.pointers[result] = (self.pointers[base][0], "?", (indices[1:-1], int(indices[-1][1])))
            return
        if base in self.places or base in self.pointers and source in self.structs:
            self.gep_in_struct(result, source, base, [(t, k.strip()) for t, k in indices], rest)
            return
        array = re.match(r"^\[(\d+) x (i\d+)\]$", source)
        if array and base in self.pointers and len(indices) == 2 and indices[0][1].strip() == "0":
            key, _, at = self.pointers[base]
            if at is not None:
                raise Refused("array inside an offset pointer")
            token = self.elements(key, array.group(2), indices[1][1].strip(), rest)
            self.pointers[result] = (key, int(array.group(1)),
                                     None if token == "0" else (indices[1][0], token))
            return
        if INT.match(source) and base in self.pointers and len(indices) == 1:
            if self.pointers[base] is None:
                self.pointers[result] = None
                return
            key, extent, at = self.pointers[base]
            token = indices[0][1].strip()
            if at is None:
                token = self.elements(key, source, token, rest)
                self.pointers[result] = (key, extent, None if token == "0" else (indices[0][0], token))
                return
            if token == "0":
                self.pointers[result] = (key, extent, at)
                return
            raise Refused("an offset from an offset pointer")
        raise Refused("getelementptr " + rest)

    def elements(self, key, unit, token, rest):
        """The index into the memory `key` of what is `token` integers of type `unit` after its
        start, for a getelementptr that counts in these. They need not be of the type of the
        elements: `(char *)a + 4` is a[1] of an `int a[20]`. What is not known to be the start
        of an element is refused."""
        element = self.roots[key][2]
        if token == "0" or unit == element:
            return token
        if unit in SIZE and element in SIZE and re.match(r"^-?\d+$", token) and int(token) * SIZE[unit] % SIZE[element] == 0:
            return str(int(token) * SIZE[unit] // SIZE[element])
        raise Refused(f"getelementptr {rest}: not known to be the start of an element of {key}, a memory of {element}")

    def gep_in_struct(self, result, source, base, indices, rest):
        """A getelementptr from a pointer to a struct or to a field of one, or from any other
        pointer as if a struct were there. It is followed where a `source` does start at `base`
        and the indices lead to a field of it or to an element of an array of integers in it.
        Anything else may be the address of another field, or of none, and is refused."""
        while indices and indices[-1][1] == "0":        # the first part of a thing is where the thing is
            indices.pop()
        if not indices:
            known = self.places if base in self.places else self.pointers
            known[result] = known[base]
            return
        there = self.starts(base) if base in self.places else []
        array = INT_ARRAY.match(there[-1][1]) if there else None
        if array and array.group(2) == source:          # an offset from the first element
            source, indices = there[-1][1], [("i32", "0")] + indices
        key, held = next(((key, type_) for key, type_ in there if type_ == source), (None, None))
        (_, first), *path = indices
        if held is None or first != "0":
            raise Refused(f"getelementptr {rest}: not to a part of what is known to be at {base}")
        for type_, k in path:
            array, fields = INT_ARRAY.match(held), self.structs.get(held)
            if array:
                self.root(key, int(array.group(1)), array.group(2))
                self.pointers[result] = (key, int(array.group(1)), (type_, k))
                return
            if not fields:
                raise Refused(f"getelementptr {rest}: into a field of type {held}")
            key, held = f"{key} f0_{k}", fields[int(k)]
        self.places[result] = (key, held)

    def stop_on_overflow(self, out, op, type_, a, b, r):
        """--signed-overflow=stop: after r = a op b that the C standard leaves undefined on
        signed overflow (clang's nsw), a branch that ends the run where it overflowed."""
        self.stops += 1
        k = self.stops
        zero = self.constant(type_, 0)
        if op in ("add", "sub"):
            # add: a and b have one sign and r the other; sub: a and b differ in sign, and
            # r differs from a.
            left, right = (f"{a}, {r}", f"{b}, {r}") if op == "add" else (f"{a}, {b}", f"{a}, {r}")
            out.append(f"  %ov{k}_x = arith.xori {left} : {type_}")
            out.append(f"  %ov{k}_y = arith.xori {right} : {type_}")
            out.append(f"  %ov{k}_z = arith.andi %ov{k}_x, %ov{k}_y : {type_}")
            out.append(f"  %ov{k} = arith.cmpi slt, %ov{k}_z, {zero} : {type_}")
        else:
            # mul: the product at twice the width is not the sign extension of r.
            wide = f"i{2 * int(type_[1:])}"
            out.append(f"  %ov{k}_a = arith.extsi {a} : {type_} to {wide}")
            out.append(f"  %ov{k}_b = arith.extsi {b} : {type_} to {wide}")
            out.append(f"  %ov{k}_p = arith.muli %ov{k}_a, %ov{k}_b : {wide}")
            out.append(f"  %ov{k}_r = arith.extsi {r} : {type_} to {wide}")
            out.append(f"  %ov{k} = arith.cmpi ne, %ov{k}_p, %ov{k}_r : {wide}")
        out.append(f"  cf.cond_br %ov{k}, ^stop_signed_overflow, ^no_overflow_{k}")
        out.append(f"^no_overflow_{k}:")

    def instruction(self, out, ins, label, phi_of):
        nsw = "nsw" in ins.split()
        ins = " ".join(w for w in ins.split() if w not in FLAGS)
        m = re.match(r"^(%[-\w.$]+) = (.*)$", ins)
        result, rhs = (m.group(1), m.group(2)) if m else (None, ins)
        op, _, rest = rhs.partition(" ")
        if op == "phi":
            return
        if op in BINARY:
            type_, _, operands = rest.partition(" ")
            a, b = operands.split(",")
            self.types[result] = type_
            out.append(f"  {self.v(result)} = arith.{BINARY[op]} {self.operand(type_, a)}, "
                       f"{self.operand(type_, b)} : {type_}")
            if nsw and self.overflow == "stop":
                if op not in ("add", "sub", "mul"):
                    raise Refused(f"--signed-overflow=stop: nsw on {op}")
                self.stop_on_overflow(out, op, type_, self.operand(type_, a), self.operand(type_, b),
                                      self.v(result))
            return
        if op == "icmp":
            predicate, type_, operands = rest.split(" ", 2)
            a, b = operands.split(",")
            if type_ == "ptr":
                raise Refused("pointer comparison")
            self.types[result] = "i1"
            out.append(f"  {self.v(result)} = arith.cmpi {predicate}, {self.operand(type_, a)}, "
                       f"{self.operand(type_, b)} : {type_}")
            return
        if op in CASTS:
            m = re.match(r"^(i\d+) (.+) to (i\d+)$", rest)
            if not m:
                raise Refused(f"{op} that is not between integers: {rest}")
            self.types[result] = m.group(3)
            out.append(f"  {self.v(result)} = arith.{CASTS[op]} {self.operand(m.group(1), m.group(2))} "
                       f": {m.group(1)} to {m.group(3)}")
            return
        if op == "select":
            m = re.match(r"^i1 ([^,]+), (i\d+) ([^,]+), i\d+ (.+)$", rest)
            if not m:
                raise Refused(f"select that is not of integers: {rest}")
            type_ = m.group(2)
            self.types[result] = type_
            out.append(f"  {self.v(result)} = arith.select {self.operand('i1', m.group(1))}, "
                       f"{self.operand(type_, m.group(3))}, {self.operand(type_, m.group(4))} : {type_}")
            return
        if op == "ptrtoint":
            m = re.match(r"^ptr (\S+) to (i\d+)$", rest)
            if m.group(1) not in ("undef", "poison"):
                raise Refused("ptrtoint of a pointer that is followed")
            if self.undef != "parameter":
                raise Refused(self.no_value(m.group(1), "ptr"))
            self.fresh += 1
            name = f"%ptr{self.fresh}"
            self.extra_params.append((m.group(2), name))
            self.notes.append(f"an uninitialised pointer read as an integer: parameter {name}")
            self.used.add(name)
            # A parameter is not an operation: the result is renamed to it.
            self.rename[self.v(result)] = name
            return
        if op == "alloca":
            dynamic = re.match(r"^(i\d+), (i\d+) ([^,\s]+)(?:, align \d+)?$", rest)
            if dynamic and result not in self.arguments:
                # `alloca T, iW n` is n elements. It was taken for one, and mlir-opt --mem2reg
                # then made every access to it an access to that one, in range or not.
                if dynamic.group(3) != "1":
                    raise Refused("alloca of a number of elements")
                dynamic = None
            if dynamic:
                # offset_pointers: a memory of that many elements, an argument of the function
                key, element, count = result[1:], dynamic.group(1), self.operand("i64", dynamic.group(3))
                name = "%m_" + re.sub(r"[^\w]", "_", key)
                self.roots[key] = (name, "?", element)
                self.pointers[result] = (key, "?", None)
                self.memories.append(f"{name}: memref<?x{element}> {{llvm.noalias}}")
                k = len(self.memories)
                out.append(f"  %ext{k} = memref.dim {name}, {self.constant('index', 0)} : memref<?x{element}>")
                out.append(f"  %cnt{k} = arith.index_cast {count} : i64 to index")
                if self.unwritten == "fresh":
                    marks = "%w_" + name[3:]
                    self.shadows[name] = (marks, "memref<?xi8>")
                    self.marks_arguments.append(marks)
                    out.append(f"  %wext{k} = memref.dim {marks}, {self.constant('index', 0)} : memref<?xi8>")
                    out.append(f"  %fitm{k} = arith.cmpi eq, %cnt{k}, %ext{k} : index")
                    out.append(f"  %fitw{k} = arith.cmpi eq, %cnt{k}, %wext{k} : index")
                    out.append(f"  %fit{k} = arith.andi %fitm{k}, %fitw{k} : i1")
                else:
                    out.append(f"  %fit{k} = arith.cmpi eq, %cnt{k}, %ext{k} : index")
                out.append(f"  cf.cond_br %fit{k}, ^allocated_{k}, ^stop_other_extent")
                out.append(f"^allocated_{k}:")
                return
            table = re.match(r"^((?:\[\d+ x ){1,2})\[(\d+) x (i\d+)\]{2,3}(?:,|$)", rest)
            if table and result.startswith(TABLE):
                # tabled_stack: the table, an argument of any contents and any number of rows
                # that no other memory overlaps. Its number of rows is read by the program (ROWS).
                # Row 6 is right only where a memory can have as many rows as there are values
                # of the arguments. That number is a constant of the program, which nothing
                # reads: the analysis refuses it where its index type is too narrow for it
                # (SemanticImport.cpp, importConstant: ConstantOutOfRange).
                key, element = result[1:], table.group(3)
                name = "%m_" + re.sub(r"[^\w]", "_", key)
                rows = re.findall(r"\d+", table.group(1))
                self.constant("index", int(rows[0]))
                self.tables[key] = f"memref<{'?x' * len(rows)}{table.group(2)}x{element}>"
                self.roots[key] = (name, "?", element)
                self.pointers[result] = (key, "?", None)
                self.frames.append(f"{name}: {self.tables[key]} {{llvm.noalias}}")
                return
            type_ = rest.split(",")[0].strip()
            array = re.match(r"^\[(\d+) x (i\d+)\]$", type_)
            if array and result.startswith(FRAME):
                # explicit_stack: the frames, an argument of any contents that no other memory
                # overlaps. Nothing is read there before it was written, so what it holds at
                # first is never seen, and no marks are kept of what was written.
                key, extent, element = result[1:], int(array.group(1)), array.group(2)
                name = "%m_" + re.sub(r"[^\w]", "_", key)
                self.roots[key] = (name, extent, element)
                self.pointers[result] = (key, extent, None)
                self.frames.append(f"{name}: memref<{extent}x{element}> {{llvm.noalias}}")
                return
            if array:
                self.pointers[result] = (result[1:], int(array.group(1)), None)
                self.root(result[1:], int(array.group(1)), array.group(2))
            elif INT.match(type_):
                self.pointers[result] = (result[1:], 1, None)
                self.root(result[1:], 1, type_)
            elif type_ in self.structs:
                self.places[result] = (result[1:], type_)
            else:
                raise Refused("alloca " + type_)
            return
        if op == "getelementptr":
            self.gep(out, result, rest)
            return
        if op == "load":
            m = re.match(r"^(i\d+), ptr ([^,]+)", rest)
            if not m:
                raise Refused("load " + rest)
            name, type_, index = self.address(out, m.group(2).strip(), m.group(1))
            self.types[result] = m.group(1)
            if name in self.shadows:
                self.fresh += 1
                k, element, callee = self.fresh, m.group(1), UNWRITTEN[2:] + "_" + m.group(1)
                self.externals.add((callee, element, True))
                self.unwritten_reads += 1
                marks, marks_type = self.shadows[name]
                out.append(f"  %held{k} = memref.load {name}[{index}] : {type_}")
                out.append(f"  %mark{k} = memref.load {marks}[{index}] : {marks_type}")
                out.append(f"  %set{k} = arith.cmpi ne, %mark{k}, {self.constant('i8', 0)} : i8")
                out.append(f"  %any{k} = call @{callee}() : () -> {element}")
                out.append(f"  {self.v(result)} = arith.select %set{k}, %held{k}, %any{k} : {element}")
                return
            out.append(f"  {self.v(result)} = memref.load {name}[{index}] : {type_}")
            return
        if op == "store":
            m = re.match(r"^(i\d+) ([^,]+), ptr ([^,]+)", rest)
            if not m:
                raise Refused("store " + rest)
            name, type_, index = self.address(out, m.group(3).strip(), m.group(1))
            value, pointer = m.group(2).strip(), m.group(3).strip()
            if name in self.shadows and is_initial(value, pointer):
                # what prepare and typed_cells give a local before the program writes it:
                # no write, and nothing to hold (the marks say that it is not written)
                return
            out.append(f"  memref.store {self.operand(m.group(1), m.group(2))}, {name}[{index}] : {type_}")
            if name in self.shadows:
                marks, marks_type = self.shadows[name]
                out.append(f"  memref.store {self.constant('i8', 1)}, {marks}[{index}] : {marks_type}")
            return
        if op == "call":
            m = re.match(rf"^(i\d+) @{re.escape(ROWS)}(?:\.([01]))?\(ptr ({TABLE}[-\w.$]*)\)$", rest)
            if m:
                self.fresh += 1
                self.types[result], key = m.group(1), self.pointers[m.group(3)][0]
                out.append(f"  %rows{self.fresh} = memref.dim {self.roots[key][0]}, {self.constant('index', int(m.group(2) or 0))} : {self.tables[key]}")
                out.append(f"  {self.v(result)} = arith.index_cast %rows{self.fresh} : index to {m.group(1)}")
                return
            m = re.match(r"^(i\d+) @(__oracle|__external_[-\w.$]+|__input_[-\w.$]+)\.i\d+\((?:i32 (\S+))?\)$", rest)
            if not m:
                raise Refused("call " + rest)
            type_ = m.group(1)
            self.types[result] = type_
            if m.group(2) == "__oracle":
                self.fresh += 1
                at = f"%ix{self.fresh}"
                self.oracles.add(type_)
                out.append(f"  {at} = arith.index_castui {self.operand('i32', m.group(3))} : i32 to index")
                out.append(f"  {self.v(result)} = memref.load %oracle_{type_}[{at}] : memref<{ORACLE}x{type_}>")
            else:
                callee = re.sub(r"[^\w]", "_", m.group(2)[2:]) + "_" + type_
                self.externals.add((callee, type_, m.group(2).startswith("__input_")))
                out.append(f"  {self.v(result)} = call @{callee}() : () -> {type_}")
            return
        if op == "br":
            m = re.match(r"^label %([-\w.$]+)$", rest)
            if m:
                out.append(f"  cf.br {self.edge(label, m.group(1), phi_of)}")
                return
            m = re.match(r"^i1 ([^,]+), label %([-\w.$]+), label %([-\w.$]+)$", rest)
            out.append(f"  cf.cond_br {self.operand('i1', m.group(1))}, "
                       f"{self.edge(label, m.group(2), phi_of)}, {self.edge(label, m.group(3), phi_of)}")
            return
        if op == "switch":
            m = re.match(r"^(i\d+) ([^,]+), label %([-\w.$]+) \[(.*)\]$", rest)
            type_ = m.group(1)
            cases = re.findall(r"i\d+ (-?\d+), label %([-\w.$]+)", m.group(4))
            lines = [f"    default: {self.edge(label, m.group(3), phi_of)}"]
            lines += [f"    {value}: {self.edge(label, target, phi_of)}" for value, target in cases]
            out.append(f"  cf.switch {self.operand(type_, m.group(2))} : {type_}, [\n"
                       + ",\n".join(lines) + "\n  ]")
            return
        if op == "ret":
            out.append("  return")
            return
        if op == "unreachable":
            raise Refused("unreachable")
        raise Refused("instruction " + ins)

    def edge(self, source, target, phi_of):
        phis = phi_of[target]
        if not phis:
            return self.block(target)
        values, types = [], []
        for _, type_, incoming in phis:
            if source not in incoming:
                raise Refused(f"phi in {target} has no value from {source}")
            values.append(self.operand(type_, incoming[source]))
            types.append(type_)
        return f"{self.block(target)}({', '.join(values)} : {', '.join(types)})"

    def emit(self):
        self.rename, self.oracles = {}, set()
        phi_of = {}
        for label, instructions in self.blocks:
            phis = []
            for ins in instructions:
                m = re.match(r"^(%[-\w.$]+) = phi (\S+) (.*)$", ins)
                if not m:
                    continue
                if not INT.match(m.group(2)):
                    raise Refused("phi of type " + m.group(2))
                incoming = {b: v.strip() for v, b in
                            re.findall(r"\[\s*([^,\]]+),\s*%([-\w.$]+)\s*\]", m.group(3))}
                phis.append((m.group(1), m.group(2), incoming))
            phi_of[label] = phis
        body = []
        for i, (label, instructions) in enumerate(self.blocks):
            out = []
            if i:
                args = ", ".join(f"{self.v(n)}: {t}" for n, t, _ in phi_of[label])
                out.append(f"{self.block(label)}({args}):" if args else f"{self.block(label)}:")
            elif phi_of[label]:
                raise Refused("phi in the entry block")
            for ins in instructions:
                self.instruction(out, ins, label, phi_of)
            body.append(out)
        if self.stops:
            body.append(["^stop_signed_overflow:", "  return"])
            self.notes.append(f"signed overflow: {self.stops} add/sub/mul end the run where they overflow")
        if self.memories:
            body.append(["^stop_other_extent:", "  return"])
            self.notes.append(f"allocas: {len(self.memories)} arguments of any contents and of the "
                              f"extent allocated; a run with another extent ends at the alloca")
        text = "\n".join("\n".join(b) for b in body)
        for old, new in self.rename.items():
            text = re.sub(re.escape(old) + r"(?![\w])", new, text)
        params = [(t, self.v(n)) for t, n in self.params] + self.extra_params
        params = [(t, n) for t, n in params if re.search(re.escape(n) + r"(?![\w])", text)]
        args = [f"{n}: {t}" for t, n in params]
        args += [f"%oracle_{t}: memref<{ORACLE}x{t}>" for t in sorted(self.oracles)]
        args += self.memories + self.frames
        args += [f"{marks}: memref<?xi8> {{llvm.noalias}}" for marks in self.marks_arguments]
        if self.unwritten_reads:
            self.notes.append(f"unwritten: {self.unwritten_reads} reads of {len(self.shadows)} memories of main, "
                              f"each a new value where the element was not written")
        constants = []
        for (type_, value), name in sorted(self.constants.items(), key=lambda kv: kv[1]):
            constants.append(f"  {name} = arith.constant {value}" + ("" if type_ == "i1" else f" : {type_}"))
        head = [f"func.func private @{c}() -> {t}" + (" attributes {gg.pure_input}" if pure else "")
                for c, t, pure in sorted(self.externals)]
        head.append(f"func.func @{self.name}({', '.join(args)}) {{")
        return "\n".join(head + constants + self.entry_lines + [text, "}"]) + "\n", len(params)


def convert(path, clang_dir, nondet, keep=None, listed=PURE_INPUTS, overflow="wrap", calls="refuse",
            arrays="memory", out_of_range="access", recursion="refuse", cells="memory",
            allocas="memory", arrays_limit: int = 16, undef="refuse", unwritten="fresh",
            mutual="inline", returns="slice", stack="tabled"):
    base = os.path.splitext(os.path.basename(path))[0]
    name = "wdk_" + re.sub(r"[^\w]", "_", base)
    def clang(std, level=("-O0", "-Xclang", "-disable-O0-optnone"), text=None):
        if text is not None:        # what clang reads in place of the file, under the file's name
            with tempfile.NamedTemporaryFile("w", encoding="latin-1", newline="") as other:
                other.write(text)
                other.flush()
                return clang(std + ["-Xclang", "-remap-file", "-Xclang", f"{path};{other.name}"], level)
        return run([os.path.join(clang_dir, "clang"), "--target=i386-pc-windows-msvc"] + std
                   + (["-fwrapv"] if overflow == "wrap" else []) + list(level) +
                   ["-fno-discard-value-names",
                    "-w", "-include", os.path.join(os.path.dirname(os.path.abspath(__file__)), "prelude.h"),
                    "-S", "-emit-llvm", "-o", "-", path])
    try:
        std = ["-std=gnu89"]
        o0 = clang(std)
    except Refused:
        # gnu89 takes `for (int i ...)` twice in a function for a redefinition; gnu99 does
        # not, and takes an undeclared function as gnu89 does once the error is a warning.
        # Neither has C11's leave to assume that a loop ends.
        std = ["-std=gnu99", "-Wno-error=implicit-function-declaration", "-Wno-error=implicit-int"]
        o0 = clang(std)
    text, back = None, set()
    while found := {n for n in declared_noreturn(o0) if pure_input(n, "", listed)[0]} - back:
        back |= found       # once more after that: what clang had dropped may call another one
        with open(path, encoding="latin-1", newline="") as f:
            text = inputs_return(f.read(), back)
        o0 = clang(std, text=text)
    back -= declared_noreturn(o0)
    taken = OWN_NAMES.search(o0)
    if taken:       # __asm__("rs.no.row"): a call of it would be taken for the end of the run
        raise Refused(f"{taken.group(0)}: a name that has a meaning of its own here (tabled_stack, opt_keeping_ends)")
    outside_main(o0)
    no_volatile(o0)
    # the same file once more, only for where the scope of each local starts and ends
    check_scopes(clang(std, ("-O1", "-Xclang", "-disable-llvm-passes"), text))
    ended = 0
    if calls == "inline":
        defined = len(functions_of(o0)) - 1
        looped, still, merged, returned, stacked = [], [], [], [], []
        if recursion == "loop":
            check_recursive_locals(o0)
            if mutual == "inline":
                o0, merged = merge_mutual(o0, clang_dir)
            o0, looped, still, returned = loop_returns(o0, clang_dir, overflow, returns, stack != "refuse")
            if stack != "refuse":
                for function in still:
                    made, why = (tabled_stack if stack == "tabled" else explicit_stack)(o0, clang_dir, function)
                    stacked.append((function, why))
                    o0 = made or o0
                still = sorted(calls_itself(o0))
        o0, ended = inline_calls(o0, clang_dir, listed)
    prepared, notes = prepare(o0, nondet, listed)
    if back:
        notes.append(f"noreturn: taken out of the declaration of {', '.join(sorted(back))}, on the list of pure inputs")
    if calls == "inline" and (defined or ended):
        notes.append(f"calls: {defined} functions beside main defined in the file, inlined where not "
                     f"recursive; {ended} calls that end the run made a return")
    if calls == "inline" and recursion == "loop" and (looped or still):
        notes.append("recursion: " + "; ".join(
            ([f"{', '.join(looped)} made a loop (LLVM tail call elimination)"] if looped else [])
            + ([f"{', '.join(still)} still calls itself"] if still else [])))
    if calls == "inline" and recursion == "loop" and merged:
        notes.append("mutual recursion: " + ", ".join(f"{gone} put in place of its calls, in {kept}"
                                                      for kept, gone in merged))
    for function, how, sites, dropped, ending, read in (returned if calls == "inline" and recursion == "loop" else []):
        notes.append(f"recursion returns ({how}): {function} returns the result of its {sites} call(s) to itself"
                     + (f"; {dropped} operation(s) after them dropped" if how == "slice" else "")
                     + (f", {ending} of them where a run can end (main ends after the call whatever happens)"
                        if ending else "")
                     + ("" if how != "slice" else "; main reads the result only to choose how it ends" if read
                        else "; nothing reads the result"))
    for function, why in (stacked if calls == "inline" and recursion == "loop" else []):
        notes.append(f"{stack} stack: {function} " + (f"left as it is, {why}" if why else
                     "made one loop, the calls that have not come back and those that have in a table"
                     if stack == "tabled" else
                     f"made one loop with its calls on a stack of 2^{STACK_BITS} frames"))
    import types
    done = types.SimpleNamespace(stdout=None)     # as subprocess.run's result, which the passes below read
    done.stdout, unwritten_loads = promote_locals(prepared, clang_dir, unwritten)
    if cells == "typed":
        typed, made = typed_cells(done.stdout)
        if made:
            notes.append(f"cells: {made} alloca of bytes, each only read and written as one integer "
                         f"of its size, made locals")
            promoted, more = promote_locals(typed, clang_dir, unwritten, "opt (after --cells=typed)")
            done = types.SimpleNamespace(stdout=promoted)
            unwritten_loads += more
    arguments = ()
    if allocas == "arguments":
        offsets, arguments, forwarded = offset_pointers(done.stdout)
        made = len(arguments)
        if made:
            notes.append(f"allocas: {made} of a number of bytes that is not a constant made arguments, "
                         f"pointers into them offsets; a store forwarded to {forwarded} loads")
            # mem2reg where a store was forwarded through a cell (%shd.N), which it makes a value
            done = subprocess.run([os.path.join(clang_dir, "opt"), "-S",
                                   "-passes=mem2reg" if "%shd." in offsets else "-passes=verify", "-o", "-"],
                                  input=offsets, capture_output=True, text=True)
            if done.returncode != 0:
                raise Refused("opt (after --allocas=arguments): " + done.stderr[:400])
    if arrays == "scalars":
        scalars, made, tests = scalar_arrays(done.stdout, arrays_limit, out_of_range, unwritten)
        if made:
            notes.append(f"arrays: {made} of {arrays_limit} elements at most made locals; {tests} accesses by an "
                         f"index that is not a constant, each behind a test of its range"
                         + (", out of which the run ends" if out_of_range == "stop" else ""))
            done = subprocess.run([os.path.join(clang_dir, "opt"), "-S", "-passes=mem2reg", "-o", "-"],
                                  input=scalars, capture_output=True, text=True)
            if done.returncode != 0:
                raise Refused("opt (after --arrays=scalars): " + done.stderr[:400])
    if keep:
        with open(os.path.join(keep, base + ".ll"), "w") as f:
            f.write(done.stdout)
    if unwritten_loads:
        notes.append(f"unwritten: {unwritten_loads} loads of locals that a run may reach before a store, "
                     f"each a new value where the local was not written")
    emitter = Emitter(name, done.stdout, notes, overflow, arguments, undef, unwritten)
    text, params = emitter.emit()
    if emitter.tables:
        # read by cycle.py: these say nothing of where the run of the C program starts
        rows = sum(type_.count("?") for type_ in emitter.tables.values())
        notes.append(f"tables: {len(emitter.tables)} memory arguments "
                     + (f"with {rows} dimensions of rows " if rows != len(emitter.tables) else "") + "are the tables of a tabled stack, "
                     f"of any contents and any number of rows, and no memory of the program")
    return name, text, notes, params


def promote(mlir_opt, text):
    """mlir-opt --mem2reg: a memref.alloca of one element that is only loaded and stored
    becomes block arguments. What LLVM's mem2reg leaves in memory and this converter then
    writes as such a cell: a global (the program is one function, so the global is a local
    of it), and a local read through a volatile lvalue (written here as a plain load).

    A file with a cell that is read before it is written is returned as it was, with None:
    mem2reg gives such a read the value ub.poison, which the termination tool refuses,
    while a load of the unwritten cell is a read it models (st_misc.c: two struct fields
    that nothing initialises)."""
    done = subprocess.run([mlir_opt, "--mem2reg"], input=text, capture_output=True, text=True)
    if done.returncode != 0:
        raise Refused("mlir-opt: " + done.stderr[:400])
    if "ub.poison" in done.stdout:
        return None
    rows = f"arith.constant {1 << STACK_BITS} : index"      # what a table of tabled_stack asks of the index type
    if rows in text and rows not in done.stdout:
        raise Refused("mlir-opt: it dropped the number of rows that a table has to be able to have")
    return done.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clang-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--nondet", choices=["call", "oracle"], default="call")
    ap.add_argument("--pure-input", action="append", default=[], metavar="NAME",
                    help="one more function without a body that returns any value and does "
                         "nothing else, whatever its arguments, beside nondet (a claim about "
                         "NAME that nothing checks; the arguments are not passed on); only "
                         "with --nondet=call. NAME* is every name that begins so: "
                         "'__VERIFIER_nondet_*' for SV-COMP tasks, whose rules say it of them")
    ap.add_argument("--signed-overflow", choices=["wrap", "stop"], default="wrap",
                    help="wrap: signed arithmetic wraps (-fwrapv), the benchmark's semantics. "
                         "stop: a run ends where a signed add, sub or mul overflows, which C "
                         "leaves undefined (for programs whose answer is given for the runs "
                         "with no overflow)")
    ap.add_argument("--calls", choices=["refuse", "inline"], default="refuse",
                    help="refuse: a call to a function the file defines is refused. inline: its "
                         "body is put in its place (LLVM's inliner; a recursive function is still "
                         "refused), and a call that ends the run (abort, exit, _Exit, __assert_fail, and a "
                         "function that only calls one of them) is main's return; a call to any other "
                         "function declared noreturn is refused, unless it is a pure input (it returns)")
    ap.add_argument("--recursion", choices=["refuse", "loop"], default="refuse",
                    help="with --calls=inline. refuse: a function that calls itself is not inlined, "
                         "and its call is refused. loop: it is first given to LLVM's tail call "
                         "elimination; where that leaves no call to itself it is a loop, and inlined")
    ap.add_argument("--mutual-recursion", choices=["refuse", "inline"], default="inline",
                    help="with --recursion=loop. refuse: two functions that call each other are left "
                         "as they are, and the call is refused. inline (the default): where the two are "
                         "the whole of their cycle of calls and neither calls itself, one is put in place "
                         "of its calls (LLVM's always-inline pass), and the other is then a function "
                         "that calls itself")
    ap.add_argument("--recursion-stack", choices=["refuse", "explicit", "tabled"], default="tabled",
                    help="with --recursion=loop, for a function that still calls itself after it. refuse: its "
                         "call stays, and is refused. explicit: the function is made one loop that keeps its "
                         "calls (where each goes on, and the values needed there) on a stack of its own. "
                         "tabled (the default): and the calls that have returned, with their values, so that none is made "
                         "twice; a call inside of itself starts itself again. The arguments of the function are "
                         "integers of 32 bits together at most, for tabled of 64")
    ap.add_argument("--recursion-returns", choices=["keep", "forward", "slice"], default="slice",
                    help="with --recursion=loop, for a function tail call elimination left calling "
                         "itself. keep: nothing more. forward: where after each call to itself it "
                         "only passes the call's result on to its return, the call is made its last "
                         "act. slice (the default): also where it returns another value, and no caller "
                         "reads what it returns, or main does so only to choose how it ends "
                         "(return_calls says what else is asked)")
    ap.add_argument("--arrays", choices=["memory", "scalars"], default="memory",
                    help="memory: an array is a memref. scalars: an array of --arrays-limit integers "
                         "at most that main only reads and writes by index (a local, or a global of "
                         "the file) is that many locals; an index that is not a constant is tested, "
                         "and out of its range the access stays an access out of range")
    def elements(text):
        try:
            n = int(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f"{text!r} is not a number of elements")
        if n <= 0:
            raise argparse.ArgumentTypeError(f"{n} is not a number of elements: it has to be 1 or more")
        return n
    ap.add_argument("--arrays-limit", type=elements, default=16, metavar="N",
                    help="with --arrays=scalars, the most elements of an array that is made locals "
                         "(default: %(default)s). An access by an index that is not a constant is "
                         "written as a test of each element, so the program grows with N")
    ap.add_argument("--out-of-range", choices=["access", "stop"], default="access",
                    help="with --arrays=scalars, an index out of its range. access: the access is "
                         "written as it was, out of range. stop: the run ends there (not the same "
                         "program: C leaves such a run undefined)")
    ap.add_argument("--cells", choices=["memory", "typed"], default="memory",
                    help="memory: `alloca` of a number of bytes is a memref of bytes. typed: where "
                         "it is the size of an integer and main only loads and stores that integer "
                         "at it, it is a local of that type")
    ap.add_argument("--allocas", choices=["memory", "arguments"], default="memory",
                    help="memory: `alloca` of a number of bytes that is not a constant is refused. "
                         "arguments: it is an argument of the function, a memory of any contents; "
                         "pointers into it are offsets, and a store is forwarded to the loads it "
                         "reaches (offset_pointers)")
    ap.add_argument("--unwritten", choices=["fresh", "fixed"], default="fresh",
                    help="what a local or a memory of main holds where the program has not written it. "
                         "fresh: each read is a new value, until a store. fixed: any value, the same at "
                         "every read (one parameter, or the contents of an argument): a compatibility "
                         "mode, never chosen unless given here; C does not promise that two reads agree "
                         "(see README.md). Not for SV-COMP tasks")
    ap.add_argument("--undef", choices=["refuse", "parameter"], default="refuse",
                    help="refuse: a file with an undef or poison value in main is refused (each use "
                         "of undef may see another value, and a branch on it is undefined). "
                         "parameter: a compatibility mode for this benchmark only, never chosen "
                         "unless given here: each is one more parameter, one value for the whole "
                         "run (the reading of its sources, whose locals are read before they are "
                         "written, \"// nondet\", and how its files here were made). Not for "
                         "SV-COMP tasks: see README.md for what it does not say of a program")
    ap.add_argument("--keep-ll")
    ap.add_argument("--mlir-opt", help="path of mlir-opt: every converted file is passed through "
                                       "its --mem2reg (see promote)")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.keep_ll:
        os.makedirs(a.keep_ll, exist_ok=True)
    failed = 0
    listed = tuple(PURE_INPUTS) + tuple(a.pure_input)
    with open(os.path.join(a.out, "conversion.tsv"), "w") as log:
        log.write("file\tfunction\tstatus\tparameters\tnotes\n")
        for path in sorted(a.files):
            base = os.path.splitext(os.path.basename(path))[0]
            try:
                name, text, notes, params = convert(path, a.clang_dir, a.nondet, a.keep_ll, listed,
                                                      a.signed_overflow, a.calls, a.arrays,
                                                      a.out_of_range, a.recursion, a.cells,
                                                      a.allocas, a.arrays_limit, a.undef, a.unwritten,
                                                      mutual=a.mutual_recursion, returns=a.recursion_returns,
                                                      stack=a.recursion_stack)
                made = f"// {os.path.basename(path)}: made by convert.py --nondet={a.nondet}"
                made += "".join(f" --pure-input={n}" for n in a.pure_input)
                if a.signed_overflow != "wrap":
                    made += f" --signed-overflow={a.signed_overflow}"
                if a.calls != "refuse":
                    made += f" --calls={a.calls}"
                if a.recursion != "refuse":
                    made += f" --recursion={a.recursion}"
                if a.recursion == "loop" and a.mutual_recursion != "refuse":    # without it, it says nothing
                    made += f" --mutual-recursion={a.mutual_recursion}"
                if a.recursion == "loop" and a.recursion_returns != "keep":     # nor does this
                    made += f" --recursion-returns={a.recursion_returns}"
                if a.recursion == "loop" and a.recursion_stack != "refuse":     # nor this
                    made += f" --recursion-stack={a.recursion_stack}"
                if a.arrays != "memory":
                    made += f" --arrays={a.arrays}"
                    if a.arrays_limit != 16:
                        made += f" --arrays-limit={a.arrays_limit}"
                    if a.out_of_range != "access":
                        made += f" --out-of-range={a.out_of_range}"
                if a.cells != "memory":
                    made += f" --cells={a.cells}"
                if a.allocas != "memory":
                    made += f" --allocas={a.allocas}"
                if a.undef != "refuse":
                    made += f" --undef={a.undef}"
                if a.unwritten != "fresh":
                    made += f" --unwritten={a.unwritten}"
                away = re.search(r"\[%(ix\d+|c_index_(?!0\])\w+)\] : memref<1x", text)
                if a.mlir_opt and away:
                    # mem2reg takes every access to a memory of one element for an access to
                    # that element: one at an index that is not a constant, or not 0, would lose its range.
                    notes = notes + ["mem2reg: not applied, a cell is accessed at an index that is not "
                                     + ("a constant" if away.group(1).startswith("ix") else "0")]
                elif a.mlir_opt:
                    cells = len(re.findall(r"= memref\.alloca\(", text))
                    promoted = promote(a.mlir_opt, text)
                    if promoted is None:
                        notes = notes + ["mem2reg: not applied, a cell is read before it is written"]
                    else:
                        left = len(re.findall(r"= memref\.alloca\(", promoted))
                        text = promoted
                        made += ", then mlir-opt --mem2reg"
                        if cells != left:
                            notes = notes + [f"mem2reg: {cells - left} of {cells} memref.alloca promoted"]
                with open(os.path.join(a.out, base + ".mlir"), "w") as f:
                    f.write(made + "\n" + text)
                log.write(f"{base}\t{name}\tconverted\t{params}\t{'; '.join(notes)}\n")
            except Refused as e:
                failed += 1
                log.write(f"{base}\t\trefused\t\t{str(e).splitlines()[0]}\n")
                print(f"refused {base}: {e}", file=sys.stderr)
    print(f"{len(a.files) - failed} converted, {failed} refused")


if __name__ == "__main__":
    main()
