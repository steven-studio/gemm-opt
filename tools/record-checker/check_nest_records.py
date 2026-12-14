#!/usr/bin/env python3
"""An independent check of the in-bounds claim of gemm-opt's nest records.

    check_nest_records.py RECORDS.json --mlir INPUT.mlir [--certificate VerifiedRules.inc]
    check_nest_records.py RECORDS.json --record-only
    check_nest_records.py --self-test

This script shares no code with gemm-opt. It reads a file of records (generalized-gemm-nest/2)
as JSON and, for every nest whose record claims `gemm.dynamic_bounds.in_bounds` PROVEN, decides
by itself whether the claim holds. It imports the standard library only and asks no solver.

The claim, as the record states it (in_bounds.holds_for), at the index width w of the record's
binding, in the wrapping arithmetic of w bits:

    for every value of the parameters a level runs to that is at least 1 as a signed value,
    every value of every other symbol, such that every conjunct of runtime_guard holds
    (extent >=u constant + sum of coefficient * symbol), and every value of the three levels
    with 0 <= level < upper:  every subscript of C, A and B is <u the extent of its root.

How it is decided (integer_check): in exact integers, which Python has without a limit. A level
takes 0 .. upper - 1 and upper is at most 2^(w-1) - 1, so a subscript b + sum a_l * level_l has

    least        L = b     + the sum over a_l < 0 of a_l * (upper_l - 1)
    greatest + 1 H = b + 1 + the sum over a_l > 0 of a_l * (upper_l - 1)

both affine in the parameters. The claim follows when, over the box of the parameters' ranges
(an affine form has its extremes at corners), L >= 0, and H <= extent: by the root's type, or
by a conjunct G of the guard on that extent with 0 <= G < 2^w (so the guard's unsigned
comparison is the comparison of integers) and G - H >= 0. Then the subscript's value in
integers is in [0, extent), which is below 2^w, and the wrapped value is that value. These are
sufficient conditions: a claim they do not show is REJECTED, true or not.

How the decision is itself checked (brute_check): the claim's definition, run as written, with
wrapping arithmetic and unsigned comparisons, at every value of the symbols and levels of a
small width. At an index width of 8 bits or fewer that is the claim itself. At a wider one the
same record is replayed at the least width its constants fit, and wherever integer_check
accepts there, the enumeration must find no counterexample. --self-test does the same on
random claims. A disagreement is a failure of this script, reported as such.

With --mlir the levels and the subscripts are read off the input by a reader of its own
(read_nest) and compared with the record's: the record's closed forms are then not taken on
its word. The reader reads one shape only (three perfectly nested affine.for or scf.for from 0
by 1, the accesses in the innermost body, subscripts affine in the counters) and refuses
anything else; --record-only says that this comparison is not wanted.

What is NOT checked here, and is said in the output: the record's status, the ordered fold,
Theorem 13 and the views' proofs (the checkers' claims), and `rule_rewrites`.

Exit status: 0 when no claim is rejected, 1 when one is, 2 for a file that cannot be read.
"""
import argparse
import itertools
import json
import random
import re
import sys

VIEWS = ("C", "A", "B")
BRUTE_LIMIT = 2_000_000


class Reject(Exception):
    """A claim that is not confirmed, or a record that cannot be read as one."""


# ----------------------------------------------------------------------------------------
# Affine forms over symbols. A symbol is ("arg", n) or ("ext", root, dimension).
# ----------------------------------------------------------------------------------------

def sym_text(sym):
    if sym[0] == "arg":
        return "argument %d" % sym[1]
    return "extent %d of root %d" % (sym[2], sym[1])


class Form:
    def __init__(self, const=0, terms=None):
        self.const = const
        self.terms = {s: c for s, c in (terms or {}).items() if c != 0}

    def plus(self, other, sign=1):
        terms = dict(self.terms)
        for s, c in other.terms.items():
            terms[s] = terms.get(s, 0) + sign * c
        return Form(self.const + sign * other.const, terms)

    def extreme(self, ranges, least):
        """The least (or greatest) value over the box `ranges`, in exact integers."""
        value = self.const
        for s, c in self.terms.items():
            lo, hi = ranges[s]
            value += c * (lo if (c > 0) == least else hi)
        return value

    def at(self, values):
        return self.const + sum(c * values[s] for s, c in self.terms.items())

    def text(self):
        parts = [("%d * " % c if c != 1 else "") + sym_text(s) for s, c in sorted(self.terms.items())]
        if self.const != 0 or not parts:
            parts.append(str(self.const))
        return " + ".join(parts)


# ----------------------------------------------------------------------------------------
# The claim, as data.
# ----------------------------------------------------------------------------------------

class Dim:
    def __init__(self, view, root, dimension, const, coeffs):
        self.view, self.root, self.dimension = view, root, dimension
        self.const = const
        self.coeffs = {l: a for l, a in coeffs.items() if a != 0}  # level -> coefficient

    def where(self):
        return "dimension %d of the view of %s" % (self.dimension, self.view)


class Claim:
    def __init__(self, width, uppers, fixed, dims, guards):
        self.width = width
        self.uppers = uppers  # per level: ("const", v) or ("sym", symbol)
        self.fixed = fixed    # (root, dimension) -> the extent the root's type fixes, or None
        self.dims = dims
        self.guards = guards  # [(root, dimension, Form)]

    def ranges(self, width=None):
        """The box of the symbols at a width: a parameter a level runs to is 1 .. 2^(w-1)-1, an
        extent the type fixes is that value, any other symbol is any unsigned value."""
        w = self.width if width is None else width
        ranges = {}
        symbols = set()
        for _, _, form in self.guards:
            symbols.update(form.terms)
        for kind, value in self.uppers:
            if kind == "sym":
                symbols.add(value)
        for key in self.fixed:
            symbols.add(("ext",) + key)
        for s in symbols:
            ranges[s] = (0, 2 ** w - 1)
        for kind, value in self.uppers:
            if kind == "sym":
                ranges[value] = (1, 2 ** (w - 1) - 1)
        for (root, dimension), extent in self.fixed.items():
            if extent is not None:
                s = ("ext", root, dimension)
                if s in ranges and ranges[s] == (1, 2 ** (w - 1) - 1) and not 1 <= extent <= 2 ** (w - 1) - 1:
                    raise Reject("a level runs to %s, which its type fixes at %d: no value of the run"
                                 % (sym_text(s), extent))
                ranges[s] = (extent, extent)
        return ranges


def bounds_of(claim, dim):
    """(L, H): the least subscript and the greatest plus one, as forms of the parameters."""
    low, high = Form(dim.const), Form(dim.const + 1)
    for level, a in dim.coeffs.items():
        if not 0 <= level < len(claim.uppers):
            raise Reject("%s reads level %d, and the nest has %d" % (dim.where(), level, len(claim.uppers)))
        kind, value = claim.uppers[level]
        # a * (upper - 1)
        span = Form(a * (value - 1)) if kind == "const" else Form(-a, {value: a})
        if a > 0:
            high = high.plus(span)
        else:
            low = low.plus(span)
    return low, high


def integer_check(claim, dim, width=None, use_guards=True):
    """Raises Reject unless the subscript is shown inside its root at every value. Returns how."""
    w = claim.width if width is None else width
    smax = 2 ** (w - 1) - 1
    for level in dim.coeffs:
        if 0 <= level < len(claim.uppers):
            kind, value = claim.uppers[level]
            if kind == "const" and not 1 <= value <= smax:
                raise Reject("level %d runs to the constant %d, which is not in [1, %d]" % (level, value, smax))
    ranges = claim.ranges(w)
    low, high = bounds_of(claim, dim)
    least = low.extreme(ranges, least=True)
    if least < 0:
        raise Reject("%s may be below 0: its least subscript, %s, is %d at some value of the run"
                     % (dim.where(), low.text(), least))
    key = (dim.root, dim.dimension)
    if key not in claim.fixed:
        raise Reject("%s is of root %d, which has no such dimension" % (dim.where(), dim.root))
    fixed = claim.fixed[key]
    most = high.extreme(ranges, least=False)
    if fixed is not None and most <= fixed:
        return "the root's type (%d)" % fixed
    tried = []
    for root, dimension, guard in (claim.guards if use_guards else []):
        if (root, dimension) != key:
            continue
        # The guard compares as unsigned values of w bits: it says what it reads only when its
        # right-hand side is such a value at every value of the run.
        if guard.extreme(ranges, least=True) < 0 or guard.extreme(ranges, least=False) > 2 ** w - 1:
            tried.append("the conjunct >= %s may wrap at %d bits" % (guard.text(), w))
            continue
        slack = guard.plus(high, sign=-1).extreme(ranges, least=True)
        if slack >= 0:
            return "the conjunct >= %s" % guard.text()
        tried.append("the conjunct >= %s is short of the greatest subscript plus one, %s, by %d"
                     % (guard.text(), high.text(), -slack))
    raise Reject("%s is not kept below %s: its greatest subscript plus one is %s, as much as %d%s"
                 % (dim.where(), sym_text(("ext",) + key), high.text(), most,
                    "".join("; " + t for t in tried) if tried
                    else "; the root's type fixes no such extent and no conjunct of the guard is on it"))


def brute_check(claim, dim, width, limit=BRUTE_LIMIT):
    """The claim's definition for one subscript, run at every value of `width` bits. Returns
    None when it holds, a counterexample as text when it does not, and "skipped: ..." when the
    values are more than `limit` or a constant of the claim is no value of the width."""
    mod, smax = 2 ** width, 2 ** (width - 1) - 1
    key = (dim.root, dim.dimension)
    extent = ("ext",) + key
    # The symbols the subscript depends on, and those of the guards on its extent.
    symbols = []

    def need(s):
        if s[0] == "ext" and claim.fixed.get(s[1:]) is not None:
            return
        if s not in symbols:
            symbols.append(s)

    for level in dim.coeffs:
        kind, value = claim.uppers[level]
        if kind == "sym":
            need(value)
        elif not 1 <= value <= smax:
            return "skipped: level %d runs to %d, no value of %d bits" % (level, value, width)
    mine = [g for g in claim.guards if (g[0], g[1]) == key]
    for _, _, form in mine:
        for s in form.terms:
            need(s)
    need(extent)
    for (root, dimension), value in claim.fixed.items():
        if value is not None and value >= mod:
            return "skipped: an extent of %d is no value of %d bits" % (value, width)
    parameters = {value for kind, value in claim.uppers if kind == "sym"}
    spaces = [range(1, smax + 1) if s in parameters else range(mod) for s in symbols]
    levels = sorted(dim.coeffs)
    points = 1
    for space in spaces:
        points *= len(space)
    points *= smax ** len(levels)
    if points > limit:
        return "skipped: %d values at %d bits" % (points, width)

    def value_of(s, values):
        if s[0] == "ext" and claim.fixed.get(s[1:]) is not None:
            return claim.fixed[s[1:]]
        return values[s]

    # Every conjunct all of whose symbols have a value here: the others only narrow the premise.
    known = set(symbols)
    conjuncts = []
    for root, dimension, form in claim.guards:
        left = ("ext", root, dimension)
        every = [left] + list(form.terms)
        if all(s in known or (s[0] == "ext" and claim.fixed.get(s[1:]) is not None) for s in every):
            conjuncts.append((left, form))
    for assignment in itertools.product(*spaces):
        values = dict(zip(symbols, assignment))
        holds = True
        for left, form in conjuncts:
            right = (form.const + sum(c * value_of(s, values) for s, c in form.terms.items())) % mod
            if value_of(left, values) < right:
                holds = False
                break
        if not holds:
            continue
        uppers = []
        for level in levels:
            kind, value = claim.uppers[level]
            uppers.append(value if kind == "const" else value_of(value, values))
        size = value_of(extent, values)
        for at in itertools.product(*[range(u) for u in uppers]):
            index = (dim.const + sum(dim.coeffs[l] * v for l, v in zip(levels, at))) % mod
            if index >= size:
                return "at %d bits, with %s and levels %s, the subscript is %d and the extent %d" % (
                    width, ", ".join("%s = %d" % (sym_text(s), v) for s, v in values.items()) or "no symbol",
                    ", ".join("%d = %d" % (l, v) for l, v in zip(levels, at)) or "none", index, size)
    return None


def replay_width(claim):
    """The least width from 4 to 8 bits whose signed values hold every constant of the claim."""
    constants = [abs(d.const) for d in claim.dims] + [abs(a) for d in claim.dims for a in d.coeffs.values()]
    constants += [v for v in claim.fixed.values() if v is not None]
    constants += [value for kind, value in claim.uppers if kind == "const"]
    for _, _, form in claim.guards:
        constants += [abs(form.const)] + [abs(c) for c in form.terms.values()]
    for width in range(4, 9):
        if all(c <= 2 ** (width - 1) - 1 for c in constants):
            return width
    return None


# ----------------------------------------------------------------------------------------
# A claim from a record. Every field read is required: a record that lacks one is rejected.
# ----------------------------------------------------------------------------------------

def get(obj, key, kind, where):
    if not isinstance(obj, dict) or key not in obj:
        raise Reject("the record has no `%s.%s`" % (where, key))
    value = obj[key]
    # A bool is an int in Python, and no integer of a record.
    if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        raise Reject("`%s.%s` of the record is no %s" % (where, key, kind.__name__))
    return value


def extents_of_type(text):
    match = re.fullmatch(r"memref<((?:(?:\?|\d+)x)*)([A-Za-z_][\w]*)>", text.replace(" ", ""))
    if not match:
        raise Reject("the root's type `%s` is no memref type this script reads" % text)
    return [None if e == "?" else int(e) for e in match.group(1).split("x")[:-1]]


def symbol_of_term(term, where):
    source = get(term, "source", str, where)
    if source == "argument":
        return ("arg", get(term, "argument", int, where))
    if source == "extent":
        return ("ext", get(term, "root", int, where), get(term, "dimension", int, where))
    raise Reject("a term of `%s` has the source `%s`" % (where, source))


def parse_guard_text(text):
    """`extent D of root R >= [c * ]symbol + ... + constant`, as (root, dimension, Form)."""
    match = re.fullmatch(r"extent (\d+) of root (\d+) >= (.+)", text)
    if not match:
        return None
    form = Form()
    for sign, part in re.findall(r"(^| \+ | - )((?:(?! \+ | - ).)+)", match.group(3)):
        factor = -1 if sign == " - " else 1
        term = re.fullmatch(r"(?:(-?\d+) \* )?(?:argument (\d+)|extent (\d+) of root (\d+))", part)
        if term:
            c = factor * int(term.group(1) or 1)
            s = ("arg", int(term.group(2))) if term.group(2) else ("ext", int(term.group(4)), int(term.group(3)))
            form = form.plus(Form(0, {s: c}))
        elif re.fullmatch(r"-?\d+", part):
            form = form.plus(Form(factor * int(part)))
        else:
            return None
    return int(match.group(2)), int(match.group(1)), form


def claim_of_record(function, nest):
    """(claim, bounds): the in-bounds claim of a nest's record and its `dynamic_bounds`."""
    width = get(get(nest, "binding", dict, "nest"), "index_width", int, "binding")
    if not 2 <= width <= 64:
        raise Reject("the record's index width is %d" % width)
    gemm = get(nest, "gemm", dict, "nest")
    bounds = get(gemm, "dynamic_bounds", dict, "gemm")

    fixed = {}
    for number, root in enumerate(get(function, "roots", list, "function")):
        if get(root, "root", int, "roots[]") != number:
            raise Reject("root %d of the record's function is numbered %s" % (number, root.get("root")))
        for d, extent in enumerate(extents_of_type(get(root, "type", str, "roots[]"))):
            fixed[(number, d)] = extent

    levels = get(gemm, "levels", list, "gemm")
    if len(levels) != 3:
        raise Reject("the record has %d levels, and the claim is of three" % len(levels))
    parametric = get(gemm, "parametric_extents", list, "gemm")
    uppers = []
    for number, level in enumerate(levels):
        where = "gemm.levels[%d]" % number
        if get(level, "lower", int, where) != 0 or get(level, "descending", bool, where):
            raise Reject("level %d of the record is no ascending loop from 0" % number)
        if level.get("stride", 1) != 1:
            raise Reject("level %d of the record has the stride %s" % (number, level.get("stride")))
        upper = level.get("upper")
        if isinstance(upper, int) and not isinstance(upper, bool):
            uppers.append(("const", upper))
            continue
        entries = [e for e in parametric if isinstance(e, dict) and e.get("level") == number]
        if len(entries) != 1:
            raise Reject("level %d of the record has no constant upper bound and %d parametric extents"
                         % (number, len(entries)))
        extent, where = entries[0], "gemm.parametric_extents[level %d]" % number
        lower_form = get(extent, "lower_form", dict, where)
        upper_form = get(extent, "upper_form", dict, where)
        parameters = get(upper_form, "parameters", list, where + ".upper_form")
        if (not get(extent, "affine", bool, where) or "level_bounds" in extent or
                get(lower_form, "constant", int, where) != 0 or get(lower_form, "parameters", list, where) or
                get(upper_form, "constant", int, where) != 0 or len(parameters) != 1 or
                get(parameters[0], "coefficient", int, where) != 1):
            raise Reject("level %d of the record runs neither to a constant nor to one parameter taken once"
                         % number)
        uppers.append(("sym", symbol_of_term(parameters[0], where + ".upper_form.parameters")))

    views = get(gemm, "views", dict, "gemm")
    dims = []
    for name in VIEWS:
        view, where = get(views, name, dict, "gemm.views"), "gemm.views." + name
        if not get(view, "proved", bool, where) or view.get("affine") is not True:
            raise Reject("the view of %s has no proved affine closed form" % name)
        root = get(get(view, "root", dict, where), "root", int, where + ".root")
        dimensions = get(view, "dimensions", list, where)
        if sum(1 for key in fixed if key[0] == root) != len(dimensions):
            raise Reject("the view of %s has %d dimensions, and root %d has another rank" % (name, len(dimensions), root))
        for d, dimension in enumerate(dimensions):
            at = "%s.dimensions[%d]" % (where, d)
            if not get(dimension, "affine", bool, at) or get(dimension, "parameters", list, at):
                raise Reject("dimension %d of the view of %s is no affine form of the levels alone" % (d, name))
            coeffs = {}
            for term in get(dimension, "levels", list, at):
                level = get(term, "level", int, at + ".levels")
                coeffs[level] = coeffs.get(level, 0) + get(term, "coefficient", int, at + ".levels")
            dims.append(Dim(name, root, d, get(dimension, "constant", int, at), coeffs))

    guards = []
    for number, guard in enumerate(get(bounds, "runtime_guard", list, "gemm.dynamic_bounds")):
        where = "gemm.dynamic_bounds.runtime_guard[%d]" % number
        if get(guard, "kind", str, where) != "extent_at_least":
            raise Reject("a conjunct of the runtime guard is of the kind `%s`" % guard["kind"])
        form = Form(get(guard, "constant", int, where))
        for term in get(guard, "parameters", list, where):
            form = form.plus(Form(0, {symbol_of_term(term, where): get(term, "coefficient", int, where)}))
        root, dimension = get(guard, "root", int, where), get(guard, "dimension", int, where)
        if (root, dimension) not in fixed:
            raise Reject("a conjunct of the runtime guard is on extent %d of root %d, which the function has not"
                         % (dimension, root))
        # What the record prints of the conjunct is what its numbers say.
        said = parse_guard_text(get(guard, "text", str, where))
        if said is None or (said[0], said[1]) != (root, dimension) or said[2].const != form.const or \
                said[2].terms != form.terms:
            raise Reject("conjunct %d of the runtime guard prints `%s`, and its fields say `%s >= %s`"
                         % (number, guard["text"], sym_text(("ext", root, dimension)), form.text()))
        guards.append((root, dimension, form))
    return Claim(width, uppers, fixed, dims, guards), bounds


# ----------------------------------------------------------------------------------------
# The nest, read off the input. One shape; anything else is refused.
# ----------------------------------------------------------------------------------------

def parse_affine(text, values):
    """A sum of terms `c`, `%v`, `c * %v`, `%v * c`, as (constant, {level: coefficient}).
    `values` maps a name to ("level", l) or ("const", c)."""
    const, coeffs = 0, {}
    tokens = re.findall(r"%[\w.$-]+|\d+|[-+*]", text)
    if "".join(tokens) != text.replace(" ", ""):
        raise Reject("the nest reader does not read the subscript `%s`" % text.strip())
    pos, sign = 0, 1
    if not tokens:
        raise Reject("an empty subscript")
    while pos < len(tokens):
        if tokens[pos] in "+-":
            sign = sign if tokens[pos] == "+" else -sign
            pos += 1
            continue
        factor, level = 1, None
        while True:
            if pos >= len(tokens) or tokens[pos] in "+-*":
                raise Reject("the nest reader does not read the subscript `%s`" % text.strip())
            token = tokens[pos]
            pos += 1
            if token.startswith("%"):
                if token[1:] not in values:
                    raise Reject("the subscript `%s` reads %s, neither a counter nor a constant" % (text.strip(), token))
                kind, value = values[token[1:]]
                if kind == "const":
                    factor *= value
                elif level is None:
                    level = value
                else:
                    raise Reject("the subscript `%s` is not affine" % text.strip())
            else:
                factor *= int(token)
            if pos < len(tokens) and tokens[pos] == "*":
                pos += 1
                continue
            break
        if level is None:
            const += sign * factor
        else:
            coeffs[level] = coeffs.get(level, 0) + sign * factor
        sign = 1
        if pos < len(tokens) and tokens[pos] not in "+-":
            raise Reject("the nest reader does not read the subscript `%s`" % text.strip())
    return const, {l: a for l, a in coeffs.items() if a != 0}


def read_nest(source, name):
    """The one nest of function `name`: its roots' types, the three levels' upper bounds and the
    accesses of the innermost body, each (root, [(constant, {level: coefficient})])."""
    start = re.search(r"func\.func\s+@%s\s*\(" % re.escape(name), source)
    if not start:
        raise Reject("the input has no function @%s" % name)
    depth, end = 1, start.end()
    while depth:
        if end >= len(source):
            raise Reject("the arguments of @%s do not end" % name)
        depth += {"(": 1, ")": -1}.get(source[end], 0)
        end += 1
    arguments, roots, scalars = source[start.end():end - 1], {}, {}
    root_types = []
    for number, match in enumerate(re.finditer(r"%([\w.$-]+)\s*:\s*((?:memref<[^>]*>)|[\w]+)\s*(?:\{[^}]*\})?\s*(?:,|$)",
                                                arguments.strip())):
        if match.group(2).startswith("memref"):
            roots[match.group(1)] = len(root_types)
            root_types.append(match.group(2))
        else:
            scalars[match.group(1)] = number
    body_start = source.index("{", end) + 1
    depth, pos = 1, body_start
    while depth:
        if pos >= len(source):
            raise Reject("the body of @%s does not end" % name)
        depth += {"{": 1, "}": -1}.get(source[pos], 0)
        pos += 1
    lines = [re.sub(r"//.*", "", line).strip() for line in source[body_start:pos - 1].split("\n")]

    values, uppers, accesses, open_loops, closed = {}, [], [], 0, False
    for line in [l for l in lines if l]:
        constant = re.fullmatch(r"%([\w.$-]+) = arith\.constant (-?\d+) : index", line)
        loop = (re.fullmatch(r"affine\.for %([\w.$-]+) = (0) to (%[\w.$-]+|\d+) \{", line) or
                re.fullmatch(r"scf\.for %([\w.$-]+) = (%[\w.$-]+) to (%[\w.$-]+) step (%[\w.$-]+) \{", line))
        load = re.fullmatch(r"%[\w.$-]+ = (?:affine|memref)\.load %([\w.$-]+)\[(.*)\] : memref<[^>]*>", line)
        store = re.fullmatch(r"(?:affine|memref)\.store %[\w.$-]+, %([\w.$-]+)\[(.*)\] : memref<[^>]*>", line)
        if constant and open_loops == 0:
            values[constant.group(1)] = ("const", int(constant.group(2)))
        elif loop:
            if closed or open_loops != len(uppers) or len(uppers) == 3:
                raise Reject("the nest reader reads three perfectly nested loops, and @%s has another shape" % name)

            def constant_of(token):
                if token.startswith("%"):
                    return values[token[1:]][1] if values.get(token[1:], ("",))[0] == "const" else None
                return int(token)

            if constant_of(loop.group(2)) != 0 or (loop.lastindex == 4 and constant_of(loop.group(4)) != 1):
                raise Reject("a loop of @%s does not run from 0 by 1" % name)
            bound = loop.group(3)
            if constant_of(bound) is not None:
                uppers.append(("const", constant_of(bound)))
            elif bound[1:] in scalars:
                uppers.append(("sym", ("arg", scalars[bound[1:]])))
            else:
                raise Reject("a loop of @%s runs to %s, neither a constant nor an argument of the function" % (name, bound))
            values[loop.group(1)] = ("level", len(uppers) - 1)
            open_loops += 1
        elif load or store:
            match = load or store
            if open_loops != 3 or closed:
                raise Reject("an access of @%s is not in the innermost of three loops" % name)
            if match.group(1) not in roots:
                raise Reject("an access of @%s is of %%%s, no memref argument of the function" % (name, match.group(1)))
            subscripts = [parse_affine(part, values) for part in match.group(2).split(",")]
            accesses.append(("store" if store else "load", roots[match.group(1)], subscripts))
        elif line == "}":
            open_loops -= 1
            closed = True
            if open_loops < 0:
                raise Reject("the braces of @%s do not match" % name)
        elif re.fullmatch(r"%[\w.$-]+ = arith\.(?:mul|add)[fi] %[\w.$-]+, %[\w.$-]+(?: \w+<[\w,]+>)* : \w+", line):
            if open_loops != 3:
                raise Reject("an operation of @%s is outside the innermost loop" % name)
        elif line == "return" and open_loops == 0:
            pass
        else:
            raise Reject("the nest reader does not read `%s`" % line)
    if len(uppers) != 3 or open_loops != 0:
        raise Reject("the nest reader reads three perfectly nested loops, and @%s has another shape" % name)
    return root_types, uppers, accesses


def compare_with_input(claim, function, nest, source):
    """Raises Reject unless the record's levels and views are those of the input."""
    if get(nest, "nest", int, "nest") != 0:
        raise Reject("the nest reader reads functions of one nest, and this is nest %d" % nest["nest"])
    root_types, uppers, accesses = read_nest(source, get(function, "function", str, "function"))
    recorded = [get(r, "type", str, "roots[]").replace(" ", "") for r in function["roots"]]
    if [t.replace(" ", "") for t in root_types] != recorded:
        raise Reject("the roots of the input are %s, and the record's are %s" % (root_types, recorded))
    for origin in function["roots"]:
        if origin.get("origin") != "argument":
            raise Reject("a root of the record is no argument of the function, and the nest reader reads arguments")
    if uppers != claim.uppers:
        raise Reject("the levels of the input run to %s, and the record's to %s" % (
            [v if k == "const" else sym_text(v) for k, v in uppers],
            [v if k == "const" else sym_text(v) for k, v in claim.uppers]))
    stores = [a for a in accesses if a[0] == "store"]
    loads = [a for a in accesses if a[0] == "load"]
    if len(stores) != 1 or len(loads) != 3:
        raise Reject("the nest has %d stores and %d loads, and a multiply-accumulate has 1 and 3" % (len(stores), len(loads)))
    by_view = {name: [] for name in VIEWS}
    for dim in claim.dims:
        by_view[dim.view].append((dim.const, dim.coeffs))
    roots = {dim.view: dim.root for dim in claim.dims}

    def show(root, subscripts):
        return "root %d %s" % (root, subscripts)

    target = (stores[0][1], stores[0][2])
    if target != (roots["C"], by_view["C"]):
        raise Reject("the input stores to %s, and the record's view of C is %s" % (show(*target), show(roots["C"], by_view["C"])))
    rest = [(root, subscripts) for _, root, subscripts in loads]
    if target not in rest:
        raise Reject("the input does not load the cell it stores to")
    rest.remove(target)
    wanted = [(roots["A"], by_view["A"]), (roots["B"], by_view["B"])]
    if rest != wanted and rest[::-1] != wanted:
        raise Reject("the input loads %s and %s, and the record's views of A and B are %s and %s"
                     % (show(*rest[0]), show(*rest[1]), show(*wanted[0]), show(*wanted[1])))


# ----------------------------------------------------------------------------------------
# One nest.
# ----------------------------------------------------------------------------------------

def read_certificate(path):
    text = open(path).read()
    digest = re.search(r'GEMM_RULE_TABLE_DIGEST\("([^"]*)"\)', text)
    if not digest:
        raise Reject("%s has no GEMM_RULE_TABLE_DIGEST" % path)
    rules = {(m.group(1), int(m.group(2))) for m in re.finditer(r'GEMM_VERIFIED_RULE\("([^"]*)", "[^"]*", (\d+), \d+\)', text)}
    return digest.group(1), rules


def check_proof_source(claim, bounds, certificate):
    """Where the record says the proof was made: consistent with itself and the certificate."""
    by = get(bounds, "verified_by", str, "gemm.dynamic_bounds")
    if by == "live_z3":
        if "verified_rule" in bounds:
            raise Reject("the record says live_z3 and carries a `verified_rule`")
        return "live_z3"
    if by != "offline_rule_spec":
        raise Reject("`gemm.dynamic_bounds.verified_by` is `%s`" % by)
    rule = get(bounds, "verified_rule", dict, "gemm.dynamic_bounds")
    where = "gemm.dynamic_bounds.verified_rule"
    if get(rule, "index_width", int, where) != claim.width:
        raise Reject("the rule was verified at %d bits, and the record's claims are at %d" % (rule["index_width"], claim.width))
    names = get(rule, "rules", list, where)
    if not names or not all(isinstance(n, str) for n in names):
        raise Reject("`%s.rules` names no rule" % where)
    for obligation in bounds["in_bounds"]["obligations"]:
        answer = re.fullmatch(r"not asked: an instance of rule (.+)", obligation.get("answer", ""))
        if not answer or answer.group(1) not in names:
            raise Reject("an obligation's answer is `%s`, no instance of a rule of `%s.rules`" % (obligation.get("answer"), where))
    if certificate is None:
        raise Reject("the claim is by a rule the build verified, and no --certificate is given to compare it with")
    digest, verified = certificate
    if get(rule, "rule_table", str, where) != digest:
        raise Reject("the record's rule table is %s, and the certificate's is %s" % (rule["rule_table"], digest))
    for name in names:
        if (name, claim.width) not in verified:
            raise Reject("the certificate does not list rule %s at %d bits" % (name, claim.width))
    return "offline_rule_spec (%s), in the certificate" % ", ".join(names)


def check_nest(function, nest, source, certificate):
    """("confirmed" | "none", text). Raises Reject for a claim that is not confirmed."""
    gemm = nest.get("gemm")
    if "rule_rewrites" in nest:
        if nest.get("status") != "NOT_VERIFIED" or nest.get("checkers_skipped") is not True:
            raise Reject("the record carries `rule_rewrites` and is not NOT_VERIFIED with the checkers skipped")
        return "none", "no in-bounds claim; `rule_rewrites` is NOT CHECKED here"
    if not isinstance(gemm, dict) or "dynamic_bounds" not in gemm:
        return "none", "no in-bounds claim"
    bounds = gemm["dynamic_bounds"]
    in_bounds = get(bounds, "in_bounds", dict, "gemm.dynamic_bounds")
    status = get(in_bounds, "status", str, "gemm.dynamic_bounds.in_bounds")
    tier = get(in_bounds, "tier", str, "gemm.dynamic_bounds.in_bounds")
    if status != "PROVEN":
        if tier == "SYMBOLIC" or get(bounds, "runtime_guard", list, "gemm.dynamic_bounds"):
            raise Reject("in_bounds is %s at %s with %d conjuncts of a guard: a claim that is not made carries neither"
                         % (status, tier, len(bounds["runtime_guard"])))
        return "none", "in_bounds is %s: no claim is made" % status
    if tier != "SYMBOLIC":
        raise Reject("in_bounds is PROVEN at the tier %s" % tier)
    if get(in_bounds, "parameters_at_least", int, "gemm.dynamic_bounds.in_bounds") != 1:
        raise Reject("in_bounds is of parameters that are at least %d, and this script checks the claim at 1"
                     % in_bounds["parameters_at_least"])
    claim, _ = claim_of_record(function, nest)

    # The obligations the record lists: one per subscript, in the order C, A, B, each proved.
    obligations = get(in_bounds, "obligations", list, "gemm.dynamic_bounds.in_bounds")
    if len(obligations) != len(claim.dims):
        raise Reject("in_bounds lists %d obligations, and the views have %d subscripts" % (len(obligations), len(claim.dims)))
    views = gemm["views"]
    for dim, obligation in zip(claim.dims, obligations):
        where = "gemm.dynamic_bounds.in_bounds.obligations[]"
        if (get(obligation, "view", str, where), get(obligation, "dimension", int, where)) != (dim.view, dim.dimension):
            raise Reject("an obligation is of dimension %s of %s where %s is expected" % (obligation["dimension"], obligation["view"], dim.where()))
        if get(obligation, "proved", bool, where) is not True:
            raise Reject("in_bounds is PROVEN, and its obligation of %s is not proved" % dim.where())
        form = views[dim.view]["dimensions"][dim.dimension].get("form")
        if get(obligation, "index", str, where) != form:
            raise Reject("the obligation of %s is about `%s`, and the view's form is `%s`" % (dim.where(), obligation["index"], form))
        extent = claim.fixed[(dim.root, dim.dimension)]
        expected = str(extent) if extent is not None else sym_text(("ext", dim.root, dim.dimension))
        if get(obligation, "extent", str, where) != expected:
            raise Reject("the obligation of %s compares with `%s`, and the root's extent is `%s`" % (dim.where(), obligation["extent"], expected))
        if get(obligation, "without_guard", bool, where):
            try:
                integer_check(claim, dim, use_guards=False)
            except Reject as why:
                raise Reject("the record says %s needs no guard: %s" % (dim.where(), why))

    source_text = check_proof_source(claim, bounds, certificate)
    if source is not None:
        compare_with_input(claim, function, nest, source)

    how = [integer_check(claim, dim) for dim in claim.dims]
    # The decision, checked against the claim's definition.
    replay = claim.width if claim.width <= 8 else replay_width(claim)
    replayed, skipped = 0, []
    if replay is None:
        skipped.append("no width of 8 bits or fewer holds the claim's constants")
    else:
        for dim in claim.dims:
            if replay != claim.width:
                try:
                    integer_check(claim, dim, width=replay)
                except Reject:
                    continue  # Not shown at the small width: nothing to compare.
            found = brute_check(claim, dim, replay)
            if found is None:
                replayed += 1
            elif found.startswith("skipped"):
                skipped.append(found)
            else:
                raise Reject("THIS SCRIPT DISAGREES WITH ITSELF on %s: the integer check accepts and the "
                             "enumeration finds %s" % (dim.where(), found))
    text = "in_bounds CONFIRMED at %d bits: %d subscripts, %d by a conjunct of the guard; " % (
        claim.width, len(how), sum(1 for h in how if h.startswith("the conjunct")))
    text += "%d replayed by enumeration at %d bits" % (replayed, replay) if replay is not None else "none replayed"
    if skipped:
        text += " (%s)" % "; ".join(sorted(set(skipped)))
    text += "; proof source %s; " % source_text
    text += "levels and views are the input's" if source is not None else "levels and views NOT compared with the input"
    return "confirmed", text


# ----------------------------------------------------------------------------------------
# --self-test: the integer check against the enumeration, on random claims.
# ----------------------------------------------------------------------------------------

def self_test(count, seed):
    rng = random.Random(seed)
    accepted = rejected_false = rejected_true = 0
    for number in range(count):
        width = rng.choice((4, 5))
        symbols = [("arg", 3), ("arg", 4)]
        uppers = [("const", rng.randint(1, 5)) if rng.random() < 0.4 else ("sym", rng.choice(symbols))
                  for _ in range(3)]
        fixed = {(0, 0): rng.choice((None, None, rng.randint(1, 2 ** width - 1)))}
        coeffs = {}
        for level in rng.sample(range(3), rng.choice((1, 1, 2))):
            coeffs[level] = rng.choice((-2, -1, -1, 1, 1, 1, 2))
        dim = Dim("A", 0, 0, rng.randint(-2, 6), coeffs)
        guards = []
        for _ in range(rng.choice((0, 1, 1, 2))):
            terms = {s: rng.choice((-1, 1, 1, 2)) for s in symbols if rng.random() < 0.6}
            guards.append((0, 0, Form(rng.randint(-3, 6), terms)))
        claim = Claim(width, uppers, fixed, [dim], guards)
        try:
            integer_check(claim, dim)
            accepts = True
        except Reject:
            accepts = False
        found = brute_check(claim, dim, width, limit=10 ** 9)
        if found is not None and found.startswith("skipped"):
            if accepts:
                print("self-test %d: the integer check accepts a claim the enumeration skips: %s" % (number, found))
                return 1
            continue
        if accepts and found is not None:
            print("self-test %d: UNSOUND: the integer check accepts, and %s" % (number, found))
            print("  uppers %s fixed %s subscript %d + %s guards %s" % (
                uppers, fixed, dim.const, dim.coeffs, [g[2].text() for g in guards]))
            return 1
        accepted += accepts
        rejected_false += (not accepts) and found is not None
        rejected_true += (not accepts) and found is None
    print("self-test: %d random claims at 4 and 5 bits (seed %d): %d accepted, each of them true by enumeration; "
          "%d rejected and false; %d rejected though true (the integer check is sufficient, not necessary)"
          % (count, seed, accepted, rejected_false, rejected_true))
    if accepted == 0 or rejected_false == 0:
        print("self-test: the random claims do not cover both outcomes")
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description="An independent check of the in-bounds claims of nest records.")
    parser.add_argument("records", nargs="?")
    parser.add_argument("--mlir", help="the input the records are of: levels and views are compared with it")
    parser.add_argument("--record-only", action="store_true", help="do not compare with the input")
    parser.add_argument("--function", help="only this function")
    parser.add_argument("--certificate", help="the build's GemmOpt/VerifiedRules.inc")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--self-test-count", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=20261212)
    options = parser.parse_args()
    if options.self_test:
        return self_test(options.self_test_count, options.seed)
    if not options.records or bool(options.mlir) == options.record_only:
        print("check_nest_records: give RECORDS and one of --mlir INPUT and --record-only", file=sys.stderr)
        return 2
    try:
        document = json.load(open(options.records))
        source = open(options.mlir).read() if options.mlir else None
        certificate = read_certificate(options.certificate) if options.certificate else None
    except (OSError, ValueError, Reject) as error:
        print("check_nest_records: %s" % error, file=sys.stderr)
        return 2
    if not isinstance(document, list):
        print("check_nest_records: %s is no array of function objects" % options.records, file=sys.stderr)
        return 2
    confirmed = rejected = none = 0
    for function in document:
        name = function.get("function") if isinstance(function, dict) else None
        if options.function and name != options.function:
            continue
        try:
            if function.get("schema") != "generalized-gemm-nest/2":
                raise Reject("the function object is of the format %s" % function.get("schema"))
            nests = get(function, "nests", list, "function")
        except (Reject, AttributeError) as why:
            print("function %s: REJECTED: %s" % (name, why))
            rejected += 1
            continue
        for nest in nests:
            where = "nest %s of %s" % (nest.get("nest") if isinstance(nest, dict) else "?", name)
            try:
                if not isinstance(nest, dict):
                    raise Reject("a nest of the record is no object")
                outcome, text = check_nest(function, nest, source, certificate)
            except Reject as why:
                print("%s: REJECTED: %s" % (where, why))
                rejected += 1
                continue
            print("%s: %s" % (where, text))
            confirmed += outcome == "confirmed"
            none += outcome == "none"
    print("// %d confirmed, %d rejected, %d without a claim; NOT CHECKED here: the record's status, the "
          "ordered fold, Theorem 13 and the views' proofs" % (confirmed, rejected, none))
    return 1 if rejected else 0


if __name__ == "__main__":
    sys.exit(main())
