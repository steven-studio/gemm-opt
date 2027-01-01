#!/usr/bin/env python3
"""A violation witness for termination, checked by running the program. No prover, no solver, no
validator and no approximation is used, and nothing of gemm-opt: this file alone (and PyYAML).

    replay_witness.py WITNESS.yml PROGRAM.c [--inputs 0,1 | --evidence EVIDENCE.json]
                      [--max-steps N] [--record NEW.json]

The program is run statement by statement on 32-bit ints, from given input values. Last line
printed, and exit code:

  ACCEPTED (...)     0  the witness is of this program (SHA-256) and of the property termination; the
                        run passes its waypoints in their order; at the start of a round of a loop a
                        complete state comes back (the same loop, the same place in the witness, the
                        same value of every variable); the part of the run in between passes the cycle of
                        the witness; and nothing undefined happened (signed overflow, division
                        by zero, a shift C does not define, a variable read before it has a value).
  REJECTED (why)     3  one of these is not so: the program ends, something undefined happens, a
                        waypoint fails, the run repeats and does not pass the cycle, ...
  NOT_CHECKED (why)  4  nothing is said about the witness: it or the program uses something this
                        script does not know, an input value is missing, or --max-steps rounds
                        were run and it is not settled. Not an acceptance.
(1 and 2 are left to an error of this script and to a wrong command line: neither is a result.)

Why ACCEPTED means a run that never ends: from equal states the same steps follow, where the calls
of __VERIFIER_nondet_int return the same values again, as they may. So the part between the two
equal states can be repeated for ever, and each time it passes the cycle, which is what the witness
claims. REJECTED is about the witness with these input values: another run may be one it describes.

Input values, in the order the calls return them: --inputs; or --evidence, the file witness.py writes
beside a witness (nontermination.entry.parameters); without either, those the witness names itself
(waypoints function_return with `\\result == N`, as other tools write them). A wrong value cannot make
a witness accepted: what is accepted is a run that was seen to repeat.

What is known of C: one function, `int main()`; variables of type int, in functions and outside;
int constants; + - * / % & | ^ ~ << >> ! && || and comparisons (>> of a negative number as gcc and
clang do it); =, the assignments with an operator, ++ and --, each as a statement or a part of `for`;
if, while, do, for, break, continue, return; calls of `int __VERIFIER_nondet_int(void)`. Of the
witness: waypoints branching (true, false) and function_return. Anything else is NOT_CHECKED.

This is not a validator of SV-COMP. Its answer is not for the column `validation` of a score table:
the competition counts the confirmations of its own validators only.
"""
import argparse, collections, hashlib, json, operator, os, re, sys

MIN, MAX = -2**31, 2**31 - 1
TERMINATION = "CHECK( init(main()), LTL(F end) )"
INPUT = "__VERIFIER_nondet_int"
TOKEN = re.compile(r"\s+|//[^\n]*|/\*.*?\*/|(?P<name>[A-Za-z_]\w*)|(?P<number>\d[\w.]*)|"
                   r"(?P<op><<=|>>=|\+\+|--|&&|\|\||<<|>>|[-+*/%&|^<>=!]=|[-+*/%&|^~!<>=?:;,(){}])", re.S | re.A)
LEVELS = [x.split() for x in ("||", "&&", "|", "^", "&", "== !=", "< > <= >=", "<< >>", "+ -", "* / %")]  # weakest first
VALUE = {"+": operator.add, "-": operator.sub, "*": operator.mul, "&": operator.and_, "|": operator.or_, "^": operator.xor,
         "==": operator.eq, "!=": operator.ne, "<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge}
Waypoint = collections.namedtuple("Waypoint", "action type where value")


class Unknown(Exception):
    """NOT_CHECKED"""


class Contradicted(Exception):
    """REJECTED"""


class Repeats(Exception):
    """ACCEPTED"""


def place(where):
    return f"{where[0]}:{where[1]}"


def read(path):
    with open(path, "rb") as f:
        return f.read()


# ---- The program ------------------------------------------------------------------------

def tokens(text):
    """[(kind, word, (line, column))], with an end of its own. A character of no known token is not skipped."""
    if "\\\n" in text or "??/" in text:
        raise Unknown("a line that goes on after a backslash")
    out, i, line, start = [], 0, 1, 0
    while i < len(text):
        m = TOKEN.match(text, i)
        if not m:
            raise Unknown(f"{line}:{i - start + 1}: {text[i]!r} is not known to this script")
        if m.lastgroup:
            out.append((m.lastgroup, m.group(0), (line, i - start + 1)))
        if "\n" in m.group(0):
            line += m.group(0).count("\n")
            start = i + m.group(0).rindex("\n") + 1
        i = m.end()
    return out + [("end", "", (line, i - start + 1))]


def arithmetic(op, a, b, where):
    """a op b on 32-bit ints as C defines it; where C does not, the replay ends there."""
    if op in ("/", "%"):
        if b == 0:
            raise Contradicted(f"undefined at {place(where)}: {a} {op} 0")
        quotient = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)  # towards zero
        v = quotient if op == "/" or quotient > MAX else a - quotient * b  # INT_MIN % -1 is undefined as INT_MIN / -1 is
    elif op in ("<<", ">>"):
        if not 0 <= b < 32 or (op == "<<" and a < 0):
            raise Contradicted(f"undefined at {place(where)}: {a} {op} {b}")
        v = a << b if op == "<<" else a >> b
    else:
        v = int(VALUE[op](a, b))
    if not MIN <= v <= MAX:
        raise Contradicted(f"signed overflow at {place(where)}: {a} {op} {b}")
    return v


class Program:
    """The C text as functions that change `value`, one number for each variable (None: it has no value yet).
    A statement gives None, or how it left: "break", "continue", "return". While it runs the program calls
      on_branch(where, truth)  a condition was evaluated; where: the first character of its statement
      on_round(where)          a round of the loop at `where` begins: between two statements, nothing half done
      on_input(where)          for the value of a call of INPUT; where: its closing parenthesis"""

    def __init__(self, text):
        self.tokens, self.at = tokens(text), 0
        self.names, self.value, self.scopes, self.loops = [], [], [{}], 0
        self.branches, self.calls, self.input_declared = {}, set(), False
        self.globals, self.main = [], None
        while self.look():
            self.outside()
        if self.main is None:
            raise Unknown("no function `int main()`")

    def look(self, ahead=0):
        return self.tokens[min(self.at + ahead, len(self.tokens) - 1)][1]

    def where(self):
        return self.tokens[self.at][2]

    def unknown(self, what):
        raise Unknown(f"{place(self.where())}: {what}")

    def take(self, word=None):
        if word is not None and self.look() != word or not self.look():
            self.unknown(f"{self.look() or 'the end'!r} where {word or 'more'!r} was expected")
        self.at += 1
        return self.tokens[self.at - 1][2]

    def accept(self, word):
        return self.look() == word and bool(self.take())

    def outside(self):
        """One declaration outside every function."""
        words = [self.look(k) for k in range(7)]
        plain = words[1:] if words[0] == "extern" else words
        if plain[:3] == ["int", INPUT, "("] and plain[3:5] == [")", ";"] or plain[:6] == ["int", INPUT, "(", "void", ")", ";"]:
            self.input_declared = True
        elif words[:3] == ["int", "main", "("]:
            self.at += 3
            self.accept("void"); self.take(")")
            if self.main or self.look() != "{":
                self.unknown("only one function, main, is known")
            self.main = self.block()
            return
        elif words[0] == "int" and words[2] != "(":
            self.globals.append(self.declaration(at_start=0))
            return
        begin = self.at  # a prototype: what it declares is not called, or `call` refuses it
        while self.look() not in (";", "{", "=", ""):
            self.take()
        if self.look() != ";" or "(" not in [t[1] for t in self.tokens[begin:self.at]]:
            self.unknown(f"{self.look() or 'the end'!r} outside main: only prototypes and int variables are known there")
        self.take()

    def declaration(self, at_start=None):
        self.take("int")
        new = []
        while True:
            name = self.look()
            if self.tokens[self.at][0] != "name" or name in self.scopes[-1]:
                self.unknown(f"{name!r} where the name of a new variable was expected")
            self.take()
            self.scopes[-1][name] = len(self.value)
            self.value.append(None)
            self.names.append(f"{name} (declared at {place(self.tokens[self.at - 1][2])})" if name in self.names else name)
            new.append((len(self.value) - 1, self.expression() if self.accept("=") else None))
            if not self.accept(","):
                break
        self.take(";")

        def run():
            for slot, first in new:
                self.value[slot] = at_start
                if first:
                    self.value[slot] = first()
        return run

    def block(self):
        self.take("{")
        self.scopes.append({})
        parts = []
        while self.look() != "}":
            parts.append(self.statement())
        self.take("}")
        self.scopes.pop()

        def run():
            for part in parts:
                left = part()
                if left:
                    return left
        return run

    def statement(self):
        word, where = self.look(), self.where()
        if word == "{":
            return self.block()
        if word == "int":
            return self.declaration()
        if word == ";":
            self.take()
            return lambda: None
        if word == "if":
            self.take()
            test, then = self.condition(where, word), self.statement()
            other = self.statement() if self.accept("else") else lambda: None
            return lambda: then() if test() else other()
        if word == "while":
            self.take()
            return self.loop(where, self.condition(where, word))
        if word == "do":
            self.take()
            return self.loop(where, None)
        if word == "for":
            self.take(); self.take("(")
            self.scopes.append({})
            first = self.declaration() if self.look() == "int" else self.effect(";")
            test = self.condition(where, word, ";")
            loop = self.loop(where, test, self.effect(")"))
            self.scopes.pop()
            return lambda: first() or loop()
        if word in ("break", "continue") and self.loops:
            self.take(); self.take(";")
            return lambda: word
        if word == "return":
            self.take()
            value = self.expression() if self.look() != ";" else lambda: None
            self.take(";")
            return lambda: (value(), word)[1]
        return self.effect(";")

    def condition(self, where, word, end=")"):
        """A controlling expression with what stands around it. In a `for` it may be left out: true each time."""
        if word != "for":
            self.take("(")
        value = (lambda: 1) if word == "for" and self.look() == ";" else self.expression()
        self.take(end)
        self.branches[where] = word

        def run():
            truth = value() != 0
            self.on_branch(where, truth)
            return truth
        return run

    def loop(self, where, test, step=lambda: None):
        """The loop whose body comes next; test None: a `do`, whose condition comes after the body."""
        self.loops += 1
        body, before = self.statement(), test
        self.loops -= 1
        if test is None:
            self.take("while")
            test = self.condition(where, "do")
            self.take(";")

        def run():
            more = before() if before else True
            while more:
                self.on_round(where)
                left = body()
                if left == "break":
                    return None
                if left == "return":
                    return left
                step()
                more = test()
        return run

    def effect(self, end):
        """What changes a variable, as a statement or a part of a `for`, up to `end`."""
        where = self.where()
        if self.look() == end:
            run = lambda: None
        elif self.look() in ("++", "--") or self.look(1) in ("++", "--"):
            op = self.look() if self.look() in ("++", "--") else self.look(1)
            if self.look() == op:
                self.take(); slot = self.variable()
            else:
                slot = self.variable(); self.take()
            run = lambda: self.set(slot, arithmetic(op[0], self.get(slot, where), 1, where))
        elif self.look(1) == "=" or self.look(1)[:-1] in ("+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>") and self.look(1)[-1] == "=":
            slot, op, at = self.variable(), self.look()[:-1], self.take()
            value = self.expression()
            run = lambda: self.set(slot, arithmetic(op, self.get(slot, where), value(), at) if op else value())
        else:
            value = self.expression()
            run = lambda: self.set(None, value())
        self.take(end)
        return run

    def expression(self, level=0):
        if level == len(LEVELS):
            return self.operand()
        left = self.expression(level + 1)
        while self.look() in LEVELS[level]:
            op, where = self.look(), self.take()
            left = self.binary(op, left, self.expression(level + 1), where)
        return left

    def binary(self, op, a, b, where):
        if op == "&&":
            return lambda: int(a() != 0 and b() != 0)
        if op == "||":
            return lambda: int(a() != 0 or b() != 0)
        return lambda: arithmetic(op, a(), b(), where)

    def operand(self):
        kind, word, where = self.tokens[self.at]
        if word in ("-", "+", "~", "!"):
            self.take()
            value = self.operand()
            return {"-": lambda: arithmetic("-", 0, value(), where), "+": value, "~": lambda: ~value(), "!": lambda: int(value() == 0)}[word]
        if word == "(":
            self.take()
            value = self.expression()
            self.take(")")
            return value
        if kind == "number":
            base = 16 if re.fullmatch(r"0[xX][0-9a-fA-F]+", word) else 8 if re.fullmatch(r"0[0-7]*", word) else 10 if word.isdigit() and word[0] != "0" else None
            number = int(word, base) if base else MAX + 1
            if number > MAX:
                self.unknown(f"{word} is not a constant of type int")
            self.take()
            return lambda: number
        if kind == "name" and self.look(1) == "(":
            if word != INPUT or not self.input_declared:
                self.unknown(f"a call of {word}: only `int {INPUT}(void)` is known")
            self.take(); self.take("(")
            end = self.take(")")
            self.calls.add(end)
            return lambda: self.on_input(end)
        slot = self.variable()
        return lambda: self.get(slot, where)

    def variable(self):
        name = self.look()
        for scope in reversed(self.scopes):
            if name in scope:
                self.take()
                return scope[name]
        self.unknown(f"{self.look() or 'the end'!r} where a variable of type int was expected")

    def get(self, slot, where):
        if self.value[slot] is None:
            raise Contradicted(f"undefined at {place(where)}: {self.names[slot]} is read before it has a value")
        return self.value[slot]

    def set(self, slot, value):
        if slot is not None:
            self.value[slot] = value

    def run(self):
        for part in self.globals + [self.main]:
            part()


# ---- The witness ------------------------------------------------------------------------

def segments_of(path, digest):
    """The segments of the witness, and the index of the first one of the cycle."""
    import yaml
    try:
        document = yaml.safe_load(read(path))
        (entry,) = document
        task = entry["metadata"]["task"]
        specification, hashes, content = task["specification"], list(task["input_file_hashes"].values()), entry["content"]
        if entry["entry_type"] != "violation_sequence":
            raise Unknown(f"the witness is a {entry['entry_type']}, not a violation_sequence")
        found = [[w["waypoint"] for w in s["segment"]] for s in content]
    except (yaml.YAMLError, AttributeError, KeyError, TypeError, ValueError) as e:
        raise Unknown(f"the witness is not one entry of the format 2.x ({type(e).__name__}: {str(e).splitlines()[0]})")
    if "".join(specification.split()) != "".join(TERMINATION.split()):
        raise Contradicted(f"the witness is of another property: {specification}")
    if digest not in hashes:
        raise Contradicted("the witness is of another program: none of its input_file_hashes is the SHA-256 of this one")
    segments = [[waypoint(w) for w in s] for s in found]
    for s in segments:
        if not s or [w.action for w in s[:-1]] != ["avoid"] * (len(s) - 1) or s[-1].action == "avoid":
            raise Contradicted("a segment that is not waypoints to avoid and then one to follow or of the cycle")
    kinds = [s[-1].action for s in segments]
    if "cycle" not in kinds or "follow" in kinds[kinds.index("cycle"):]:
        raise Contradicted("the witness has no cycle, or a segment to follow after one of the cycle: " + (", ".join(kinds) or "no segment"))
    return segments, kinds.index("cycle")


def waypoint(w):
    try:
        where, said = (w["location"]["line"], w["location"]["column"]), w["constraint"]["value"]
        kind, action = w["type"], w["action"]
    except (KeyError, TypeError) as e:
        raise Unknown(f"a waypoint without {e}")
    named = re.fullmatch(r"\\result\s*==\s*(-?\d+)", str(said).strip())
    if w.get("thread_id", 0) != 0 or action not in ("follow", "avoid", "cycle") or not all(type(n) is int for n in where):
        raise Unknown(f"the waypoint at {place(where)}: its thread, its action or its place is not known to this script")
    if kind == "branching" and said in ("true", "false"):
        return Waypoint(action, kind, where, said == "true")
    if kind == "function_return" and named and action != "cycle":
        return Waypoint(action, kind, where, int(named.group(1)))
    raise Unknown(f"the waypoint at {place(where)}: {action}, {kind}, {said!r} is not known to this script")


# ---- The run ------------------------------------------------------------------------------

class Replay:
    """Runs the program along the witness. Ends by Repeats, Contradicted or Unknown."""

    def __init__(self, program, segments, cycle, inputs, max_steps):
        self.program, self.segments, self.cycle, self.inputs, self.max_steps = program, segments, cycle, inputs, max_steps
        self.current, self.passed, self.read, self.seen, self.steps = 0, 0, [], {}, 0
        self.rounds = collections.Counter()
        program.on_branch, program.on_round, program.on_input = self.on_branch, self.on_round, self.on_input

    def run(self):
        for s in self.segments:
            for w in s:
                if w.where not in (self.program.branches if w.type == "branching" else self.program.calls):
                    raise Contradicted(f"nothing of the program at {place(w.where)} is a place for a waypoint {w.type}")
        self.program.run()
        raise Contradicted(f"the program ends after {self.steps} rounds of its loops" + (
            "" if self.current >= self.cycle else f", before segment {self.current + 1} of the witness is passed"))

    def meet(self, kind, where, value):
        """Something was evaluated: what the segment whose turn it is says to it."""
        for w in self.segments[self.current]:
            if (w.type, w.where) != (kind, where):
                continue
            if (w.value == value) == (w.action == "avoid"):
                what = "the condition" if kind == "branching" else "the call"
                raise Contradicted(f"after {self.steps} rounds of its loops {what} at {place(where)} gives {value}; "
                                   f"segment {self.current + 1} of the witness says: {w.action} {w.value}")
            if w.action != "avoid":
                self.passed += 1
                self.current = self.current + 1 if self.current + 1 < len(self.segments) else self.cycle

    def on_branch(self, where, truth):
        self.meet("branching", where, truth)

    def on_input(self, where):
        if self.inputs is None:  # the value the witness names, where it is the turn of that waypoint
            named = [w.value for w in self.segments[self.current] if (w.type, w.where) == ("function_return", where) and w.action != "avoid"]
        else:
            named = self.inputs[len(self.read):]
        if not named:
            raise Unknown(f"no value is given for call number {len(self.read) + 1} of {INPUT}, at {place(where)}")
        if not MIN <= named[0] <= MAX:
            raise Contradicted(f"{named[0]} is not an int: {INPUT} at {place(where)} cannot return it")
        self.read.append(named[0])
        self.meet("function_return", where, named[0])
        return named[0]

    def on_round(self, where):
        self.steps += 1
        self.rounds[where] += 1
        state = (where, self.current, tuple(self.program.value))
        if state in self.seen:
            earlier, passed, inputs = self.seen[state]
            if self.passed != passed:
                raise Repeats(where, earlier, self.rounds[where])
            if len(self.read) == inputs:  # otherwise the next values may lead the run to the cycle
                raise Contradicted(f"the run repeats from round {earlier} of the loop at {place(where)} on, and segment {self.current + 1} "
                                   "of the witness is not passed in the part that repeats")
        if self.steps >= self.max_steps:
            raise Unknown(f"no state came back with the cycle passed in between, in {self.steps} rounds")
        self.seen[state] = (self.rounds[where], self.passed, len(self.read))


def check(witness, program, inputs=None, max_steps=1000000):
    """What the command line prints and --record writes."""
    text = read(program)
    out = {"witness": os.path.abspath(witness), "witness_sha256": hashlib.sha256(read(witness)).hexdigest(),
           "program": os.path.abspath(program), "program_sha256": hashlib.sha256(text).hexdigest(),
           "inputs_given": inputs, "max_steps": max_steps, "replay_witness.py_sha256": hashlib.sha256(read(__file__)).hexdigest()}
    replay = None
    try:
        segments, cycle = segments_of(witness, out["program_sha256"])
        replay = Replay(Program(text.decode("utf-8").replace("\r\n", "\n")), segments, cycle, inputs, max_steps)
        replay.run()
    except Repeats as e:
        where, earlier, now = e.args
        state = dict(zip(replay.program.names, replay.program.value))
        out.update(result="ACCEPTED", loop=place(where), round=earlier, comes_back_in_round=now, state=state,
                   why=f"the state at the start of round {earlier} of the loop at {place(where)}, "
                       + ", ".join(f"{n} = {'no value' if v is None else v}" for n, v in state.items())
                       + f", comes back in round {now}; nothing undefined on the way")
    except Contradicted as e:
        out.update(result="REJECTED", why=str(e))
    except (Unknown, UnicodeDecodeError) as e:
        out.update(result="NOT_CHECKED", why=str(e))
    out.update(inputs_read=replay.read if replay else [], rounds_run=replay.steps if replay else 0)
    return out


def inputs_of(evidence):
    """The values the replay of the analysis started from, in the order of the calls (as cycle.py takes them).
    They are written there as the bits of the value: 4294967295 is the int -1."""
    entry = json.loads(read(evidence)).get("nontermination", {}).get("entry") or {}
    if entry.get("memory") or not entry.get("parameters"):
        return None
    return [v - 2**32 if MAX < v < 2**32 else v for v in map(int, entry["parameters"])]


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("witness"); ap.add_argument("program")
    given = ap.add_mutually_exclusive_group()
    given.add_argument("--inputs", type=lambda t: [int(x) for x in t.split(",")])
    given.add_argument("--evidence")
    ap.add_argument("--max-steps", type=int, default=1000000, help="rounds of loops, all together")
    ap.add_argument("--record", help="new file: the result as JSON")
    a = ap.parse_args(argv)
    r = check(a.witness, a.program, inputs_of(a.evidence) if a.evidence else a.inputs, a.max_steps)
    if a.record:
        with open(a.record, "x") as f:
            f.write(json.dumps(r, indent=1, sort_keys=True) + "\n")
    print(f"replay: {os.path.basename(a.witness)} on {os.path.basename(a.program)}; input values read: "
          f"{', '.join(map(str, r['inputs_read'])) or 'none'}; rounds of loops run: {r['rounds_run']}")
    print(f"{r['result']} ({r['why']})")
    return {"ACCEPTED": 0, "REJECTED": 3, "NOT_CHECKED": 4}[r["result"]]


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
