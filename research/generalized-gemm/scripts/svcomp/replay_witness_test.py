#!/usr/bin/env python3
"""Tests of replay_witness.py: python3 replay_witness_test.py

They need PyYAML, as the script does (exit code 77 without it: nothing was tested). Class Clang needs a
clang (GG_CLANG_DIR); without it that class is skipped, and the C the script runs has then not been
compared with a compiler."""
import hashlib, importlib.util, json, os, random, subprocess, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "testdata", "replay")
CLANG = os.path.join(os.environ.get("GG_CLANG_DIR", "/usr/lib/llvm-18/bin"), "clang")
sys.path.insert(0, HERE)
import replay_witness as replay  # noqa: E402

MIN, MAX = replay.MIN, replay.MAX
INPUT = "extern int __VERIFIER_nondet_int(void);\n"
SOME = (MIN, -1, 0, 1, 2, 3, 31, 32, 1000)


def at(program, text, last=False):
    """(line, column) of the first character of `text` (of its last one) in the program."""
    i = program.index(text) + (len(text) - 1 if last else 0)
    return program.count("\n", 0, i) + 1, i - program.rfind("\n", 0, i)


def witness(program, *segments, specification=replay.TERMINATION, digest=None):
    """A witness of the format 2.1; a segment is a list of (action, type, (line, column), value)."""
    return [{"entry_type": "violation_sequence", "content": [{"segment": [{"waypoint": {
                 "action": action, "type": kind, "constraint": {"value": value}, "location": {"file_name": "p.c", "line": where[0], "column": where[1]}}}
                 for action, kind, where, value in s]} for s in segments],
             "metadata": {"format_version": "2.1", "task": {"specification": specification, "input_files": ["p.c"], "data_model": "LP64",
                          "input_file_hashes": {"p.c": digest or hashlib.sha256(program.encode()).hexdigest()}}}}]


def run(program, document, inputs=None, max_steps=1000000):
    with tempfile.TemporaryDirectory() as d:
        names = os.path.join(d, "w.yml"), os.path.join(d, "p.c")
        for name, text in zip(names, (json.dumps(document), program)):  # JSON is YAML
            with open(name, "w") as f:
                f.write(text)
        return replay.check(*names, inputs, max_steps)


def load(path):
    with open(path) as f:
        return json.load(f)


def always(program, head="while ("):
    """A witness that says: the condition of this loop is true each time, for ever."""
    return witness(program, [("cycle", "branching", at(program, head), "true")])


class Files(unittest.TestCase):
    """The witnesses of the formal run of 2026-12-29 that UAutomizer does not confirm, and two written wrong."""
    FIVE = {  # input values (from the evidence files of that run), the loop, the round whose state comes back, and where
        "and-05-false": ([0, 1], "16:5", 1, 3), "not-02": ([MAX, MAX], "18:5", 2, 6), "or-04": ([MAX, 1], "20:9", 2, 4),
        "or-05": ([MAX], "19:5", 3, 4), "or-05-false": ([1], "19:3", 3, 4)}
    WRONG = {"not-03": [[x, y] for x in SOME for y in SOME] + [[MAX, 3], [3, MAX], [MAX, MIN]], "or-01": [[x] for x in SOME + (MAX,)]}

    def check(self, name, inputs, wrong=""):
        return replay.check(os.path.join(DATA, name + wrong + ".yml"), os.path.join(DATA, name + ".c"), inputs)

    def test_the_five_are_accepted(self):
        for name, (inputs, loop, earlier, now) in self.FIVE.items():
            r = self.check(name, inputs)
            self.assertEqual((r["result"], r.get("loop"), r.get("round"), r.get("comes_back_in_round"), r["inputs_read"]),
                             ("ACCEPTED", loop, earlier, now, inputs), (name, r["why"]))

    def test_the_two_written_wrong_are_rejected_whatever_the_input(self):
        for name, inputs in self.WRONG.items():
            for values in inputs:
                r = self.check(name, values, ".wrong")
                self.assertEqual(r["result"], "REJECTED", (name, values, r["why"]))
                self.assertIn("gives False; segment 1 of the witness says: cycle True", r["why"])

    def test_a_right_witness_with_input_values_for_which_the_program_ends(self):
        for name, inputs in (("and-05-false", [5, 3]), ("not-02", [0, 7]), ("or-04", [1, 2]), ("or-05", [0]), ("or-05-false", [-1])):
            r = self.check(name, inputs)
            self.assertEqual(r["result"], "REJECTED", (name, r["why"]))

    def test_without_input_values_nothing_is_accepted(self):
        for name, wrong in [(n, "") for n in self.FIVE] + [(n, ".wrong") for n in self.WRONG]:
            r = self.check(name, None, wrong)
            self.assertEqual(r["result"], "NOT_CHECKED", name)
            self.assertIn("no value is given for call number 1", r["why"])

    def test_the_five_with_one_thing_changed(self):
        line = {"and-05-false": 16, "not-02": 18, "or-04": 20, "or-05": 19, "or-05-false": 19}
        for name, (inputs, _, _, _) in self.FIVE.items():
            with open(os.path.join(DATA, name + ".yml")) as f:
                right = f.read()
            for old, new, why in (('value: "true"', 'value: "false"', "gives True; segment 1 of the witness says: cycle False"),
                                  (f"line: {line[name]}", f"line: {line[name] + 1}", "nothing of the program at"),
                                  ('action: "cycle"', 'action: "follow"', "has no cycle"),
                                  ("LTL(F end)", "LTL(G ! overflow)", "another property")):
                self.assertEqual(right.count(old), 1, (name, old))
                with tempfile.TemporaryDirectory() as d:
                    with open(os.path.join(d, "w.yml"), "w") as f:
                        f.write(right.replace(old, new))
                    r = replay.check(os.path.join(d, "w.yml"), os.path.join(DATA, name + ".c"), inputs)
                self.assertEqual(r["result"], "REJECTED", (name, new))
                self.assertIn(why, r["why"])

    def test_the_outer_loop_of_or_04_is_entered_once(self):
        with open(os.path.join(DATA, "or-04.yml")) as f:
            text = f.read().replace("line: 20", "line: 19").replace("column: 9", "column: 5")
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "w.yml"), "w") as f:
                f.write(text)
            r = replay.check(os.path.join(d, "w.yml"), os.path.join(DATA, "or-04.c"), [MAX, 1])
        self.assertEqual(r["result"], "REJECTED")
        self.assertIn("the run repeats from round 2 of the loop at 20:9 on, and segment 1 of the witness is not passed", r["why"])

    def test_the_witness_of_another_program(self):
        r = replay.check(os.path.join(DATA, "or-05.yml"), os.path.join(DATA, "or-05-false.c"), [1])
        self.assertEqual(r["result"], "REJECTED")
        self.assertIn("another program", r["why"])


TURNS = INPUT + """int main(void) {
  int x = __VERIFIER_nondet_int(), y = 0;
  while (x > 0) {
    if (y == 0) { y = 1; } else { y = 0; }
  }
  while (y < 3) y++;
  return 0;
}
"""


class Claims(unittest.TestCase):
    """One program, run from x = 1 (for ever, y in turn 0 and 1), and what a witness may say about it."""
    LOOP, IF, SECOND = at(TURNS, "while (x"), at(TURNS, "if (y"), at(TURNS, "while (y")
    CALL = at(TURNS, "= __VERIFIER_nondet_int()", last=True)

    def says(self, *segments, inputs=(1,), **more):
        r = run(TURNS, witness(TURNS, *segments, **more), None if inputs is None else list(inputs))
        return r["result"], r["why"]

    def test_right_claims(self):
        loop, then, other = [("cycle", "branching", self.LOOP, "true")], [("cycle", "branching", self.IF, "true")], [("cycle", "branching", self.IF, "false")]
        stem = [("follow", "branching", self.LOOP, "true")]
        never = [("avoid", "branching", self.SECOND, "true"), ("cycle", "branching", self.LOOP, "true")]
        for segments in ([loop], [then, other], [stem, then, other], [loop, then, loop, other], [never], [loop, loop, loop]):
            self.assertEqual(self.says(*segments)[0], "ACCEPTED", segments)

    def test_wrong_claims(self):
        loop, then = [("cycle", "branching", self.LOOP, "true")], [("cycle", "branching", self.IF, "true")]
        for why, segments in {
                "gives False; segment 1 of the witness says: cycle True": [then],                                            # it is false in the second round
                "gives True; segment 1 of the witness says: cycle False": [[("cycle", "branching", self.LOOP, "false")]],
                "segment 1 of the witness is not passed in the part that repeats": [[("cycle", "branching", self.SECOND, "true")]],  # never reached
                "segment 2 of the witness is not passed in the part that repeats": [[("follow", "branching", self.LOOP, "true")],
                                                                                    [("cycle", "branching", self.SECOND, "true")]],
                # the state of the variables comes back after the first cycle segment; the second one is never passed
                "segment 3 of the witness is not passed in the part that repeats": [[("follow", "branching", self.LOOP, "true")], loop,
                                                                                    [("cycle", "branching", self.SECOND, "true")]],
                "says: avoid False": [[("avoid", "branching", self.IF, "false"), ("cycle", "branching", self.SECOND, "true")]],
                "is a place for a waypoint branching": [[("cycle", "branching", (self.LOOP[0], self.LOOP[1] + 1), "true")]],
                "has no cycle": [[("follow", "branching", self.LOOP, "true")]],
                "or a segment to follow after one of the cycle": [loop, [("follow", "branching", self.LOOP, "true")]],
                "a segment that is not waypoints to avoid and then one": [loop[:] + loop[:]]}.items():
            result, said = self.says(*segments)
            self.assertEqual(result, "REJECTED", (why, said))
            self.assertIn(why, said)
        self.assertIn("another property", self.says(loop, specification="CHECK( init(main()), LTL(G ! overflow) )")[1])
        self.assertIn("another program", self.says(loop, digest="0" * 64)[1])
        self.assertEqual(self.says(loop, inputs=[0])[0], "REJECTED")   # x = 0: the loop is not entered

    def test_input_values_the_witness_names(self):
        def named(value):  # as CPV writes it: the closing parenthesis of the call
            return [[("follow", "function_return", self.CALL, r"\result == " + value)], [("cycle", "branching", self.LOOP, "true")]]
        self.assertEqual(self.says(*named("7"), inputs=None)[0], "ACCEPTED")
        self.assertEqual(self.says(*named("7"), inputs=[7])[0], "ACCEPTED")
        self.assertEqual(self.says(*named("-7"), inputs=None)[0], "REJECTED")       # with that value the loop is not entered
        self.assertEqual(self.says(*named("4294967295"), inputs=None)[0], "REJECTED")   # no int
        self.assertIn("segment 1 of the witness says: follow 7", self.says(*named("7"), inputs=[8])[1])

    def test_a_witness_it_does_not_know(self):
        for segments in ([[("cycle", "assumption", self.LOOP, "x > 0")]], [[("cycle", "branching", self.LOOP, "default")]],
                         [[("follow", "function_return", self.CALL, r"\result > 0")], [("cycle", "branching", self.LOOP, "true")]],
                         [[("cycle", "function_return", self.CALL, r"\result == 1")]]):  # a state in the middle of an expression is not complete
            self.assertEqual(self.says(*segments)[0], "NOT_CHECKED", segments)
        for document in ([], {}, [{"entry_type": "invariant_set"}], "text", witness(TURNS, [("cycle", "branching", self.LOOP, "true")]) * 2):
            self.assertEqual(run(TURNS, document, [1])["result"], "NOT_CHECKED", document)

    def test_a_run_that_is_not_seen_to_repeat(self):
        program = INPUT + "int main() {\n  int i = 0;\n  while (i < 2000000000) i++;\n}\n"
        r = run(program, always(program), max_steps=1000)
        self.assertEqual((r["result"], r["why"]), ("NOT_CHECKED", "no state came back with the cycle passed in between, in 1000 rounds"))

    def test_input_values_read_in_the_part_that_repeats(self):
        program = INPUT + "int main() {\n  while (__VERIFIER_nondet_int() > 0) ;\n}\n"
        self.assertEqual(run(program, always(program), [5, 5])["result"], "ACCEPTED")   # the calls may return 5 for ever
        self.assertEqual(run(program, always(program), [5, 0])["result"], "REJECTED")
        self.assertEqual(run(program, always(program), [5])["result"], "NOT_CHECKED")

    def test_a_state_that_comes_back_after_other_input_values_is_no_reason_to_reject(self):
        program = INPUT + "int main() {\n  int x = 0;\n  while (1) {\n    x = __VERIFIER_nondet_int();\n    if (x > 0) { if (x == 5) ; }\n  }\n}\n"
        claim = always(program, "if (x == 5)")
        self.assertEqual(run(program, claim, [0, 0, 5, 5])["result"], "ACCEPTED")   # x = 0 comes back twice before the cycle is passed
        self.assertEqual(run(program, claim, [0, 0, 5])["result"], "NOT_CHECKED")
        self.assertEqual(run(program, claim, [0, 0, 7])["result"], "REJECTED")      # the cycle is met and not passed


class C(unittest.TestCase):
    """The C of the script: values, what is undefined, and what it does not know."""

    def value(self, expression, expected, before=""):
        program = INPUT + f"int main() {{\n  int x = 7, y = -8, z;\n  {before}\n  while (({expression}) == {expected}) ;\n  return 0;\n}}\n"
        return run(program, always(program, "while (("))

    def test_values(self):
        for e, v in {"-7 / 2": -3, "-7 % 2": -1, "7 / -2": -3, "7 % -2": 1, "y >> 1": -4, "~x": -8, "x & 3": 3, "y & 15": 8, "y | 3": -5, "x ^ y": -1,
                     "1 << 30": 1073741824, "2 + 3 * 4": 14, "10 - 4 - 3": 3, "100 / 10 / 5": 2, "1 | 2 == 2": 1, "4 & 6 == 6": 0, "1 < 2 < 1": 0, "!x + 1": 1,
                     "!0": 1, "x > 0 || x / 0": 1, "x < 0 && x / 0": 0, "-2147483647 - 1 < 0": 1, "0x1F + 010": 39, "- -x": 7, "+x": 7, "1 << 2 + 1": 8,
                     "3 > 2 == 1": 1, "6 ^ 3 | 1": 5, "5 & 3 ^ 1": 0}.items():
            self.assertEqual(self.value(e, f"({v})")["result"], "ACCEPTED", e)
            self.assertEqual(self.value(e, f"({v} + 1)")["result"], "REJECTED", e)

    def test_what_changes_a_variable(self):
        for before, x in {"x += 3;": 10, "x -= 9;": -2, "x *= -2;": -14, "x /= 2;": 3, "x %= 4;": 3, "x &= 5;": 5, "x |= 8;": 15, "x ^= 1;": 6, "x <<= 2;": 28, "x >>= 1;": 3,
                          "x++;": 8, "--x;": 6, "{ int x = 1; x++; }": 7, "{ int x; x = 2; y = x; } x = y;": 2, "for (int i = 0; i < 4; i++) x += i;": 13,
                          "for (;;) { x--; if (x < 0) break; }": -1, "do { x++; if (x < 20) continue; x = 100; } while (x < 50);": 100,
                          "if (x > 9) if (x) x = 1; else x = 2;": 7, "if (x) if (x > 9) x = 1; else x = 2;": 2,
                          "for (y = 0; y < 9; y++) { if (y == 3) continue; while (1) { x++; break; } }": 15}.items():
            self.assertEqual(self.value("x", f"({x})", before)["result"], "ACCEPTED", before)

    def test_what_is_undefined_is_no_infinite_run(self):
        for what, said in {"x = 2147483647 + (x > 0);": "signed overflow at 4:18: 2147483647 + 1", "x = -2147483647 - x;": "signed overflow", "x = 65536 * 65536;": "signed overflow",
                           "y = -2147483647 - 1; x = -y;": "signed overflow", "y = -2147483647 - 1; x = y / -1;": "signed overflow", "y = -2147483647 - 1; x = y % -1;": "signed overflow",
                           "x = 2147483647; x++;": "signed overflow", "x = 1 << 31;": "signed overflow", "x = x / (y + 8);": "undefined", "x = x % 0;": "undefined",
                           "x = 1 << 32;": "undefined", "x = y << 1;": "undefined", "x = x >> -1;": "undefined", "x = z;": "z is read before it has a value",
                           "{ int t = 1; } while (x > 0) { int t; x = t; t = 1; }": "t (declared at 4:38) is read before it has a value",
                           "for (int i = 0; i < 2; i++) { int t; if (i) x = t; t = 1; }": "t is read before it has a value"}.items():
            r = self.value("x", "x", what)
            self.assertEqual(r["result"], "REJECTED", what)
            self.assertIn(said, r["why"], what)

    def test_a_run_that_repeats_only_where_an_overflow_wraps_around(self):
        # with two's complement the state x = 0 would come back after four rounds; in C the second round is undefined
        program = INPUT + "int main() {\n  int x = __VERIFIER_nondet_int();\n  while (x != 5) x = x + 1073741824;\n}\n"
        r = run(program, always(program), [0])
        self.assertEqual(r["result"], "REJECTED")
        self.assertIn("signed overflow at 4:24: 1073741824 + 1073741824", r["why"])

    def test_what_it_does_not_know_is_not_run(self):
        head = "int main() {\n  int x = 1;\n  while (x) ;\n"
        claim = lambda text: witness(text, [("cycle", "branching", (1, 1), "true")])  # the program is read first
        for inside in ("unsigned y = 1;", "long y = 1;", "char c = 1;", "int a[2];", "int *p;", "x = 3000000000;", "x = 1u;", "x = 1L;", "x = 08;", "x = 1.5;", "x = 'c';",
                       'f("s");', "abort();", "goto end; end: ;", "switch (x) { case 1: ; }", "x = x ? 1 : 2;", "int y; x = y = 1;", "x = x++;", "while (x--) ;", "x = (unsigned)x;",
                       "x = sizeof(int);", "x = 1, x = 2;", "static int y;", "const int y = 1;", "y = 1;", "int x;", "// a comment that goes on \\\n x = 0;", "break;", "x = ;", "{"):
            text = INPUT + head + "  " + inside + "\n}\n"
            r = run(text, claim(text), [1])
            self.assertEqual(r["result"], "NOT_CHECKED", (inside, r["why"]))
        body = head + "}\n"
        for text in ("#define x y\n" + body, "#include <limits.h>\n" + body, "int f(void) { return 1; }\n" + body, body + "void g() { }\n", "unsigned u;\n" + body, "typedef int T;\n" + body,
                     "int main(int argc, char **argv) { while (1) ; }", "void main() { while (1) ; }", "struct s { int a; };\n" + body, "int", "", "int x"):
            self.assertEqual(run(text, claim(text), [1])["result"], "NOT_CHECKED", text)
        called = "int main() {\n  int x = __VERIFIER_nondet_int();\n  while (x) ;\n}\n"
        for declared in ("", "extern unsigned int __VERIFIER_nondet_int(void);\n", "extern long __VERIFIER_nondet_int(void);\n", "int __VERIFIER_nondet_int(void) { return 0; }\n"):
            self.assertEqual(run(declared + called, always(declared + called), [1])["result"], "NOT_CHECKED", declared)

    def test_two_variables_of_one_name_are_two_in_the_record(self):
        program = "int main() {\n  int x = 1;\n  while (x) { int x = 2; }\n}\n"
        self.assertEqual(run(program, always(program))["state"], {"x": 1, "x (declared at 3:19)": 2})

    def test_variables_outside_main_start_at_zero(self):
        program = "int g, h = 2;\nextern void abort(void);\nint main() {\n  while (g == 0 && h == 2) ;\n}\n"
        self.assertEqual(run(program, always(program))["result"], "ACCEPTED")


SEE = """#include <stdio.h>
#include <stdlib.h>
static int seen;
static int see(int truth, int x, int y, int z) {
  printf("%d %d %d %d\\n", truth != 0, x, y, z);
  if (++seen == EVENTS) { puts("still running"); exit(0); }
  return truth;
}
#define SEE(c) see(c, x, y, z)
"""


@unittest.skipUnless(os.path.exists(CLANG), "no clang at " + CLANG)
class Clang(unittest.TestCase):
    """Programs made at random in the C the script knows, run by the script and, compiled, by the machine: the same
    conditions, with the same values of the variables, in the same order; undefined where the other is."""
    PROGRAMS, EVENTS = 400, 200

    def expression(self, r, depth):
        if depth == 0 or r.random() < 0.25:
            return r.choice(["x", "y", "z", "x", "y", "z", str(r.choice([0, 1, 2, 3, 5, 8, 31, 255, 65536, MAX])), "0x7f", "017"])
        if r.random() < 0.15:
            return r.choice(["-", "~", "!", "+"]) + " " + self.expression(r, 0)
        op = r.choice(["+", "-", "+", "-", "&", "|", "^", "&", "|", "<", ">", "<=", ">=", "==", "!=", "&&", "||", "*", "/", "%", "<<", ">>"])
        right = str(r.choice([1, 2, 3, 7])) if op in ("<<", ">>", "/", "%", "*") and r.random() < 0.85 else self.expression(r, depth - 1)
        text = f"{self.expression(r, depth - 1)} {op} {right}"
        return f"({text})" if r.random() < 0.6 else text      # without parentheses the precedence counts

    def change(self, r):
        v = r.choice("xyz")
        kind = r.random()
        return f"{v}{r.choice(['++', '--'])}" if kind < 0.15 else f"{r.choice(['++', '--'])}{v}" if kind < 0.25 else \
            f"{v} {r.choice(['+=', '-=', '&=', '|=', '^=', '>>=', '%='])} {r.choice([1, 2, 3, 7])}" if kind < 0.45 else f"{v} = {self.expression(r, 2)}"

    def statement(self, r, depth, loop):
        kind = r.random()
        body = lambda inner: "{ " + " ".join(self.statement(r, depth - 1, inner) for _ in range(r.randint(1, 3))) + " }"
        test = lambda: f"SEE({self.expression(r, 2)})"
        if depth == 0 or kind < 0.4:
            return self.change(r) + ";"
        if kind < 0.6:
            return f"if ({test()}) {body(loop)}" + (f" else {body(loop)}" if r.random() < 0.5 else "")
        if kind < 0.72:
            return f"while ({test()}) {body(True)}"
        if kind < 0.8:
            return f"do {body(True)} while ({test()});"
        if kind < 0.9:
            return f"for ({self.change(r)}; {test()}; {self.change(r)}) {body(True)}"
        if kind < 0.95 and loop:
            return f"if ({test()}) {r.choice(['break', 'continue'])};"
        return f"{{ int t = {self.expression(r, 1)}; {r.choice('xyz')} = t; }}"

    def script(self, body, x, y):
        text = INPUT + "int main() { int x = __VERIFIER_nondet_int(); int y = __VERIFIER_nondet_int(); int z = 0; " + body.replace("SEE(", "(") + " return 0; }"
        program, values, seen = replay.Program(text), iter([x, y]), []

        class Enough(Exception):
            pass

        def on_branch(where, truth):
            seen.append(" ".join(str(int(v)) for v in [truth] + program.value[:3]))
            if len(seen) == self.EVENTS:
                raise Enough
        program.on_branch, program.on_round, program.on_input = on_branch, lambda where: None, lambda where: next(values)
        try:
            program.run()
            return seen + ["the end"]
        except Enough:
            return seen + ["still running"]
        except replay.Contradicted:
            return seen + ["undefined"]

    def test_the_same_runs_as_of_the_compiled_program(self):
        r = random.Random(20270101)
        bodies = [" ".join(self.statement(r, 3, False) for _ in range(4)) for _ in range(self.PROGRAMS)]
        starts = [(r.choice([0, 1, -1, 5, 100, MAX, MIN]), r.choice([0, 1, -3, 7, MAX])) for _ in bodies]
        ends = []
        with tempfile.TemporaryDirectory() as d:
            source, program = os.path.join(d, "p.c"), os.path.join(d, "p")
            with open(source, "w") as f:
                f.write(SEE.replace("EVENTS", str(self.EVENTS)) + "".join(f"static void f{i}(int x, int y) {{ int z = 0; {b} }}\n" for i, b in enumerate(bodies)))
                f.write("static void (*const all[])(int, int) = {" + ", ".join(f"f{i}" for i in range(len(bodies))) + "};\n"
                        "int main(int n, char **a) { setbuf(stdout, 0); all[atoi(a[1])](atoi(a[2]), atoi(a[3])); puts(\"the end\"); }\n")
            subprocess.run([CLANG, "-O0", "-w", "-fsanitize=signed-integer-overflow,integer-divide-by-zero,shift", "-fsanitize-trap=all", "-o", program, source], check=True)
            for i, (body, (x, y)) in enumerate(zip(bodies, starts)):
                p = subprocess.run([program, str(i), str(x), str(y)], capture_output=True, text=True)
                machine = p.stdout.splitlines() + (["undefined"] if p.returncode < 0 else [])
                self.assertEqual(self.script(body, x, y), machine, (x, y, body))
                ends.append(machine[-1])
        for end in ("the end", "still running", "undefined"):  # the comparison is of all three kinds
            self.assertGreater(ends.count(end), self.PROGRAMS // 20, {e: ends.count(e) for e in set(ends)})


class CommandLine(unittest.TestCase):
    def call(self, *argv):
        p = subprocess.run([sys.executable, os.path.join(HERE, "replay_witness.py"), *argv], capture_output=True, text=True)
        return p.returncode, (p.stdout.strip().splitlines() or [""])[-1]

    def test_the_last_line_the_exit_code_and_the_record(self):
        file = lambda name: os.path.join(DATA, name)
        with tempfile.TemporaryDirectory() as d:
            evidence, record = os.path.join(d, "e.json"), os.path.join(d, "r.json")
            with open(evidence, "w") as f:
                json.dump({"nontermination": {"entry": {"memory": [], "parameters": ["2147483647", "1"]}}}, f)
            code, last = self.call(file("or-04.yml"), file("or-04.c"), "--evidence", evidence, "--record", record)
            self.assertEqual((code, last.split(" ")[0]), (0, "ACCEPTED"))
            r = load(record)
            self.assertEqual((r["result"], r["inputs_read"], r["state"]), ("ACCEPTED", [MAX, 1], {"y": 2147483644, "x": MAX}))
            self.assertNotEqual(self.call(file("or-04.yml"), file("or-04.c"), "--inputs", "1,1", "--record", record)[0], 0)   # a record is written once
            self.assertEqual(load(record), r)
        code, last = self.call(file("not-03.wrong.yml"), file("not-03.c"), "--inputs", "3,5")
        self.assertEqual((code, last.split(" ")[0]), (3, "REJECTED"))
        code, last = self.call(file("not-03.wrong.yml"), file("not-03.c"))
        self.assertEqual((code, last.split(" ")[0]), (4, "NOT_CHECKED"))
        self.assertEqual(self.call(file("no-such-file.yml"), file("not-03.c"))[0], 1)     # an error is not a result

    def test_the_bits_of_a_negative_value(self):
        with tempfile.TemporaryDirectory() as d:
            for entry, values in (({"memory": [], "parameters": ["4294967295", "2147483648", "7"]}, [-1, MIN, 7]), ({"memory": [[0, "1"]], "parameters": ["1"]}, None),
                                  ({"memory": [], "parameters": []}, None), (None, None)):
                with open(os.path.join(d, "e.json"), "w") as f:
                    json.dump({"nontermination": {"entry": entry}}, f)
                self.assertEqual(replay.inputs_of(os.path.join(d, "e.json")), values)

    def test_its_answers_confirm_nothing_in_a_score_table(self):
        import score
        for said in ("ACCEPTED", "REJECTED", "NOT_CHECKED"):
            self.assertFalse(any(said.startswith(c) for c in score.CONFIRMED.values()))


if __name__ == "__main__":
    if importlib.util.find_spec("yaml") is None:
        print("PyYAML is not there: nothing was tested")
        sys.exit(77)
    unittest.main()
