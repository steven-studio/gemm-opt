#!/usr/bin/env python3
"""convert.py on LLVM IR written here (no clang needed). --signed-overflow: what is emitted
after an add, sub or mul that clang marked nsw, and that nothing changes without the option.
--calls=inline: which calls end the run. --arrays=scalars: which arrays become locals, and
what a read and a write by an index become. --recursion=loop: which functions LLVM's tail
call elimination is given, and which come back as loops. --cells=typed: which alloca of
bytes become locals. --allocas=arguments: pointers as offsets, the forwarded store, the
memory as an argument. Fields of structs, and offsets in bytes: one address is one element
of one memory, however it is written."""
import importlib.util, os, re, subprocess, sys, tempfile, unittest

spec = importlib.util.spec_from_file_location(
    "convert", os.path.join(os.path.dirname(os.path.abspath(__file__)), "convert.py"))
convert = importlib.util.module_from_spec(spec)
spec.loader.exec_module(convert)

# count_to: int k = nondet(); int c = 0; while (c <= k) { c++; }  (after mem2reg)
COUNT_TO = """define dso_local i32 @main(i32 %nd.k) #0 {
entry:
  br label %while.cond

while.cond:
  %c.0 = phi i32 [ 0, %entry ], [ %inc, %while.body ]
  %cmp = icmp sle i32 %c.0, %nd.k
  br i1 %cmp, label %while.body, label %while.end

while.body:
  %inc = add nsw i32 %c.0, 1
  br label %while.cond

while.end:
  ret i32 0
}
"""


def emit(text, overflow):
    notes = []
    return convert.Emitter("f", text, notes, overflow).emit()[0], notes


class SignedOverflow(unittest.TestCase):
    def test_wrap_is_as_before(self):
        text, notes = emit(COUNT_TO, "wrap")
        self.assertNotIn("stop_signed_overflow", text)
        self.assertNotIn("xori", text)
        self.assertEqual(notes, [])
        self.assertEqual(text, convert.Emitter("f", COUNT_TO, []).emit()[0])

    def test_add(self):
        text, notes = emit(COUNT_TO, "stop")
        lines = [l.strip() for l in text.splitlines()]
        at = lines.index("%inc = arith.addi %c_0, %c_i32_1 : i32")
        self.assertEqual(lines[at + 1:at + 7], [
            "%ov1_x = arith.xori %c_0, %inc : i32",
            "%ov1_y = arith.xori %c_i32_1, %inc : i32",
            "%ov1_z = arith.andi %ov1_x, %ov1_y : i32",
            "%ov1 = arith.cmpi slt, %ov1_z, %c_i32_0 : i32",
            "cf.cond_br %ov1, ^stop_signed_overflow, ^no_overflow_1",
            "^no_overflow_1:"])
        # the edge back to the loop head still carries the phi's value
        self.assertEqual(lines[at + 7], "cf.br ^b_while_cond(%inc : i32)")
        self.assertEqual(lines[-3:-1], ["^stop_signed_overflow:", "return"])
        self.assertEqual(notes, ["signed overflow: 1 add/sub/mul end the run where they overflow"])

    def test_sub_and_mul(self):
        text, _ = emit(COUNT_TO.replace("add nsw i32 %c.0, 1", "sub nsw i32 %c.0, 1"), "stop")
        self.assertIn("%ov1_x = arith.xori %c_0, %c_i32_1 : i32", text)
        self.assertIn("%ov1_y = arith.xori %c_0, %inc : i32", text)
        text, _ = emit(COUNT_TO.replace("add nsw i32 %c.0, 1", "mul nsw i32 %c.0, 3"), "stop")
        for line in ("%ov1_a = arith.extsi %c_0 : i32 to i64", "%ov1_b = arith.extsi %c_i32_3 : i32 to i64",
                     "%ov1_p = arith.muli %ov1_a, %ov1_b : i64", "%ov1_r = arith.extsi %inc : i32 to i64",
                     "%ov1 = arith.cmpi ne, %ov1_p, %ov1_r : i64"):
            self.assertIn(line, text)

    def test_unsigned_is_left_alone(self):
        # no nsw: unsigned arithmetic wraps in C, and so it does in either mode
        text, notes = emit(COUNT_TO.replace("add nsw", "add"), "stop")
        self.assertNotIn("stop_signed_overflow", text)
        self.assertEqual(notes, [])
        text, _ = emit(COUNT_TO.replace("add nsw", "add nuw"), "stop")
        self.assertNotIn("stop_signed_overflow", text)

    def test_nsw_elsewhere_is_refused(self):
        with self.assertRaises(convert.Refused):
            emit(COUNT_TO.replace("add nsw i32 %c.0, 1", "shl nsw i32 %c.0, 1"), "stop")
        emit(COUNT_TO.replace("add nsw i32 %c.0, 1", "shl nsw i32 %c.0, 1"), "wrap")

    def test_one_stop_block_for_all(self):
        two = COUNT_TO.replace("  %inc = add nsw i32 %c.0, 1\n",
                               "  %d = mul nsw i32 %c.0, 1\n  %inc = add nsw i32 %d, 1\n")
        text, notes = emit(two, "stop")
        self.assertEqual(len(re.findall(r"^\^stop_signed_overflow:$", text, re.M)), 1)
        self.assertEqual(len(re.findall(r"\^no_overflow_\d+:", text)), 2)
        self.assertIn("2 add/sub/mul", notes[0])


# void reach_error() { __assert_fail(...); }  void check(int c) { if (!c) { reach_error(); abort(); } }
CALLS = """define dso_local void @reach_error() #0 {
entry:
  call void @__assert_fail(ptr noundef null, ptr noundef null, i32 noundef 3, ptr noundef null) #3
  unreachable
}

declare void @__assert_fail(ptr noundef, ptr noundef, i32 noundef, ptr noundef) #1

define dso_local void @spin() #0 {
entry:
  br label %again

again:
  br label %again
}

define dso_local void @spin_then_abort() #0 {
entry:
  call void @spin()
  call void @abort() #3
  unreachable
}

define dso_local i32 @main() #0 {
entry:
  %call = call i32 @nondet()
  %tobool = icmp ne i32 %call, 0
  br i1 %tobool, label %ok, label %bad

bad:
  call void @reach_error()
  call void @abort() #3
  unreachable

ok:
  ret i32 0
}

declare void @abort() #2
declare i32 @nondet(...) #4

attributes #0 = { noinline nounwind }
attributes #1 = { nocallback noreturn nounwind }
attributes #2 = { noreturn }
attributes #3 = { noreturn nounwind }
attributes #4 = { nounwind }
"""


# reverse-bits1.i of sv-benchmarks (termination-bwb), clang 18 -O0: all of main
REVERSE_BITS1 = """define dso_local i32 @main() #0 {
entry:
  %retval = alloca i32, align 4
  store i32 0, ptr %retval, align 4
  %call = call i32 (...) @__VERIFIER_nondet_int() #2
  unreachable
}

declare i32 @__VERIFIER_nondet_int(...) #1

attributes #0 = { noinline nounwind }
attributes #1 = { noreturn }
attributes #2 = { noreturn }
"""

# void spin(void) __attribute__((noreturn));  void spin(void) { while (1) { } }
# int main(void) { int x = nondet(); if (x > 0) spin(); return 0; }   (clang 18 -O0)
NORETURN_LOOP = """define dso_local void @spin() #0 {
entry:
  br label %while.body

while.body:
  br label %while.body
}

define dso_local i32 @main() #1 {
entry:
  %call = call i32 @nondet()
  %cmp = icmp sgt i32 %call, 0
  br i1 %cmp, label %if.then, label %if.end

if.then:
  call void @spin() #3
  unreachable

if.end:
  ret i32 0
}

declare i32 @nondet() #2

attributes #0 = { noinline noreturn nounwind }
attributes #1 = { noinline nounwind }
attributes #2 = { nounwind }
attributes #3 = { noreturn }
"""


# extern void fatal(int) __attribute__((noreturn));
# int main(void) { if (nondet()) fatal(1); return 0; }
UNKNOWN_NORETURN = """define dso_local i32 @main() #0 {
entry:
  %call = call i32 @nondet()
  %tobool = icmp ne i32 %call, 0
  br i1 %tobool, label %bad, label %ok

bad:
  call void @fatal(i32 noundef 1) #3
  unreachable

ok:
  ret i32 0
}

declare void @fatal(i32 noundef) #2
declare i32 @nondet(...) #4

attributes #0 = { noinline nounwind }
attributes #2 = { noreturn }
attributes #3 = { noreturn nounwind }
attributes #4 = { nounwind }
"""

class Calls(unittest.TestCase):
    def test_what_ends_the_run(self):
        enders = convert.run_enders(CALLS)
        # declared noreturn, and a function that does nothing but call one
        self.assertEqual(enders, {"abort", "__assert_fail", "reach_error"})
        # not: a function that may run for ever before it calls abort, a plain declaration, main
        self.assertNotIn("spin_then_abort", enders)
        self.assertNotIn("nondet", enders)

    def test_noreturn_is_read_from_the_declaration(self):
        text = CALLS.replace("attributes #2 = { noreturn }", "attributes #2 = { nounwind }")
        self.assertNotIn("abort", convert.run_enders(text))
        self.assertIn("reach_error", convert.run_enders(text))

    def test_functions_of(self):
        self.assertEqual(sorted(convert.functions_of(CALLS)), ["main", "reach_error", "spin", "spin_then_abort"])

    # ---- noreturn is not "the process ends" ----
    def test_noreturn_alone_does_not_end_the_run(self):
        # extern void fatal(int) __attribute__((noreturn)): nothing says what it does
        text = CALLS.replace("@abort", "@fatal")
        self.assertEqual(convert.declared_noreturn(text), {"fatal", "__assert_fail"})
        self.assertEqual(convert.run_enders(text), {"__assert_fail", "reach_error"})

    def test_the_c_library_functions_that_end_the_process(self):
        for name in ("abort", "exit", "_Exit", "_exit", "__assert_fail"):
            text = f"declare void @{name}(i32) #1\nattributes #1 = {{ noreturn }}\n"
            self.assertEqual(convert.run_enders(text), {name}, name)

    def test_a_function_with_a_body_is_not_the_librarys(self):
        # void abort(void) { for (;;); } in the file: defined, not declared
        text = "define void @abort() #1 {\nentry:\n  br label %again\n\nagain:\n  br label %again\n}\n" \
               "attributes #1 = { noreturn }\n"
        self.assertEqual(convert.run_enders(text), set())

    def test_abort_where_a_signal_handler_may_be_set(self):
        text = CALLS + "declare ptr @signal(i32, ptr)\n"
        self.assertEqual(convert.run_enders(text), set())
        self.assertIn("signal", convert.not_an_ender(text, "abort"))
        # a name that only begins so is another function
        self.assertIn("abort", convert.run_enders(CALLS + "declare void @signal_all()\n"))

    def test_exit_where_a_function_is_registered(self):
        text = "declare void @exit(i32) #1\ndeclare i32 @atexit(ptr)\nattributes #1 = { noreturn }\n"
        self.assertEqual(convert.run_enders(text), set())
        self.assertIn("atexit", convert.not_an_ender(text, "exit"))
        # __attribute__((destructor)) functions are called by exit too
        text = "declare void @exit(i32) #1\n@llvm.global_dtors = appending global [0 x ptr] []\n" \
               "attributes #1 = { noreturn }\n"
        self.assertEqual(convert.run_enders(text), set())
        # _Exit calls neither
        text = "declare void @_Exit(i32) #1\ndeclare i32 @atexit(ptr)\ndeclare ptr @signal(i32, ptr)\n" \
               "attributes #1 = { noreturn }\n"
        self.assertEqual(convert.run_enders(text), {"_Exit"})

    def refused(self, text, *words, listed=convert.PURE_INPUTS):
        with self.assertRaises(convert.Refused) as raised:
            convert.inline_calls(text, "/usr/lib/llvm-18/bin", listed)
        for word in words:
            self.assertIn(word, str(raised.exception))

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/opt"), "no opt of LLVM 18")
    def test_a_call_to_an_unknown_noreturn_function_is_refused(self):
        self.refused(UNKNOWN_NORETURN, "fatal", "declared noreturn", "not a function known to end the process")
        # the same call to abort is the end of the run
        text, ended = convert.inline_calls(UNKNOWN_NORETURN.replace("@fatal", "@abort"), "/usr/lib/llvm-18/bin")
        self.assertEqual(ended, 1)

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/opt"), "no opt of LLVM 18")
    def test_a_function_that_only_calls_an_unknown_noreturn_function_does_not_end_the_run(self):
        # void reach_error(void) { fatal(...); }  main: reach_error(); abort();
        text = CALLS.replace("@__assert_fail", "@fatal")
        self.assertNotIn("reach_error", convert.run_enders(text))
        # LLVM's inliner leaves the call where it is, and it is not made a return: what
        # converts main refuses a call to a function the file defines
        out, ended = convert.inline_calls(text, "/usr/lib/llvm-18/bin")
        body = [l.strip() for l in convert.main_body(out)[2]]
        self.assertEqual(body[body.index("call void @reach_error()") - 1].split(":")[0], "bad")
        with self.assertRaises(convert.Refused):
            prepared, notes = convert.prepare(out, "call")
            convert.Emitter("f", prepared, notes).emit()

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/opt"), "no opt of LLVM 18")
    def test_a_pure_input_declared_noreturn_is_refused(self):
        # termination-bwb/reverse-bits1.i: extern int __VERIFIER_nondet_int() __attribute__((__noreturn__));
        # clang -O0: main is this call and unreachable, the loops of the program are not there
        # (what convert() gives clang instead, so that they are: InputsDeclaredNoreturn)
        self.assertNotIn("__VERIFIER_nondet_int", convert.run_enders(REVERSE_BITS1))
        self.refused(REVERSE_BITS1, "__VERIFIER_nondet_int", "pure input", "clang has dropped",
                     listed=("nondet", "__VERIFIER_nondet_*"))
        # and where it is not on the list of pure inputs: still not the end of the run
        self.refused(REVERSE_BITS1, "__VERIFIER_nondet_int", "declared noreturn")

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/opt"), "no opt of LLVM 18")
    def test_a_call_marked_noreturn_is_refused(self):
        # the attribute on the call only, to a function declared without it
        text = UNKNOWN_NORETURN.replace("attributes #2 = { noreturn }", "attributes #2 = { nounwind }")
        self.assertEqual(convert.declared_noreturn(text), set())
        self.refused(text, "fatal", "marked noreturn")
        self.refused(text.replace("@fatal", "@abort"), "abort", "marked noreturn")

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/opt"), "no opt of LLVM 18")
    def test_a_noreturn_function_that_loops_keeps_its_loop(self):
        # void spin(void) __attribute__((noreturn)) { for (;;); }  main: if (nondet()) spin();
        text, ended = convert.inline_calls(NORETURN_LOOP, "/usr/lib/llvm-18/bin")
        self.assertEqual(ended, 0)
        body = convert.main_body(text)[2]
        self.assertFalse(any(l.strip() == "ret i32 0" and body[i - 1].startswith("if.then") for i, l in enumerate(body)))
        self.assertNotIn("@spin(", "\n".join(body))
        # the loop is in main: a block that branches to itself
        self.assertTrue(any(re.match(r"\s*br label %(\S+)$", l) and
                            any(b.startswith(re.match(r"\s*br label %(\S+)$", l).group(1) + ":") for b in body[:i])
                            for i, l in enumerate(body)))

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/opt"), "no opt of LLVM 18")
    def test_inline(self):
        text, ended = convert.inline_calls(CALLS, "/usr/lib/llvm-18/bin")
        body = convert.main_body(text)[2]
        self.assertEqual(ended, 1)
        bad = next(i for i, l in enumerate(body) if l.startswith("bad:"))
        # the call that ends the run is main's return, and what followed it is gone
        self.assertEqual(body[bad + 1].strip(), "ret i32 0")
        self.assertTrue(body[bad + 2].startswith("ok:"))
        self.assertFalse(any("unreachable" in l or "@abort" in l for l in body))
        self.assertFalse(re.search(r"\bnoinline\b", text))


# void bye(void) { BODY }  int main(void) { atexit(bye); return 0; }   (clang 18 -O0)
AT_EXIT = """define dso_local void @bye() #0 {
entry:
BODY
}

define dso_local i32 @main() #0 {
entry:
  %retval = alloca i32, align 4
  store i32 0, ptr %retval, align 4
  %call = call i32 @atexit(ptr noundef @bye) #2
  ret i32 0
}

declare i32 @atexit(ptr noundef) #1

attributes #0 = { noinline nounwind }
attributes #1 = { nounwind }
attributes #2 = { nounwind }
"""

# __attribute__((destructor)) void bye(void) { for (;;); }  int main(void) { return 0; }
DESTRUCTOR = """@llvm.global_dtors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @bye, ptr null }]

define dso_local void @bye() #0 {
entry:
  br label %for.cond

for.cond:
  br label %for.cond
}

define dso_local i32 @main() #0 {
entry:
  %retval = alloca i32, align 4
  store i32 0, ptr %retval, align 4
  ret i32 0
}

attributes #0 = { noinline nounwind }
"""


class OutsideMain(unittest.TestCase):
    """main's return is the end of the run only where nothing of the file runs after it."""
    def refused(self, text, *words):
        with self.assertRaises(convert.Refused) as raised:
            convert.outside_main(text)
        for word in words:
            self.assertIn(word, str(raised.exception))

    def test_main_returns_and_a_registered_function_returns(self):
        # the function is not converted, so that it returns is not known here: refused
        self.refused(AT_EXIT.replace("BODY", "  ret void"), "main's return", "atexit")

    def test_main_returns_and_a_registered_function_runs_for_ever(self):
        self.refused(AT_EXIT.replace("BODY", "  br label %again\n\nagain:\n  br label %again"),
                     "main's return", "atexit")
        for name in ("on_exit", "__cxa_atexit"):
            self.refused(AT_EXIT.replace("BODY", "  ret void").replace("@atexit", "@" + name), name)

    def test_main_returns_and_a_destructor(self):
        self.refused(DESTRUCTOR, "main's return", "llvm.global_dtors")
        # a constructor runs before main
        self.refused(DESTRUCTOR.replace("global_dtors", "global_ctors"), "starts", "llvm.global_ctors")

    def test_main_returns_and_nothing_else_runs(self):
        for text in (COUNT_TO, CALLS, UNKNOWN_NORETURN, NORETURN_LOOP, REVERSE_BITS1):
            self.assertIsNone(convert.outside_main(text))
        # a name that only begins so is another function
        self.assertIsNone(convert.outside_main(AT_EXIT.replace("BODY", "  ret void").replace("@atexit", "@atexit_count")))

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/clang"), "no clang of LLVM 18")
    def test_convert_refuses_and_converts(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            def c(name, source):
                path = os.path.join(d, name)
                with open(path, "w") as f:
                    f.write(source)
                return path
            head = "extern int atexit(void (*)(void));\n"
            for name, source in (
                    ("returns.c", head + "void bye(void) { }\nint main(void) { atexit(bye); return 0; }\n"),
                    ("loops.c", head + "void bye(void) { for (;;) { } }\nint main(void) { atexit(bye); return 0; }\n"),
                    ("dtor.c", "__attribute__((destructor)) void bye(void) { for (;;) { } }\nint main(void) { return 0; }\n")):
                for calls in ("refuse", "inline"):
                    with self.assertRaises(convert.Refused) as raised:
                        convert.convert(c(name, source), "/usr/lib/llvm-18/bin", "call", calls=calls)
                    self.assertIn("main's return need not end the process", str(raised.exception), name)
            text = convert.convert(c("plain.c", "int main(void) { int i = 3; while (i > 0) { i = i - 1; } return 0; }\n"),
                                   "/usr/lib/llvm-18/bin", "call", calls="inline")[1]
            self.assertIn("func.func @wdk_plain", text)


# After mem2reg: a[2] = 5; v = a[i]; g[v] = 1; w = g[1]; use(b);  with int a[4], b[4], big[17]
# and int g[3] = {7, 8, 9}.
ARRAYS = """@g = dso_local global [3 x i32] [i32 7, i32 8, i32 9], align 4

define dso_local i32 @main(i32 %nd.i) {
entry:
  %a = alloca [4 x i32], align 4
  %b = alloca [4 x i32], align 4
  %big = alloca [17 x i32], align 4
  %p0 = getelementptr inbounds [4 x i32], ptr %a, i32 0, i32 2
  store i32 5, ptr %p0, align 4
  %p1 = getelementptr inbounds [4 x i32], ptr %a, i32 0, i32 %nd.i
  %v = load i32, ptr %p1, align 4
  %q = getelementptr inbounds [3 x i32], ptr @g, i32 0, i32 %v
  store i32 1, ptr %q, align 4
  %w = load i32, ptr getelementptr inbounds ([3 x i32], ptr @g, i32 0, i32 1), align 4
  %e = getelementptr inbounds [4 x i32], ptr %b, i32 0, i32 0
  %r = call i32 @use(ptr %e)
  %f = getelementptr inbounds [17 x i32], ptr %big, i32 0, i32 %nd.i
  store i32 0, ptr %f, align 4
  br label %next

next:
  %x = phi i32 [ %w, %entry ]
  ret i32 %x
}

declare i32 @use(ptr)
"""


class Arrays(unittest.TestCase):
    def body(self, text):
        return [l.strip() for l in convert.main_body(text)[2]]

    def test_which_arrays(self):
        text, made, tests = convert.scalar_arrays(ARRAYS)
        body = self.body(text)
        # a and g: read and written by index only. Not b (its address is passed on), not big (17).
        self.assertEqual((made, tests), (2, 2))
        self.assertNotIn("%a = alloca [4 x i32], align 4", body)
        self.assertIn("%b = alloca [4 x i32], align 4", body)
        self.assertIn("%big = alloca [17 x i32], align 4", body)
        self.assertIn("%r = call i32 @use(ptr %e)", body)
        self.assertIn("store i32 0, ptr %f, align 4", body)

    def test_initial_values(self):
        text, _, _ = convert.scalar_arrays(ARRAYS)
        body = self.body(text)
        # a local array starts as parameters, a global with what the file gives it
        header = convert.main_body(text)[1]
        self.assertIn("@main(i32 %nd.i, i32 %nd.sa.a.0, i32 %nd.sa.a.1, i32 %nd.sa.a.2, i32 %nd.sa.a.3)", header)
        self.assertIn("store i32 %nd.sa.a.3, ptr %sa.a.3", body)
        for k, value in enumerate((7, 8, 9)):
            self.assertIn(f"store i32 {value}, ptr %sa.g_g.{k}", body)

    def test_constant_index(self):
        body = self.body(convert.scalar_arrays(ARRAYS)[0])
        # no test where the index is a constant in range, also inside a constant expression
        self.assertIn("store i32 5, ptr %sa.a.2", body)
        self.assertIn("%w = load i32, ptr %sa.g_g.1", body)

    def test_index_that_is_not_a_constant(self):
        body = self.body(convert.scalar_arrays(ARRAYS)[0])
        at = body.index("%sa.t1.in = icmp ult i32 %nd.i, 4")
        self.assertEqual(body[at + 1], "br i1 %sa.t1.in, label %entry.sa1, label %entry.sa1.out")
        self.assertEqual(body[at + 2], "entry.sa1:")
        # the read: a select over the four locals, the last one under the name the load had
        self.assertIn("%v = select i1 %sa.t1.c3, i32 %sa.t1.l3, i32 %sa.t1.s2", body)
        # the write to g[v]: each local keeps its value or takes the new one
        self.assertIn("%sa.t2.n0 = select i1 %sa.t2.c0, i32 1, i32 %sa.t2.l0", body)
        self.assertIn("store i32 %sa.t2.n2, ptr %sa.g_g.2", body)
        # the phi names the piece of its block that the edge now leaves
        self.assertIn("%x = phi i32 [ %w, %entry.sa2 ]", body)

    def test_the_limit_is_the_callers(self):
        # 20: big (17) is made locals too, with its access by an index that is not a constant
        text, made, tests = convert.scalar_arrays(ARRAYS, 20)
        self.assertEqual((made, tests), (3, 3))
        self.assertNotIn("%big = alloca [17 x i32], align 4", self.body(text))
        # 4 is where a (4) still is, and big is not
        text, made, tests = convert.scalar_arrays(ARRAYS, 4)
        self.assertEqual((made, tests), (2, 2))
        self.assertIn("%big = alloca [17 x i32], align 4", self.body(text))
        # 3: g (3) is, a (4) is no more
        text, made, tests = convert.scalar_arrays(ARRAYS, 3)
        self.assertEqual((made, tests), (1, 1))
        self.assertIn("%a = alloca [4 x i32], align 4", self.body(text))
        # 2: none
        self.assertEqual(convert.scalar_arrays(ARRAYS, 2), (ARRAYS, 0, 0))

    def test_the_limit_on_the_command_line(self):
        import contextlib, io, sys
        def parse(*more):
            argv, err = sys.argv, io.StringIO()
            sys.argv = ["convert.py", "--clang-dir", "/nowhere", "--out", "/nowhere", *more]
            try:
                with contextlib.redirect_stderr(err):
                    convert.main()          # no file: nothing is converted, nothing is written
            except SystemExit as stop:
                return stop.code, err.getvalue()
            finally:
                sys.argv = argv
            return 0, err.getvalue()
        for bad in ("0", "-3", "many"):
            code, said = parse("--arrays", "scalars", "--arrays-limit", bad)
            self.assertEqual(code, 2, bad)
            self.assertIn("--arrays-limit", said)
            self.assertIn("not a number of elements", said)

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/clang"), "no clang of LLVM 18")
    def test_convert_takes_the_limit(self):
        import tempfile
        source = "int main(void) { int big[17]; int i; for (i = 0; i < 17; i++) big[i] = i; return big[3]; }\n"
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "big.c")
            with open(path, "w") as f:
                f.write(source)
            def notes(**more):
                return convert.convert(path, "/usr/lib/llvm-18/bin", "call", arrays="scalars", **more)[2]
            self.assertFalse(any(n.startswith("arrays:") for n in notes()))                     # 16
            self.assertFalse(any(n.startswith("arrays:") for n in notes(arrays_limit=16)))
            made = [n for n in notes(arrays_limit=20) if n.startswith("arrays:")]
            self.assertEqual(len(made), 1)
            self.assertTrue(made[0].startswith("arrays: 1 of 20 elements at most made locals"), made[0])

    def test_out_of_range(self):
        kept = self.body(convert.scalar_arrays(ARRAYS)[0])
        at = kept.index("entry.sa1.out:")
        # as written: the same access, out of range, to an array nothing else uses
        self.assertEqual(kept[at + 1:at + 4], ["%sa.t1.p = getelementptr [4 x i32], ptr %sa.a.mem, i32 0, i32 %nd.i",
                                               "%sa.t1.v = load i32, ptr %sa.t1.p", "ret i32 0"])
        stop = self.body(convert.scalar_arrays(ARRAYS, 16, "stop")[0])
        at = stop.index("entry.sa1.out:")
        self.assertEqual(stop[at + 1], "ret i32 0")
        self.assertFalse(any(".mem, " in l for l in stop))

    def test_nothing_to_do(self):
        self.assertEqual(convert.scalar_arrays(COUNT_TO), (COUNT_TO, 0, 0))
        text = ARRAYS.replace("ptr %a,", "ptr %b,").replace("ptr @g,", "ptr %b,").replace("[3 x i32], ptr %b", "[4 x i32], ptr %b")
        self.assertEqual(convert.scalar_arrays(text)[1], 0)

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/opt"), "no opt of LLVM 18")
    def test_llvm_takes_it(self):
        import subprocess
        for mode in ("access", "stop"):
            text = convert.scalar_arrays(ARRAYS, 16, mode)[0]
            done = subprocess.run(["/usr/lib/llvm-18/bin/opt", "-S", "-passes=verify,mem2reg", "-o", "-"],
                                  input=text, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertNotIn("%sa.a.0 = alloca", done.stdout)   # the locals are registers now


# down: the call is the last thing done. sum: n + sum(n - 1). count: a loop after the call.
# helper does not call itself.
RECURSION = """define dso_local i32 @down(i32 %n) #0 {
entry:
  %cmp = icmp sle i32 %n, 0
  br i1 %cmp, label %done, label %more

more:
  %sub = sub nsw i32 %n, 1
  %call = call i32 @down(i32 %sub)
  br label %done

done:
  %r = phi i32 [ 0, %entry ], [ %call, %more ]
  ret i32 %r
}

define dso_local i32 @sum(i32 %n) #0 {
entry:
  %cmp = icmp sle i32 %n, 0
  br i1 %cmp, label %done, label %more

more:
  %sub = sub nsw i32 %n, 1
  %call = call i32 @sum(i32 %sub)
  %add = add nsw i32 %n, %call
  br label %done

done:
  %r = phi i32 [ 0, %entry ], [ %add, %more ]
  ret i32 %r
}

define dso_local i32 @count(i32 %n) #0 {
entry:
  %cmp = icmp sle i32 %n, 0
  br i1 %cmp, label %done, label %more

more:
  %sub = sub nsw i32 %n, 1
  %call = call i32 @count(i32 %sub)
  br label %loop

loop:
  %r = phi i32 [ %call, %more ], [ %dec, %loop ]
  %dec = sub nsw i32 %r, 1
  %c = icmp sgt i32 %r, 0
  br i1 %c, label %loop, label %done

done:
  ret i32 1
}

define dso_local i32 @helper(i32 %x) #0 {
entry:
  %x.addr = alloca i32, align 4
  store i32 %x, ptr %x.addr, align 4
  %0 = load i32, ptr %x.addr, align 4
  ret i32 %0
}

define dso_local i32 @main() #0 {
entry:
  %k = alloca i32, align 4
  store i32 3, ptr %k, align 4
  %0 = load i32, ptr %k, align 4
  %a = call i32 @down(i32 %0)
  %b = call i32 @sum(i32 %0)
  %c = call i32 @count(i32 %0)
  %d = call i32 @helper(i32 %0)
  ret i32 0
}

attributes #0 = { noinline nounwind }
"""


class Recursion(unittest.TestCase):
    def test_calls_itself(self):
        self.assertEqual(convert.calls_itself(RECURSION), {"down", "sum", "count"})
        self.assertEqual(convert.calls_itself(CALLS), set())

    def test_nothing_to_do(self):
        # no function calls itself: the text is the one given, and LLVM is not run
        self.assertEqual(convert.loop_recursion(CALLS, "/nowhere"), (CALLS, [], []))

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/opt"), "no opt of LLVM 18")
    def test_loops(self):
        text, looped, still = convert.loop_recursion(RECURSION, "/usr/lib/llvm-18/bin")
        # the call that is last, and the one whose result is only added to: loops. Not the
        # one with a loop after its call.
        self.assertEqual((looped, still), (["down", "sum"], ["count"]))
        bodies = convert.functions_of(text)
        self.assertFalse(any("@down(" in l for l in bodies["down"]))
        self.assertTrue(any("@count(" in l for l in bodies["count"]))
        # the functions that do not call themselves, main among them, are as they were
        self.assertIn("%x.addr = alloca i32, align 4", bodies["helper"])
        self.assertIn("%k = alloca i32, align 4", bodies["main"])
        self.assertFalse(re.search(r"^attributes .*optnone", text, re.M))   # only while the passes ran
        self.assertFalse(re.search(r"\btail call\b", text))

    def compiled(self, source):
        return subprocess.run(["/usr/lib/llvm-18/bin/clang", "-x", "c", "-", "-S", "-emit-llvm", "-O0", "-Xclang", "-disable-O0-optnone",
                               "-fno-discard-value-names", "-w", "-o", "-"], input=source, capture_output=True, text=True, check=True).stdout

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/opt"), "no opt of LLVM 18")
    def test_what_follows_a_call_is_not_put_before_it(self):
        # f(1) calls f(1) for ever and never comes to what is after the call. LLVM's tail call
        # elimination puts that before the call, and there the run would end.
        for after, looped in (("t = x + 2147483647;", []), ("t = 5 / (x - x);", []), ("", ["f"]), ("t = (unsigned)x + 5u;", ["f"])):
            text = self.compiled("int f(int x) { int r, t; if (x <= 0) return 0; r = f(x); " + after + " return r; }\n"
                                 "int main(void) { return f(1); }\n")
            self.assertEqual(convert.loop_recursion(text, "/usr/lib/llvm-18/bin", "stop")[1], looped, after)

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/opt"), "no opt of LLVM 18")
    def test_llvm_works_out_nothing_where_a_run_can_end(self):
        text = "define i32 @main(i32 %x) {\n" + "\n".join("  " + l for l in (
            "%a = add nsw i32 2147483647, 1", "%b = sdiv i32 0, %x", "%c = add i32 2147483647, 1", "%d = sub i32 %x, %a",
            "%e = add nsw i32 %a, %d", "%f = mul nsw i32 %e, %c", "%g = srem i32 %f, %b", "ret i32 %g")) + "\n}\n"
        plain = subprocess.run(["/usr/lib/llvm-18/bin/opt", "-S", "-passes=instsimplify", "-o", "-"], input=text, capture_output=True, text=True).stdout
        self.assertNotIn("add nsw i32 2147483647, 1", plain)
        kept = convert.opt_keeping_ends(text, "/usr/lib/llvm-18/bin", "-passes=instsimplify").stdout
        self.assertEqual(convert.functions_of(kept)["main"], [
            "%a = add nsw i32 2147483647, 1", "%b = sdiv i32 0, %x", "%d = sub i32 %x, %a", "%e = add nsw i32 %a, %d",
            "%f = mul nsw i32 %e, -2147483648", "%g = srem i32 %f, %b", "ret i32 %g"])
        self.assertNotIn("cv.ends", kept)

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/clang"), "no clang of LLVM 18")
    def test_the_names_of_those_operations_are_no_names_of_the_program(self):
        # a function of the program under such a name would come back from LLVM as that operation (for
        # Linux, as the runner has it: for Windows clang writes the name with a mark before it)
        import tempfile
        plain_run = convert.run
        self.addCleanup(setattr, convert, "run", plain_run)
        convert.run = lambda cmd: plain_run([re.sub("^--target=.*", "--target=x86_64-unknown-linux-gnu", c) for c in cmd])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.c")
            with open(path, "w") as f:
                f.write('int h(int, int) __asm__("cv.ends.add.nsw.i32");\nint main(void) { return h(1, 2); }\n')
            with self.assertRaisesRegex(convert.Refused, "a name that has a meaning of its own"):
                convert.convert(path, "/usr/lib/llvm-18/bin", "call", overflow="stop", calls="inline", recursion="loop")

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/opt"), "no opt of LLVM 18")
    def test_a_local_that_is_read_before_it_is_written(self):
        # as in a function that is inlined (Lifetimes): each call of f has a y of its own
        main = "\nint main(void) { %s(3); return 0; }\n"
        for source, function in (
                ("int f(int x) { int y; if (x > 3) y = 0; while (y) ; if (x <= 0) return 0; return f(x - 1); }", "f"),
                ("int f(int x) { int y; if (x > 3) y = 0; while (y) ; if (x <= 0) return 0; return f(x - 1) + f(x - 2); }", "f"),
                ("int g(int); int f(int x) { int y; if (x > 3) y = 0; while (y) ; return g(x - 1); }\n"
                 "int g(int x) { if (x <= 0) return 0; return f(x - 1) + 1; }", "g"),
                ("int f(int x) { if (x > 3) { while (f(x - 1) == 7) ; return 5; } }", "f")):        # the result, where one is read
            with self.assertRaises(convert.Refused) as e:
                convert.check_recursive_locals(self.compiled(source + main % function))
            self.assertIn("is read before it is written", str(e.exception))
        for source, function in (
                ("int f(int x) { int y; if (x > 3) y = 0; else y = 1; while (y) y--; if (x <= 0) return 0; return f(x - 1); }", "f"),
                ("int f(int x) { if (x > 3) { f(x - 1); f(x - 2); } }", "f"),                       # the result, which nothing reads
                ("int h(int x) { int y; if (x > 3) y = 0; return y; }", "h")):                       # not recursive: check_lifetimes'
            convert.check_recursive_locals(self.compiled(source + main % function))

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/opt"), "no opt of LLVM 18")
    def test_no_accumulator_where_overflow_ends_the_run(self):
        text, looped, still = convert.loop_recursion(RECURSION, "/usr/lib/llvm-18/bin", "stop")
        # sum's loop would add in the other order under nsw: sum is left calling itself
        self.assertEqual((looped, still), (["down"], ["count", "sum"]))
        self.assertTrue(any("@sum(" in l for l in convert.functions_of(text)["sum"]))
        self.assertNotIn("%accumulator", text)


class PureInputs(unittest.TestCase):
    def test_a_name(self):
        self.assertEqual(convert.pure_input("nondet", "", ("nondet",)), (True, ""))
        self.assertEqual(convert.pure_input("__VERIFIER_nondet_int", "", ("nondet",))[0], False)
        self.assertEqual(convert.pure_input("READ", "i32 %p", ("nondet", "READ")),
                         (True, "on the list of pure inputs, arguments not passed on"))

    def test_a_name_that_ends_in_a_star(self):
        listed = ("nondet", "__VERIFIER_nondet_*")
        for name in ("__VERIFIER_nondet_int", "__VERIFIER_nondet_uchar", "__VERIFIER_nondet_"):
            self.assertEqual(convert.pure_input(name, "", listed), (True, ""))
        for name in ("__VERIFIER_assume", "x__VERIFIER_nondet_int", "__VERIFIER_nondet", "min"):
            self.assertEqual(convert.pure_input(name, "", listed)[0], False)

    def test_a_star_elsewhere_is_a_letter(self):
        self.assertEqual(convert.pure_input("ab", "", ("a*b",))[0], False)


IN = "__VERIFIER_nondet_int"
COUNTS_DOWN = "int main(void) { int x = __VERIFIER_nondet_int(); while (x > 0) x = x - 1; return 0; }\n"
NORETURN_NOTE = f"noreturn: taken out of the declaration of {IN}, on the list of pure inputs"


@unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/clang"), "no clang of LLVM 18")
class InputsDeclaredNoreturn(unittest.TestCase):
    """A pure input returns a value, also where the program declares it noreturn, as
    termination-bwb/reverse-bits1 of sv-benchmarks does: what is converted is the program
    without the attribute, to the byte. Nothing else in the file loses it."""

    def convert(self, source, listed=("nondet", "__VERIFIER_nondet_*"), name="t.c", **more):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "header.h"), "w") as f:
                f.write("#define START 5\n")
            path = os.path.join(d, name)
            with open(path, "wb") as f:
                f.write(source.encode("latin-1"))
            return convert.convert(path, "/usr/lib/llvm-18/bin", "call", listed=listed, **{"overflow": "stop", "calls": "inline", **more})

    def refused(self, source, *words, **more):
        with self.assertRaises(convert.Refused) as raised:
            self.convert(source, **more)
        for word in words:
            self.assertIn(word, str(raised.exception))

    def as_without(self, source, plain, note=NORETURN_NOTE, **more):
        """plain: the program without the attribute, or what is made of it"""
        name, text, notes, params = self.convert(source, **more)
        self.assertEqual(notes.count(note), 1, source)
        self.assertEqual((name, text, [n for n in notes if n != note], params),
                         self.convert(plain, **more) if isinstance(plain, str) else plain, source)
        return text

    def test_the_program_is_the_one_without_the_attribute(self):
        plain = f"extern int {IN} ();\n" + COUNTS_DOWN
        for more in ({}, {"name": "t.i"}, {"overflow": "wrap"}):
            made = self.convert(plain, **more)
            self.assertIn("arith.cmpi sgt", made[1])        # the loop is there
            for declaration in (f"extern int {IN} () __attribute__ ((__noreturn__));",       # as in reverse-bits1
                                f"int {IN}(void) __attribute__((noreturn));",
                                f"int {IN}(void)__attribute__((nothrow,noreturn,cold));",
                                f"extern int {IN} (void) __attribute__ ((__nothrow__ , __leaf__)) __attribute__ ((__noreturn__));",
                                f"extern int {IN} (void)\n     __attribute__ ((\n       __noreturn__ ));",
                                f"int {IN}(void);\nint {IN}(void) __attribute__((noreturn));\nint {IN}(void);",
                                f"int a(void), {IN}(void) __attribute__((noreturn)), b(void);"):
                self.as_without(declaration + "\n" + COUNTS_DOWN, made, **more)
        self.as_without(plain.replace(" ();", " () __attribute__ ((__noreturn__));"), plain, calls="refuse")

    def test_an_input_that_is_only_called_after_another_one(self):
        # clang drops what follows the first call, here with the declaration of what is called there:
        # that the second does not return either is seen once the first does
        main = f"int main(void) {{ int x; {IN}(); x = __VERIFIER_nondet_uchar(); while (x > 0) x = x - __VERIFIER_nondet_uchar(); return 0; }}\n"
        declare = f"int {IN}(void) %s;\nunsigned char __VERIFIER_nondet_uchar(void) %s;\n"
        word = "__attribute__((noreturn))"
        text = self.as_without(declare % (word, word) + main, declare % ("", "") + main,
                               f"noreturn: taken out of the declaration of {IN}, __VERIFIER_nondet_uchar, on the list of pure inputs")
        self.assertIn("call @input___VERIFIER_nondet_uchar", text)

    def test_every_other_function_keeps_it(self):
        declare = f"int {IN}(void) __attribute__((noreturn));\n"
        main = f"int main(void) {{ int x = {IN}(); if (x == 3) stop(); while (x > 0) x = x - 1; return 0; }}\n"
        self.refused(declare + "void stop(void) __attribute__((noreturn));\n" + main,
                     "stop is declared noreturn and is not a function known to end the process")
        aborts = "void abort(void) __attribute__((noreturn));\nvoid stop(void) { abort(); }\n"
        self.as_without(declare + aborts + main, f"int {IN}(void);\n" + aborts + main)
        self.assertTrue(any("1 calls that end the run made a return" in n for n in self.convert(declare + aborts + main)[2]))
        # not on the list of pure inputs: nothing says that it returns
        self.refused(declare + COUNTS_DOWN, f"{IN} is declared noreturn and is not a function known to end the process", listed=("nondet",))

    def test_written_in_another_way_the_call_is_refused_as_before(self):
        for declaration in (f"__attribute__((noreturn)) int {IN}(void);", f"_Noreturn int {IN}(void);", f"int __attribute__((noreturn)) {IN}(void);",
                            f"#define GONE __attribute__((noreturn))\nint {IN}(void) GONE;",
                            f"typedef int input(void) __attribute__((noreturn));\ninput {IN};"):
            self.refused(declaration + "\n" + COUNTS_DOWN, f"{IN} is a pure input and is declared noreturn", "clang has dropped")
            self.refused(declaration + "\n" + COUNTS_DOWN, IN, calls="refuse")

    def test_only_the_word_goes_and_everything_stays_where_it_was(self):
        gone = f"extern int {IN} () __attribute__ ((__noreturn__, cold));"
        kept = f"""char c = '"', *s = "int {IN}() __attribute__((noreturn));"; /* int {IN}() __attribute__((noreturn)); */
// int {IN}() __attribute__((noreturn));
#pragma don't
void abort(void) __attribute__((noreturn)); int my{IN}(void) __attribute__((noreturn)); int noreturn;
int {IN}_2(void) __attribute__((noreturn)); int (*{IN}_3)(void) __attribute__((noreturn));
"""
        self.assertEqual(convert.inputs_return(kept + gone + kept, {IN}), kept + gone.replace("__noreturn__", " " * 12) + kept)
        self.assertEqual(convert.inputs_return(kept + gone + kept, set()), kept + gone + kept)

    def test_it_is_still_the_same_file_to_clang(self):
        # its name, what it includes from its own folder, bytes that are not UTF-8, other ends of lines
        body = ('#include "header.h"\r\n/* caf\xe9 */\r\n' "int main(void) { int x = __VERIFIER_nondet_int() + START; "
                "if (__LINE__ != 4 || sizeof(__FILE__) < 4) return 1; while (x > 0) x = x - 1; return 0; }\r\n")
        self.as_without(f"int {IN}(void) __attribute__((noreturn));\r\n" + body, f"int {IN}(void);\r\n" + body)
        # and what it reads there, in each of the two times after the first, is the file but for the word
        read, plain_run = [], convert.run

        def run(cmd):
            if "-remap-file" in cmd:
                instead = cmd[cmd.index("-remap-file") + 2].split(";")
                self.assertEqual(instead[0], cmd[-1])
                with open(instead[1], "rb") as f:
                    read.append(f.read())
            return plain_run(cmd)
        self.addCleanup(setattr, convert, "run", plain_run)
        convert.run = run
        self.convert(f"int {IN}(void) __attribute__((noreturn));\r\n" + body)
        self.assertEqual(read, [(f"int {IN}(void) __attribute__((        ));\r\n" + body).encode("latin-1")] * 2)

    def test_what_follows_the_first_call_is_checked_as_ever(self):
        # a local of the loop's body that is read before it is written there (check_scopes)
        main = f"int main(void) {{ int x = {IN}(); while (x > 0) {{ int y; if (x == 5) y = 1; x = x - y; }} return 0; }}\n"
        for attribute in ("", " __attribute__((noreturn))"):
            self.refused(f"int {IN}(void){attribute};\n" + main, "scope: %y, a local of main")

    def test_nothing_is_said_of_an_attribute_that_stays(self):
        # main does not call it, so the program is converted
        source = f"_Noreturn int {IN}_2(void);\nint unused(void) {{ return {IN}_2(); }}\nint {IN}(void);\n" + COUNTS_DOWN
        self.assertFalse(any(n.startswith("noreturn") for n in self.convert(source)[2]))

    def test_any_other_file_is_given_to_clang_as_before(self):
        commands, plain_run = [], convert.run
        self.addCleanup(setattr, convert, "run", plain_run)
        convert.run = lambda cmd: commands.append(cmd) or plain_run(cmd)
        self.convert(f"void abort(void) __attribute__((noreturn));\nint {IN}(void);\n" + COUNTS_DOWN)
        # a function of the file is no input, its body says what it does: this one does not return
        self.refused(f"int {IN}(void) __attribute__((noreturn));\nint {IN}(void) {{ for (;;) ; }}\n" + COUNTS_DOWN)
        self.assertEqual(len([c for c in commands if c[0].endswith("/clang")]), 4)      # of each the module, and the scopes of its locals
        self.assertFalse(any("-remap-file" in c for c in commands))


# int main(void) { int x = 1; CALL; while (x == 0) { } return 0; }   (clang 18 -O0, x in memory)
EXTERNAL = """define dso_local i32 @main() #0 {
entry:
  %retval = alloca i32, align 4
  %x = alloca i32, align 4
  store i32 0, ptr %retval, align 4
  store i32 1, ptr %x, align 4
  CALL
  br label %while.cond

while.cond:
  %0 = load i32, ptr %x, align 4
  %cmp = icmp eq i32 %0, 0
  br i1 %cmp, label %while.body, label %while.end

while.body:
  br label %while.cond

while.end:
  ret i32 0
}

DECLARE
"""


def external(call, declare):
    return EXTERNAL.replace("CALL", call).replace("DECLARE", declare)


class ExternalCalls(unittest.TestCase):
    """A call to a function without a body is not left out because its result is not used."""
    def refused(self, text, *words, nondet="call", listed=convert.PURE_INPUTS):
        with self.assertRaises(convert.Refused) as raised:
            convert.prepare(text, nondet, listed)
        for word in words:
            self.assertIn(word, str(raised.exception))

    def test_memset_memcpy_memmove(self):
        # __builtin_memset(&x, 0, sizeof x): dropped, x stayed 1 and the loop was never
        # entered (a wrong true); with a byte of 1 in place of x = 0, a wrong false
        self.refused(external("call void @llvm.memset.p0.i64(ptr align 4 %x, i8 0, i64 4, i1 false)",
                              "declare void @llvm.memset.p0.i64(ptr, i8, i64, i1)"),
                     "llvm.memset.p0.i64", "writes memory")
        for name in ("llvm.memcpy.p0.p0.i32", "llvm.memmove.p0.p0.i32"):
            self.refused(external(f"call void @{name}(ptr align 4 %x, ptr align 4 @zero, i32 4, i1 false)",
                                  f"declare void @{name}(ptr, ptr, i32, i1)"), name, "writes memory")
        # the library's own, whose result (the pointer) is not used
        for name in ("memset", "memcpy", "memmove"):
            self.refused(external(f"%call = call ptr @{name}(ptr noundef %x, ptr noundef @zero, i64 noundef 4)",
                                  f"declare ptr @{name}(ptr noundef, ptr noundef, i64 noundef)"), name, "writes memory")

    def test_an_unknown_function_that_returns_nothing(self):
        # extern void init(int *); init(&x);   may store 0 to x; may not come back
        self.refused(external("call void @init(ptr noundef %x)", "declare void @init(ptr noundef)"),
                     "init", "without a body", "may write memory", "signal handler", "not come back")
        # and with no argument: globals, atexit, signal are within its reach
        self.refused(external("call void @tick()", "declare void @tick()"), "tick", "without a body")
        self.refused(external("call void @tick()", "declare void @tick()"), "tick", nondet="oracle")

    def test_an_unknown_function_that_returns_a_pointer(self):
        self.refused(external("%call = call ptr @signal(i32 noundef 6, ptr noundef @h)",
                              "declare ptr @signal(i32 noundef, ptr noundef)"), "signal", "returns ptr")

    def test_an_unknown_function_that_returns_an_integer_is_a_call(self):
        # extern int get(int *); x = get(&x);  outside every cycle: not a parameter, a call
        # that the analysis refuses (it was a parameter: any value, nothing else done)
        text, notes = convert.prepare(external("%call = call i32 @get(ptr noundef %x)\n  store i32 %call, ptr %x, align 4",
                                               "declare i32 @get(ptr noundef)"), "call")
        self.assertIn("call i32 @__external_get.i32()", text)
        self.assertNotIn("%nd.get", text)
        self.assertEqual(notes, ["get() outside every cycle: external call (not on the list of pure inputs)"])
        mlir = convert.Emitter("f", text, notes).emit()[0]
        self.assertIn("func.func private @external_get_i32() -> i32\n", mlir)
        self.assertNotIn("gg.pure_input", mlir)

    def test_a_pure_input_is_as_before(self):
        text, notes = convert.prepare(external("%call = call i32 @nondet()\n  store i32 %call, ptr %x, align 4",
                                               "declare i32 @nondet(...)"), "call")
        self.assertIn("@main(i32 %nd.x, i32 %nd.nondet1)", text)
        self.assertEqual(notes, ["nondet() outside every cycle: parameter %nd.nondet1"])

    def test_the_oracle_reads_every_function_as_before(self):
        # --nondet=oracle is the reading of the benchmark this converter was written for
        text, notes = convert.prepare(external("%call = call i32 @get()\n  store i32 %call, ptr %x, align 4",
                                               "declare i32 @get()"), "oracle")
        self.assertEqual(notes, ["get() outside every cycle: parameter %nd.get1"])

    def test_a_pure_input_that_returns_nothing_or_takes_a_pointer(self):
        star = ("nondet", "__VERIFIER_nondet_*")
        # void __VERIFIER_nondet_memory(void *, size_t): the name is on the list, and it writes
        self.refused(external("call void @__VERIFIER_nondet_memory(ptr noundef %x, i64 noundef 4)",
                              "declare void @__VERIFIER_nondet_memory(ptr noundef, i64 noundef)"),
                     "__VERIFIER_nondet_memory", "pure input returns an integer", listed=star)
        self.refused(external("%call = call i32 @__VERIFIER_nondet_fill(ptr noundef %x)",
                              "declare i32 @__VERIFIER_nondet_fill(ptr noundef)"),
                     "__VERIFIER_nondet_fill", "with a pointer", listed=star)

    def test_markers_are_dropped(self):
        text, notes = convert.prepare(external("call void @llvm.donothing()", "declare void @llvm.donothing()"), "call")
        self.assertNotIn("call", convert.main_body(text)[2].__str__())
        self.assertEqual(notes, ["call to llvm.donothing dropped (no effect on a run)"])


# Programs with a function that main calls, each with what is wrong in it. LLVM's inliner
# puts llvm.lifetime markers round the locals of the function (here: memory from alloca).
LIFETIME = {
    "clean": ("""extern int __VERIFIER_nondet_int(void);
int f(int x) { int *p = __builtin_alloca(sizeof(int)); *p = x; while (*p > 0) { *p = *p - 1; } return *p; }
int main(void) { return f(__VERIFIER_nondet_int()); }
""", None),
    "alias_same": ("""extern int __VERIFIER_nondet_int(void);
int f(int x) { int *p = __builtin_alloca(sizeof(int)); int *q = p; *p = x; while (*q > 0) { *p = *q - 1; } return *q; }
int main(void) { return f(__VERIFIER_nondet_int()); }
""", None),
    "use_after_return": ("""extern int __VERIFIER_nondet_int(void);
int *f(int x) { int *p = __builtin_alloca(sizeof(int)); *p = x; return p; }
int main(void) { int *q = f(__VERIFIER_nondet_int()); while (*q > 0) { *q = *q - 1; } return 0; }
""", "is used after the function it is a local of has returned"),
    "use_after_scope_array": ("""int *f(void) { int a[2]; a[0] = 3; a[1] = 0; return a; }
int main(void) { int *q = f(); while (q[0] > 0) { q[0] = q[0] - 1; } return 0; }
""", "is used after the function it is a local of has returned"),
    "escape_global": ("""extern int __VERIFIER_nondet_int(void);
int *g;
void f(int x) { int *p = __builtin_alloca(sizeof(int)); *p = x; g = p; }
int main(void) { f(__VERIFIER_nondet_int()); while (*g > 0) { *g = *g - 1; } return 0; }
""", "has its address stored"),
    "stale_value": ("""int f(int c) { int *p = __builtin_alloca(sizeof(int)); if (c) *p = 0; return *p; }
int main(void) { int i = 0, r = 1; while (r != 0) { r = f(i == 0); i = i + 1; } return 0; }
""", "is read before it is written"),
    "stale_value_decides": ("""int f(int c) { int *p = __builtin_alloca(sizeof(int)); if (c) *p = 1; return *p; }
int main(void) { int i = 0, r = 1; while (r != 0) { r = f(i == 0); i = i + 1; } return 0; }
""", "is read before it is written"),
    "read_before_init": ("""int f(void) { int *p = __builtin_alloca(sizeof(int)); while (*p > 0) { *p = *p - 1; } return 0; }
int main(void) { return f(); }
""", "is read before it is written"),
    "alias_mixed": ("""extern int __VERIFIER_nondet_int(void);
int f(int c) { int *p = __builtin_alloca(sizeof(int)); int *q = __builtin_alloca(sizeof(int)); int *r;
  *p = 5; *q = 5; r = c ? p : q; while (*r > 0) { *r = *r - 1; } return *p + *q; }
int main(void) { return f(__VERIFIER_nondet_int()); }
""", "is pointed to by a pointer that may point elsewhere too"),
    # a local of the function that mem2reg makes a value: f falls off its end where n < 0
    "no_return_value": ("""extern int __VERIFIER_nondet_int(void);
int f(int n) { if (n >= 0) { return n; } }
int main(void) { int r = f(__VERIFIER_nondet_int()); while (r > 0) { r = r - 1; } return 0; }
""", "is read before it is written"),
    "return_value_on_every_path": ("""extern int __VERIFIER_nondet_int(void);
int f(int n) { if (n >= 0) { return n; } return 0; }
int main(void) { int r = f(__VERIFIER_nondet_int()); while (r > 0) { r = r - 1; } return 0; }
""", None),
}

# main after the inliner and mem2reg: a.01-alloca of sv-benchmarks in small (one cell, one loop)
MARKED = """define dso_local i32 @main() #0 {
entry:
  %0 = alloca i8, i64 4, align 16
  %call = call i32 @nondet()
  call void @llvm.lifetime.start.p0(i64 4, ptr %0)
  FIRST
  br label %while.cond.i

while.cond.i:
  %1 = load i32, ptr %0, align 4
  %cmp.i = icmp sgt i32 %1, 0
  br i1 %cmp.i, label %while.body.i, label %f.exit

while.body.i:
  %sub.i = sub nsw i32 %1, 1
  store i32 %sub.i, ptr %0, align 4
  br label %while.cond.i

f.exit:
  call void @llvm.lifetime.end.p0(i64 4, ptr %0)
  LAST
  ret i32 0
}
"""


def marked(first="store i32 %call, ptr %0, align 4", last=""):
    return MARKED.replace("FIRST", first).replace("LAST", last)


class Lifetimes(unittest.TestCase):
    """A local of an inlined function: used only in its lifetime, and written before it is read."""
    def kinds(self, text):
        return sorted({kind for _, kind, _ in convert.lifetime_findings(text)})

    def test_nothing_to_say(self):
        self.assertEqual(convert.lifetime_findings(marked()), [])
        # no marker: a local of main, whose lifetime is the run
        self.assertEqual(convert.lifetime_findings(
            "\n".join(l for l in marked(first="").splitlines() if "llvm.lifetime" not in l)), [])

    def test_read_first(self):
        self.assertEqual(self.kinds(marked(first="")), ["read first"])
        # a store of one byte of four is not a write of the whole
        self.assertEqual(self.kinds(marked(first="store i8 0, ptr %0, align 4")), ["read first"])
        # nor a store through a pointer into it
        self.assertEqual(self.kinds(marked(first="%p = getelementptr i8, ptr %0, i64 0\n  store i32 0, ptr %p, align 4")),
                         ["read first"])

    def test_after_end(self):
        self.assertEqual(self.kinds(marked(last="%late = load i32, ptr %0, align 4")), ["after end"])
        self.assertEqual(self.kinds(marked(last="store i32 0, ptr %0, align 4")), ["after end"])
        self.assertEqual(self.kinds(marked(last="%p = getelementptr i8, ptr %0, i64 1\n  %late = load i8, ptr %p, align 1")),
                         ["after end"])

    def test_a_second_lifetime_starts_unwritten(self):
        # the call again, and a read before its write: what the first call left is no value
        again = "call void @llvm.lifetime.start.p0(i64 4, ptr %0)\n  %stale = load i32, ptr %0, align 4"
        self.assertEqual(self.kinds(marked(last=again)), ["read first"])
        written = "call void @llvm.lifetime.start.p0(i64 4, ptr %0)\n  store i32 1, ptr %0, align 4\n  %ok = load i32, ptr %0, align 4"
        self.assertEqual(self.kinds(marked(last=written)), [])

    def test_escape_and_mixed(self):
        self.assertEqual(self.kinds(marked(first="store i32 %call, ptr %0, align 4\n  store ptr %0, ptr @g, align 8")), ["escape"])
        self.assertEqual(self.kinds(marked(first="store i32 %call, ptr %0, align 4\n  %n = ptrtoint ptr %0 to i64")), ["escape"])
        self.assertEqual(self.kinds(marked(first="store i32 %call, ptr %0, align 4\n  %r = select i1 true, ptr %0, ptr @g")), ["mixed"])

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/clang"), "no clang of LLVM 18")
    def test_the_programs(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            for name, (source, why) in LIFETIME.items():
                path = os.path.join(d, name + ".c")
                with open(path, "w") as f:
                    f.write(source)
                args = dict(listed=("nondet", "__VERIFIER_nondet_*"), calls="inline", cells="typed", allocas="arguments",
                            arrays="scalars")
                if why is None:
                    self.assertIn("func.func @wdk_" + name, convert.convert(path, "/usr/lib/llvm-18/bin", "call", **args)[1], name)
                    continue
                with self.assertRaises(convert.Refused, msg=name) as raised:
                    convert.convert(path, "/usr/lib/llvm-18/bin", "call", **args)
                self.assertIn("lifetime: ", str(raised.exception), name)
                self.assertIn(why, str(raised.exception), name)


# Programs with a local of a block, or a volatile object, each with what is refused in it.
SCOPES = {
    "written_each_time": ("""extern int __VERIFIER_nondet_int(void);
int main(void) { int r = __VERIFIER_nondet_int(); while (r > 0) { int x; x = r - 1; r = x; } return 0; }
""", None),
    "entered_once": ("""int main(void) { int x; while (x != 0) { x = 0; } return 0; }
""", None),
    "kept_from_the_time_before": ("""int main(void) { int first = 1; int r = 1;
  while (r != 0) { int x; if (first) x = 5; else x = x - 1; first = 0; r = x; } return 0; }
""", "scope: %x, a local of main, is a new object each time its block is entered"),
    "kept_and_never_zero": ("""int main(void) { int first = 1; int r = 1;
  while (r != 0) { int x; if (first) x = 1; first = 0; r = x; } return 0; }
""", "scope: %x, a local of main, is a new object each time its block is entered"),
    "array_kept": ("""int main(void) { int first = 1; int r = 1;
  while (r != 0) { int a[2]; if (first) { a[0] = 3; a[1] = 0; } else a[0] = a[0] - 1; first = 0; r = a[0]; } return 0; }
""", "scope: %a, a local of main, is a new object each time its block is entered"),
    "kept_in_a_function": ("""int f(void) { int first = 1; int r = 1;
  while (r != 0) { int x; if (first) x = 5; else x = x - 1; first = 0; r = x; } return 0; }
int main(void) { return f(); }
""", "scope: %x, a local of f, is a new object each time its block is entered"),
    # refused though right: a store to one element is not a store of the whole
    "array_written_each_time": ("""extern int __VERIFIER_nondet_int(void);
int main(void) { int r = __VERIFIER_nondet_int();
  while (r > 0) { int a[2]; a[0] = r - 1; a[1] = 0; r = a[0] + a[1]; } return 0; }
""", "scope: %a, a local of main, is a new object each time its block is entered"),
    "used_after_its_block": ("""int main(void) { int *p; { int x = 0; p = &x; } while (*p) { } return 0; }
""", "scope: %x, a local of main, is used after its block was left"),
    "volatile_global": ("""volatile int v;
int main(void) { while (v) { } return 0; }
""", "volatile: an access to an object that may change between two reads of it"),
    "volatile_local": ("""int main(void) { volatile int v = 0; while (v) { } return 0; }
""", "volatile: "),
    "volatile_through_a_pointer": ("""int main(void) { int a = 4; volatile int *p = &a; a = a - 4; if (*p != 0) { return 1; } return 0; }
""", "volatile: "),
    "volatile_in_a_function_not_called": ("""volatile int v;
int g(void) { return v; }
int main(void) { return 0; }
""", "volatile: "),
    "volatile_struct_copy": ("""struct S { int a[8]; };
volatile struct S s; struct S t;
int main(void) { t = s; return 0; }
""", "volatile: "),
}


class Scopes(unittest.TestCase):
    """The local of a block is a new object each time the block is entered; a volatile
    object may change between two reads."""
    def test_what_is_volatile(self):
        for line in ("%0 = load volatile i32, ptr @v, align 4", "store volatile i32 0, ptr %v, align 4",
                     "%1 = load atomic volatile i32, ptr @v seq_cst, align 4",
                     "%2 = atomicrmw volatile add ptr @v, i32 1 seq_cst",
                     "%3 = cmpxchg volatile ptr @v, i32 0, i32 1 seq_cst seq_cst",
                     "%4 = cmpxchg weak volatile ptr @v, i32 0, i32 1 seq_cst seq_cst",
                     "call void @llvm.memcpy.p0.p0.i64(ptr align 4 @t, ptr align 4 @s, i64 32, i1 true)",
                     "call void @llvm.memset.p0.i64(ptr align 4 @t, i8 0, i64 32, i1 true)"):
            with self.assertRaises(convert.Refused, msg=line):
                convert.no_volatile("define i32 @main() {\n  " + line + "\n  ret i32 0\n}\n")
        for line in ("%0 = load i32, ptr @volatile, align 4", "store i32 0, ptr %volatile.addr, align 4",
                     "call void @llvm.memcpy.p0.p0.i64(ptr align 4 @t, ptr align 4 @s, i64 32, i1 false)"):
            convert.no_volatile("define i32 @main() {\n  " + line + "\n  ret i32 0\n}\n")

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/clang"), "no clang of LLVM 18")
    def test_the_programs(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            for name, (source, why) in SCOPES.items():
                path = os.path.join(d, name + ".c")
                with open(path, "w") as f:
                    f.write(source)
                args = dict(listed=("nondet", "__VERIFIER_nondet_*"), calls="inline", cells="typed", allocas="arguments",
                            arrays="scalars")
                if why is None:
                    self.assertIn("func.func @wdk_" + name, convert.convert(path, "/usr/lib/llvm-18/bin", "call", **args)[1], name)
                    continue
                with self.assertRaises(convert.Refused, msg=name) as raised:
                    convert.convert(path, "/usr/lib/llvm-18/bin", "call", **args)
                self.assertIn(why, str(raised.exception), name)


# main as prepare leaves it: x is read on a way with no store (the else side), y never before one
UNWRITTEN = """define dso_local i32 @main(i32 %nd.x, i32 %nd.y, i32 %nd.c1) #0 {
entry:
  %x = alloca i32, align 4
  %y = alloca i32, align 4
  %nd.cell1 = alloca i32, align 4
  store i32 %nd.x, ptr %x, align 4
  store i32 %nd.y, ptr %y, align 4
  store i32 %nd.c1, ptr %nd.cell1, align 4
  %c = load i32, ptr %nd.cell1, align 4
  store i32 %c, ptr %y, align 4
  %t = icmp ne i32 %c, 0
  br i1 %t, label %then, label %join

then:
  store i32 1, ptr %x, align 4
  br label %join

join:
  %a = load i32, ptr %x, align 4
  %b = load i32, ptr %y, align 4
  %s = add i32 %a, %b
  ret i32 %s
}
"""

# what a program reads before it writes, and what the conversion must have in it for that
READS = {
    "scalar": ("int main(void) { int x; int a = x; int b = x; if (a != b) { while (1) { } } return 0; }", 2),
    "scalar_written": ("int main(void) { int x; x = 3; int a = x; int b = x; if (a != b) { while (1) { } } return 0; }", 0),
    "scalar_on_one_way": ("""extern int __VERIFIER_nondet_int(void);
int main(void) { int x; if (__VERIFIER_nondet_int()) x = 1; int a = x; int b = x; if (a != b) { while (1) { } } return 0; }""", 2),
    "scalar_through_a_pointer": ("""int get(int *p) { return *p; }
int main(void) { int x; int a = get(&x); int b = get(&x); if (a != b) { while (1) { } } return 0; }""", 2),
    "scalar_written_through_a_pointer": ("""void set(int *p) { *p = 5; }
int main(void) { int x; set(&x); while (x != x) { } return 0; }""", 0),
    "element": ("int main(void) { int a[2]; a[0] = 0; int p = a[1]; int q = a[1]; if (p != q) { while (1) { } } return 0; }", 2),
    "field": ("""struct S { int x; int y; };
int main(void) { struct S s; s.x = 0; int p = s.y; int q = s.y; if (p != q) { while (1) { } } return 0; }""", 2),
    "cell": ("int main(void) { int *p = __builtin_alloca(sizeof(int)); int a = *p; int b = *p; if (a != b) { while (1) { } } return 0; }", 2),
    "global": ("int g; int main(void) { while (g != g) { } return 0; }", 0),
}


class Unwritten(unittest.TestCase):
    """What the program has not written is a new value at each read, not one value."""
    def test_a_load_that_a_store_always_comes_before_is_left(self):
        text, made = convert.fresh_locals(UNWRITTEN)
        self.assertEqual(made, 1)
        # x: a bit, false at entry, true after the store; the load is the held value or a new one
        self.assertIn("  %uw.x = alloca i1\n", text)
        self.assertIn("  store i1 false, ptr %uw.x\n", text)
        self.assertIn("  store i32 1, ptr %x, align 4\n  store i1 true, ptr %uw.x\n", text)
        self.assertIn("  %uw.h1 = load i32, ptr %x\n  %uw.s1 = load i1, ptr %uw.x\n"
                      "  %uw.a1 = call i32 @__input___unwritten.i32()\n"
                      "  %a = select i1 %uw.s1, i32 %uw.h1, i32 %uw.a1\n", text)
        self.assertIn("declare i32 @__input___unwritten.i32()", text)
        # its parameter is no longer what it holds
        self.assertIn("  store i32 0, ptr %x\n", text)
        self.assertNotIn("store i32 %nd.x, ptr %x", text)
        # y is written before it is read on every way: as it was
        self.assertNotIn("%uw.y", text)
        self.assertIn("  %b = load i32, ptr %y, align 4\n", text)
        # the result of a pure input is a value, and its cell is written
        self.assertNotIn("%uw.nd", text)

    def test_nothing_to_do_is_the_same_text(self):
        written = UNWRITTEN.replace("  br i1 %t, label %then, label %join", "  br label %then")
        self.assertEqual(convert.fresh_locals(written), (written, 0))

    def test_what_is_an_initial_value(self):
        self.assertTrue(convert.is_initial("%nd.x", "%x"))
        self.assertTrue(convert.is_initial("%nd.bytes3", "%0"))
        self.assertFalse(convert.is_initial("%nd.__VERIFIER_nondet_int1", "%0"))
        self.assertFalse(convert.is_initial("%nd.x", "%y"))
        self.assertEqual(convert.initial_values(UNWRITTEN), {"%nd.x": "%x", "%nd.y": "%y"})
        self.assertIsNone(convert.read_unwritten(UNWRITTEN, {"%nd.x": "%x", "%nd.y": "%y"}))
        left = UNWRITTEN.replace("%s = add i32 %a, %b", "%s = add i32 %nd.x, %b")
        self.assertEqual(convert.read_unwritten(left, {"%nd.x": "%x"}), "%s = add i32 %nd.x, %b")

    def test_the_elements_of_a_small_array(self):
        text = """define dso_local i32 @main(i32 %nd.i) #0 {
entry:
  %a = alloca [2 x i32], align 4
  %p0 = getelementptr inbounds [2 x i32], ptr %a, i64 0, i64 0
  store i32 7, ptr %p0, align 4
  %idx = sext i32 %nd.i to i64
  %pi = getelementptr inbounds [2 x i32], ptr %a, i64 0, i64 %idx
  store i32 9, ptr %pi, align 4
  %p1 = getelementptr inbounds [2 x i32], ptr %a, i64 0, i64 1
  %v = load i32, ptr %p1, align 4
  %w = load i32, ptr %pi, align 4
  %s = add i32 %v, %w
  ret i32 %s
}
"""
        fixed = convert.scalar_arrays(text)[0]
        self.assertNotIn("unwritten", fixed)
        fresh = convert.scalar_arrays(text, unwritten="fresh")[0]
        self.assertIn("%sa.a.0.w = alloca i1", fresh)
        self.assertIn("store i1 false, ptr %sa.a.1.w", fresh)
        # a[0] = 7
        self.assertIn("store i32 7, ptr %sa.a.0\n  store i1 true, ptr %sa.a.0.w", fresh)
        # a[i] = 9: written where i is the element, as it was elsewhere
        self.assertRegex(fresh, r"(%sa\.t\d+)\.w1 = load i1, ptr %sa\.a\.1\.w\n"
                                r"  \1\.wn1 = select i1 \1\.c1, i1 true, i1 \1\.w1\n"
                                r"  store i1 \1\.wn1, ptr %sa\.a\.1\.w")
        # v = a[1]: what it holds, or a new value
        self.assertRegex(fresh, r"(%sa\.u\d+)\.h = load i32, ptr %sa\.a\.1\n  \1\.s = load i1, ptr %sa\.a\.1\.w\n"
                                r"  \1\.a = call i32 @__input___unwritten\.i32\(\)\n"
                                r"  %v = select i1 \1\.s, i32 \1\.h, i32 \1\.a")
        # w = a[i]: the element and its bit by the same select
        self.assertRegex(fresh, r"(%sa\.t\d+)\.set = select i1 \1\.c1, i1 \1\.w1, i1 \1\.w0\n"
                                r"  \1\.any = call i32 @__input___unwritten\.i32\(\)\n"
                                r"  %w = select i1 \1\.set, i32 \1\.held, i32 \1\.any")

    def test_a_memory_of_main_has_marks_and_a_global_has_none(self):
        text = """@g = dso_local global i32 0, align 4
define dso_local i32 @main(i32 %nd.x) #0 {
entry:
  %x = alloca i32, align 4
  store i32 %nd.x, ptr %x, align 4
  %a = load i32, ptr %x, align 4
  store i32 %a, ptr @g, align 4
  store i32 2, ptr %x, align 4
  %b = load i32, ptr @g, align 4
  ret i32 %b
}
"""
        mlir = convert.Emitter("f", text, [], unwritten="fresh").emit()[0]
        self.assertIn("%m_x = memref.alloca() : memref<1xi32>", mlir)
        self.assertIn("%w_x = memref.alloca() : memref<1xi8>", mlir)
        self.assertNotIn("%w_g", mlir)
        # what prepare gave x is no write: nothing is stored, and the mark is not set
        self.assertNotIn("memref.store %nd_x", mlir)
        self.assertEqual(len(re.findall(r"memref\.store \S+, %w_x\[", mlir)), 1)
        self.assertEqual(len(re.findall(r"call @input___unwritten_i32", mlir)), 1)
        fixed = convert.Emitter("f", text, []).emit()[0]
        self.assertIn("memref.store %nd_x, %m_x", fixed)
        self.assertNotIn("unwritten", fixed)

    def test_fresh_is_what_is_chosen(self):
        import inspect
        self.assertEqual(inspect.signature(convert.convert).parameters["unwritten"].default, "fresh")
        with open(convert.__file__) as f:
            source = f.read()
        at = source.index('"--unwritten"')
        self.assertIn('default="fresh"', source[at:at + 80])
        # nothing sets the other reading: it is given, or it is not there
        self.assertEqual(len(re.findall(r'unwritten\s*=\s*"fixed"', source)), 2)   # Emitter's and scalar_arrays' own default

    @unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/clang"), "no clang of LLVM 18")
    def test_the_programs(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            for name, (source, reads) in READS.items():
                path = os.path.join(d, name + ".c")
                with open(path, "w") as f:
                    f.write(source)
                args = dict(listed=("nondet", "__VERIFIER_nondet_*"), calls="inline", cells="typed", allocas="arguments",
                            arrays="scalars")
                mlir = convert.convert(path, "/usr/lib/llvm-18/bin", "call", **args)[1]
                self.assertEqual(len(re.findall(r"= call @input___unwritten_i32\(\)", mlir)), reads, name)
                fixed = convert.convert(path, "/usr/lib/llvm-18/bin", "call", unwritten="fixed", **args)[1]
                self.assertNotIn("unwritten", fixed, name)


# r = c ? 7 : <no value>;  while (r > 0) r--;   (after mem2reg)
NO_VALUE = """define dso_local i32 @main(i32 %nd.c) #0 {
entry:
  %tobool = icmp ne i32 %nd.c, 0
  br i1 %tobool, label %set, label %join

set:
  br label %join

join:
  %r = phi i32 [ 7, %set ], [ VALUE, %entry ]
  br label %while.cond

while.cond:
  %r.0 = phi i32 [ %r, %join ], [ %dec, %while.body ]
  %cmp = icmp sgt i32 %r.0, 0
  br i1 %cmp, label %while.body, label %while.end

while.body:
  %dec = sub i32 %r.0, 1
  br label %while.cond

while.end:
  ret i32 0
}
"""


class NoValue(unittest.TestCase):
    """undef, poison and freeze are three things, and none of them is one parameter."""
    def refused(self, text, *words, **how):
        with self.assertRaises(convert.Refused) as raised:
            convert.Emitter("f", text, [], **how).emit()
        for word in words:
            self.assertIn(word, str(raised.exception))

    def test_undef_is_refused_in_a_cycle_or_not(self):
        # outside every cycle too: the phi is undef, and each of its uses may see another value
        self.refused(NO_VALUE.replace("VALUE", "undef"), "undef of type i32", "each use may see another value")
        # as an operand in the cycle
        self.refused(NO_VALUE.replace("VALUE", "0").replace("sub i32 %r.0, 1", "sub i32 %r.0, undef"), "undef of type i32")
        # as what a branch tests
        self.refused(NO_VALUE.replace("VALUE", "0").replace("icmp sgt i32 %r.0, 0", "icmp sgt i32 undef, 0"), "branch on it is undefined")

    def test_poison_is_not_undef(self):
        self.refused(NO_VALUE.replace("VALUE", "poison"), "poison of type i32", "no run may branch on")
        with self.assertRaises(convert.Refused) as raised:
            convert.Emitter("f", NO_VALUE.replace("VALUE", "poison"), []).emit()
        self.assertNotIn("undef", str(raised.exception))

    def test_freeze_is_refused(self):
        # one arbitrary value for all its uses: not converted, and not taken for its operand
        text = NO_VALUE.replace("VALUE", "%fr").replace("join:\n", "join:\n  %fr = freeze i32 undef\n", 1)
        text = text.replace("  %fr = freeze i32 undef\n  %r = phi i32 [ 7, %set ], [ %fr, %entry ]",
                            "  %r1 = phi i32 [ 7, %set ], [ 0, %entry ]\n  %r = freeze i32 %r1")
        self.refused(text, "freeze")
        self.refused(text, "freeze", undef="parameter")

    def test_a_value_on_every_path_is_converted(self):
        text = convert.Emitter("f", NO_VALUE.replace("VALUE", "0"), []).emit()[0]
        self.assertIn("func.func @f", text)

    def test_the_reading_of_the_benchmark_on_request(self):
        # --undef=parameter: one more parameter, as every file of this benchmark was made
        notes = []
        text, params = convert.Emitter("f", NO_VALUE.replace("VALUE", "undef"), notes, undef="parameter").emit()
        self.assertEqual(notes, ["undef of type i32: parameter %undef1"])
        self.assertIn("%undef1: i32", text)

    def test_the_reading_of_the_benchmark_is_never_the_default(self):
        import inspect
        self.assertEqual(inspect.signature(convert.Emitter.__init__).parameters["undef"].default, "refuse")
        self.assertEqual(inspect.signature(convert.convert).parameters["undef"].default, "refuse")
        # nothing in the converter names the mode but the option, its two tests and its texts
        source = open(convert.__file__).read()
        self.assertEqual(len(re.findall(r'undef\s*!=\s*"parameter"', source)), 2)
        self.assertEqual(len(re.findall(r'undef\s*=\s*"parameter"', source)), 0)
        self.assertIn('default="refuse"', source[source.index('"--undef"'):source.index('"--undef"') + 80])

    def test_an_uninitialised_pointer_read_as_an_integer(self):
        text = NO_VALUE.replace("VALUE", "%n").replace("join:\n", "join:\n  %n64 = ptrtoint ptr undef to i64\n  %n = trunc i64 %n64 to i32\n", 1)
        text = text.replace("  %n64 = ptrtoint ptr undef to i64\n  %n = trunc i64 %n64 to i32\n  %r = phi",
                            "  %r = phi").replace("entry:\n", "entry:\n  %n64 = ptrtoint ptr undef to i64\n  %n = trunc i64 %n64 to i32\n", 1)
        self.refused(text, "undef of type ptr")
        notes = []
        convert.Emitter("f", text, notes, undef="parameter").emit()
        self.assertEqual(notes, ["an uninitialised pointer read as an integer: parameter %ptr1"])


class NotOfIntegers(unittest.TestCase):
    """What the emitter has no words for is refused: it used to end in an AttributeError,
    and one such file ended a whole run."""
    def test_select_of_pointers(self):
        text = COUNT_TO.replace("  %inc = add nsw i32 %c.0, 1",
                                "  %p = select i1 %cmp, ptr null, ptr null\n  %inc = add nsw i32 %c.0, 1")
        with self.assertRaisesRegex(convert.Refused, "select that is not of integers"):
            emit(text, "wrap")

    def test_cast_of_a_vector(self):
        text = COUNT_TO.replace("  %inc = add nsw i32 %c.0, 1",
                                "  %w = zext <2 x i8> zeroinitializer to <2 x i32>\n  %inc = add nsw i32 %c.0, 1")
        with self.assertRaisesRegex(convert.Refused, "zext that is not between integers"):
            emit(text, "wrap")

    def test_integers_are_as_before(self):
        text = COUNT_TO.replace("  %inc = add nsw i32 %c.0, 1",
                                "  %s = select i1 %cmp, i32 %c.0, i32 7\n  %inc = add nsw i32 %c.0, 1")
        self.assertIn("arith.select", emit(text, "wrap")[0])


# int *i = alloca(sizeof(int)); int *c = alloca(sizeof(int)); *i = 0; while (*i <= 10) { (*i)++; }
# and four more cells, each with one thing done to it that keeps it in memory
CELLS = """define dso_local i32 @main(i32 %nd.n) #0 {
entry:
  %0 = alloca i8, i64 4, align 16
  %1 = alloca i8, i64 4, align 16
  %2 = alloca i8, i64 4, align 16
  %3 = alloca i8, i64 3, align 16
  %4 = alloca i8, i64 8, align 16
  %5 = alloca i8, i64 4, align 16
  store i32 0, ptr %0, align 4
  %b = load i8, ptr %1, align 1
  %q = getelementptr inbounds i8, ptr %2, i64 1
  store i64 0, ptr %4, align 8
  store ptr %5, ptr %4, align 8
  br label %while.cond

while.cond:
  %i = load i32, ptr %0, align 4
  %w = load i32, ptr %1, align 4
  %cmp = icmp sle i32 %i, 10
  br i1 %cmp, label %while.body, label %while.end

while.body:
  %6 = alloca i8, i64 4, align 16
  store i32 %i, ptr %6, align 4
  %inc = add nsw i32 %i, 1
  store i32 %inc, ptr %0, align 4
  br label %while.cond

while.end:
  %7 = alloca i8, i64 2, align 16
  %8 = load i16, ptr %7, align 2
  ret i32 0
}
"""


class TypedCells(unittest.TestCase):
    def body(self, text):
        return [l.strip() for l in text.split("\n")]

    def test_which_cells(self):
        text, made = convert.typed_cells(CELLS)
        body = self.body(text)
        self.assertEqual(made, 2)
        # read and written as one i32, and as one i16 outside every cycle (moved to entry)
        self.assertIn("%0 = alloca i32, align 4", body)
        # (and given a name: a number cannot be defined before the numbers under it)
        self.assertIn("%nd.cell.7 = alloca i16, align 2", body)
        self.assertLess(body.index("%nd.cell.7 = alloca i16, align 2"), body.index("while.cond:"))
        self.assertIn("%8 = load i16, ptr %nd.cell.7, align 2", body)
        self.assertNotIn("%7", text)
        # read at two types; an offset; no integer of 3 bytes; the pointer itself stored,
        # and the cell it is stored in; a cell made in a cycle
        for kept, size in (("%1", 4), ("%2", 4), ("%3", 3), ("%4", 8), ("%5", 4), ("%6", 4)):
            self.assertIn(f"{kept} = alloca i8, i64 {size}, align 16", body)

    def test_a_cell_starts_as_a_parameter(self):
        text, _ = convert.typed_cells(CELLS)
        body = self.body(text)
        self.assertIn("define dso_local i32 @main(i32 %nd.n, i32 %nd.bytes0, i16 %nd.bytes1) #0 {", body)
        self.assertIn("store i32 %nd.bytes0, ptr %0, align 4", body)
        self.assertIn("store i16 %nd.bytes1, ptr %nd.cell.7, align 2", body)
        # the parameter is stored before the program's own first store
        self.assertLess(body.index("store i32 %nd.bytes0, ptr %0, align 4"), body.index("store i32 0, ptr %0, align 4"))

    def test_nothing_to_do_is_the_same_text(self):
        self.assertEqual(convert.typed_cells(COUNT_TO), (COUNT_TO, 0))


# int n = nondet(); if (n < 1) return 0; char *s = alloca(n); s[n-1] = 0;
# char *p = s; while (*p != 0) p++; return (int)p;
WALK = """define dso_local i32 @main(i32 %nd.n) #0 {
entry:
  %cmp = icmp slt i32 %nd.n, 1
  br i1 %cmp, label %out, label %make

make:
  %conv = sext i32 %nd.n to i64
  %0 = alloca i8, i64 %conv, align 16
  %sub = sub i32 %nd.n, 1
  %idx = sext i32 %sub to i64
  %end = getelementptr inbounds i8, ptr %0, i64 %idx
  store i8 0, ptr %end, align 1
  br label %while.cond

while.cond:
  %p = phi ptr [ %0, %make ], [ %next, %while.body ]
  %1 = load i8, ptr %p, align 1
  %go = icmp ne i8 %1, 0
  br i1 %go, label %while.body, label %done

while.body:
  %next = getelementptr inbounds i8, ptr %p, i32 1
  br label %while.cond

done:
  %r = ptrtoint ptr %p to i32
  br label %out

out:
  %ret = phi i32 [ 0, %entry ], [ %r, %done ]
  ret i32 %ret
}
"""


class OffsetPointers(unittest.TestCase):
    def body(self, text):
        return [l.strip() for l in text.split("\n")]

    def test_a_pointer_is_an_offset(self):
        text, made, forwarded = convert.offset_pointers(WALK)
        body = self.body(text)
        self.assertEqual(made, ["%0"])
        # the alloca: that many elements of the type it is read at
        self.assertIn("%0 = alloca i8, i64 %conv", body)
        # getelementptr adds, with the index at 64 bits; a phi of pointers is a phi of offsets
        self.assertIn("%off.end = add i64 0, %idx", body)
        self.assertIn("%off.next = add i64 %off.p, 1", body)
        self.assertIn("%off.p = phi i64 [ 0, %make ], [ %off.next, %while.body ]", body)
        # an access is at (memory, offset)
        self.assertIn("%at.1 = getelementptr i8, ptr %0, i64 %off.end", body)
        self.assertIn("store i8 0, ptr %at.1", body)
        self.assertNotIn("ptr %p", text)

    def test_what_main_returns_is_dropped(self):
        text, _, _ = convert.offset_pointers(WALK)
        self.assertIn("ret i32 0", text)
        self.assertNotIn("ptrtoint", text)
        self.assertNotIn("%ret = phi", text)

    def test_a_difference_of_pointers_that_is_only_returned_is_dropped(self):
        # strlen: return p - s
        text = WALK.replace("  %r = ptrtoint ptr %p to i32",
                            "  %a = ptrtoint ptr %p to i64\n  %b = ptrtoint ptr %0 to i64\n"
                            "  %d = sub i64 %a, %b\n  %r = trunc i64 %d to i32")
        text, made, _ = convert.offset_pointers(text)
        self.assertEqual(made, ["%0"])
        self.assertNotIn("ptrtoint", text)
        self.assertNotIn("%d = sub", text)

    def test_values_that_only_read_each_other_are_dropped(self):
        # strrchr: the last place found, null at first, carried round the loop and returned
        text = WALK.replace("  %1 = load i8, ptr %p, align 1",
                            "  %last = phi ptr [ null, %make ], [ %seen, %while.body ]\n  %1 = load i8, ptr %p, align 1") \
                   .replace("  %next = getelementptr inbounds i8, ptr %p, i32 1",
                            "  %hit = icmp eq i8 %1, 47\n  %seen = select i1 %hit, ptr %p, ptr %last\n"
                            "  %next = getelementptr inbounds i8, ptr %p, i32 1") \
                   .replace("  %r = ptrtoint ptr %p to i32", "  %r = ptrtoint ptr %last to i32")
        text, made, _ = convert.offset_pointers(text)
        self.assertEqual(made, ["%0"])
        self.assertNotIn("%last", text)
        self.assertNotIn("%seen", text)

    def test_arithmetic_that_can_end_a_run_stays(self):
        # under --signed-overflow=stop a run ends where nsw arithmetic overflows; a division traps
        for kept in ("%d = sub nsw i64 %a, %b", "%d = add nuw i64 %a, %b", "%d = sdiv i64 %a, %b"):
            text = WALK.replace("  %r = ptrtoint ptr %p to i32",
                                "  %a = ptrtoint ptr %p to i64\n  %b = ptrtoint ptr %0 to i64\n"
                                f"  {kept}\n  %r = trunc i64 %d to i32")
            out, made, _ = convert.offset_pointers(text)
            self.assertEqual(made, [], kept)       # the memory is left: its pointer is made an integer
            self.assertEqual(out, text, kept)

    def test_the_store_is_forwarded_and_the_load_stays(self):
        text, _, forwarded = convert.offset_pointers(WALK)
        body = self.body(text)
        self.assertEqual(forwarded, 1)
        at = body.index("%at.2 = getelementptr i8, ptr %0, i64 %off.p")
        self.assertEqual(body[at + 1:at + 4],
                         ["%fwd.1.mem = load i8, ptr %at.2",
                          "%fwd.1.hit = icmp eq i64 %off.p, %off.end",
                          "%1 = select i1 %fwd.1.hit, i8 0, i8 %fwd.1.mem"])

    def test_another_store_on_the_way_is_followed_by_a_cell(self):
        # the loop also writes the memory: what was stored at the end may be gone, so a
        # local holds what is at that offset, and each store on the way gives it its value
        # where its offset is that one
        text = WALK.replace("  %next = getelementptr inbounds i8, ptr %p, i32 1",
                            "  store i8 7, ptr %p, align 1\n  %next = getelementptr inbounds i8, ptr %p, i32 1")
        out, _, forwarded = convert.offset_pointers(text)
        body = self.body(out)
        self.assertEqual(forwarded, 1)
        self.assertEqual(body[body.index("entry:") + 1], "%shd.1 = alloca i8")
        at = body.index("store i8 0, ptr %at.1")
        self.assertEqual(body[at + 1], "store i8 0, ptr %shd.1")
        at = body.index("%fwd.1.mem = load i8, ptr %at.2")
        self.assertEqual(body[at + 1:at + 4],
                         ["%fwd.1.cell = load i8, ptr %shd.1",
                          "%fwd.1.hit = icmp eq i64 %off.p, %off.end",
                          "%1 = select i1 %fwd.1.hit, i8 %fwd.1.cell, i8 %fwd.1.mem"])
        at = body.index("store i8 7, ptr %at.3")
        self.assertEqual(body[at + 1:at + 5],
                         ["%shd.1.u.while.body.1.old = load i8, ptr %shd.1",
                          "%shd.1.u.while.body.1.hit = icmp eq i64 %off.p, %off.end",
                          "%shd.1.u.while.body.1.new = select i1 %shd.1.u.while.body.1.hit, i8 7, i8 %shd.1.u.while.body.1.old",
                          "store i8 %shd.1.u.while.body.1.new, ptr %shd.1"])
        # a store after the loop is on no way to the load: forwarded as it is, no cell
        text = WALK.replace("  %r = ptrtoint ptr %p to i32", "  store i8 7, ptr %p, align 1\n  %r = ptrtoint ptr %p to i32")
        out, _, forwarded = convert.offset_pointers(text)
        self.assertEqual(forwarded, 1)
        self.assertNotIn("%shd.", out)

    def test_no_cell_where_a_store_on_the_way_may_come_without_the_first(self):
        # the store of the end is on one side of a branch only: the store in the loop is
        # passed after it, and also without it
        text = WALK.replace("  store i8 0, ptr %end, align 1\n  br label %while.cond",
                            "  %c = icmp slt i32 %nd.n, 9\n  br i1 %c, label %put, label %skip\n\n"
                            "put:\n  store i8 0, ptr %end, align 1\n  br label %skip\n\n"
                            "skip:\n  br label %while.cond") \
                   .replace("[ %0, %make ]", "[ %0, %skip ]") \
                   .replace("  %next = getelementptr inbounds i8, ptr %p, i32 1",
                            "  store i8 7, ptr %p, align 1\n  %next = getelementptr inbounds i8, ptr %p, i32 1")
        out, made, forwarded = convert.offset_pointers(text)
        self.assertEqual(made, ["%0"])
        self.assertEqual(forwarded, 0)
        self.assertNotIn("%shd.", out)

    def test_a_store_in_a_cycle_is_not_forwarded(self):
        text = WALK.replace("  %1 = load i8, ptr %p, align 1", "  store i8 0, ptr %p, align 1\n  %1 = load i8, ptr %p, align 1") \
                   .replace("  store i8 0, ptr %end, align 1\n", "")
        self.assertEqual(convert.offset_pointers(text)[2], 0)

    def test_which_memories_are_left(self):
        left = lambda text: convert.offset_pointers(text)[1] == []
        call = WALK.replace("  %r = ptrtoint ptr %p to i32", "  %r = call i32 @f(ptr %p)")
        self.assertTrue(left(call))                                   # passed to a call
        kept = WALK.replace("  br label %while.cond\n\nwhile.cond:",
                            "  store ptr %0, ptr @g, align 8\n  br label %while.cond\n\nwhile.cond:")
        self.assertTrue(left(kept))                                   # the pointer stored
        two = WALK.replace("  %go = icmp ne i8 %1, 0", "  %w = load i32, ptr %p, align 4\n  %go = icmp ne i8 %1, 0") \
                  .replace("  %r = ptrtoint ptr %p to i32", "  %r = add i32 %w, 0")
        self.assertTrue(left(two))                                    # read at two types
        wide = WALK.replace("getelementptr inbounds i8, ptr %p, i32 1", "getelementptr inbounds i32, ptr %p, i32 1")
        self.assertTrue(left(wide))                                   # moved by another element size
        null = WALK.replace("[ %next, %while.body ]", "[ null, %while.body ]")
        self.assertTrue(left(null))                                   # joined with what is no pointer into it
        loop = WALK.replace("  %1 = load i8, ptr %p, align 1", "  %2 = alloca i8, i64 %conv, align 16\n  %1 = load i8, ptr %p, align 1")
        self.assertEqual(convert.offset_pointers(loop)[1], ["%0"])    # an alloca in a cycle: not that one
        self.assertEqual(convert.offset_pointers(COUNT_TO), (COUNT_TO, [], 0))

    def test_each_read_of_what_is_unwritten_is_a_new_value(self):
        text, made, _ = convert.offset_pointers(WALK)
        fixed = convert.Emitter("f", text, [], "wrap", made).emit()[0]
        self.assertNotIn("unwritten", fixed)
        self.assertNotIn("%w_0", fixed)
        notes = []
        mlir = convert.Emitter("f", text, notes, "wrap", made, unwritten="fresh").emit()[0]
        # a second memory of the same extent says which elements were written
        self.assertIn("%w_0: memref<?xi8> {llvm.noalias}", mlir)
        self.assertRegex(mlir, r"%fitm1 = arith\.cmpi eq, %cnt1, %ext1 : index\n"
                               r"  %fitw1 = arith\.cmpi eq, %cnt1, %wext1 : index\n"
                               r"  %fit1 = arith\.andi %fitm1, %fitw1 : i1")
        self.assertIn("func.func private @input___unwritten_i8() -> i8 attributes {gg.pure_input}", mlir)
        # every load of the memory: what it holds where the mark is set, a new value where not
        loads = re.findall(r"= memref\.load %m_0\[", mlir)
        self.assertTrue(loads)
        self.assertEqual(len(re.findall(r"= memref\.load %w_0\[", mlir)), len(loads))
        self.assertEqual(len(re.findall(r"= call @input___unwritten_i8\(\) : \(\) -> i8", mlir)), len(loads))
        self.assertRegex(mlir, r"%held(\d+) = memref\.load %m_0\[(\S+)\] : memref<\?xi8>\n"
                               r"  %mark\1 = memref\.load %w_0\[\2\] : memref<\?xi8>\n"
                               r"  %set\1 = arith\.cmpi ne, %mark\1, \S+ : i8\n"
                               r"  %any\1 = call @input___unwritten_i8\(\) : \(\) -> i8\n"
                               r"  \S+ = arith\.select %set\1, %held\1, %any\1 : i8")
        # every store sets the mark at the same index
        stores = re.findall(r"memref\.store \S+, %m_0\[(\S+)\]", mlir)
        self.assertEqual(stores, re.findall(r"memref\.store \S+, %w_0\[(\S+)\]", mlir))
        self.assertTrue(any(n.startswith("unwritten: ") for n in notes))

    def test_the_memory_is_an_argument(self):
        text, made, _ = convert.offset_pointers(WALK)
        notes = []
        mlir = convert.Emitter("f", text, notes, "wrap", made).emit()[0]
        self.assertIn("%m_0: memref<?xi8> {llvm.noalias}", mlir)
        self.assertNotIn("memref.alloca", mlir)
        # a run goes on only where the count is the extent the caller gave
        self.assertRegex(mlir, r"%ext1 = memref\.dim %m_0, %c_index_0 : memref<\?xi8>\n"
                               r"  %cnt1 = arith\.index_cast %conv : i64 to index\n"
                               r"  %fit1 = arith\.cmpi eq, %cnt1, %ext1 : index\n"
                               r"  cf\.cond_br %fit1, \^allocated_1, \^stop_other_extent")
        self.assertIn("^stop_other_extent:\n  return", mlir)
        self.assertIn("memref.load %m_0[", mlir)

    def test_an_alloca_of_several_elements_is_refused(self):
        # without the option it was taken for one element
        with self.assertRaisesRegex(convert.Refused, "alloca of a number of elements"):
            emit(WALK.replace("  %r = ptrtoint ptr %p to i32", "  %r = add i32 0, 0")
                     .replace("%p = phi ptr [ %0, %make ], [ %next, %while.body ]", "%i = phi i64 [ 0, %make ], [ %n2, %while.body ]\n  %p = getelementptr i8, ptr %0, i64 %i")
                     .replace("  %next = getelementptr inbounds i8, ptr %p, i32 1", "  %n2 = add i64 %i, 1"), "wrap")


N = "int nondet(void);\n"
EVEN_ODD = N + """int isEven(int n);
int isOdd(int n) { if (n == 0) return 0; else if (n == 1) return 1; else return isEven(n - 1); }
int isEven(int n) { if (n == 0) return 1; else if (n == 1) return 0; else return isOdd(n - 1); }
int main(void) { int n = nondet(); if (n < 0) return 0; if (isOdd(n) > 0) return 1; return 0; }
"""
FACT = "int fact(int x) { if (x > 1) { int y = fact(x - 1); return y * x; } return 1; }\n"
HANOI = "int h(int n) { if (n <= 1) return 1; return 2 * h(n - 1) + 1; }\n"


@unittest.skipUnless(os.path.exists("/usr/lib/llvm-18/bin/opt"), "no clang and opt of LLVM 18")
class RecursionReturns(unittest.TestCase):
    """--mutual-recursion=inline and --recursion-returns=forward|slice, on C given to clang:
    what is converted and what is refused as before. No function is known by its name.
    Each by itself: here an option that is not given is off (--recursion-returns: forward),
    and so is --recursion-stack, which takes what they leave."""

    def convert(self, source, overflow="stop", **more):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.c")
            with open(path, "w") as f:
                f.write(source)
            return convert.convert(path, "/usr/lib/llvm-18/bin", "call", overflow=overflow, calls="inline", recursion="loop",
                                   **{"mutual": "refuse", "returns": "forward", "stack": "refuse", **more})

    def refused(self, source, overflow="stop", **more):
        with self.assertRaises(convert.Refused) as e:
            self.convert(source, overflow, **more)
        return str(e.exception)

    def test_nothing_changes_without_the_options(self):
        for source in (EVEN_ODD, N + FACT + "int main(void) { fact(nondet()); return 0; }\n"):
            self.assertIn("call i32 @", self.refused(source))

    def test_two_functions_that_call_each_other(self):
        # one inlining makes isOdd call itself; its call is then passed on by two phis to
        # the return, which tail call elimination does not take: forward makes it the last act
        self.assertIn("call i32 @isOdd", self.refused(EVEN_ODD, mutual="inline", returns="keep"))
        name, text, notes, _ = self.convert(EVEN_ODD, mutual="inline", returns="forward")
        self.assertNotIn("call", text)
        self.assertTrue(any("mutual recursion: isEven put in place of its calls, in isOdd" in n for n in notes))
        self.assertTrue(any("recursion returns (forward)" in n for n in notes))
        # the value is the one the program computes: main's test of it is still there
        self.assertIn("arith.cmpi sgt, %retval_0_i", text)

    def test_which_of_the_two_is_kept(self):
        ll = lambda body: ("define i32 @a(i32 %x) {\nentry:\n  %r = call i32 @b(i32 %x)\n  ret i32 %r\n}\n\n"
                           "define i32 @b(i32 %x) {\nentry:\n  %r = call i32 @a(i32 %x)\n  ret i32 %r\n}\n\n"
                           "define i32 @main() {\nentry:\n" + body + "  ret i32 0\n}\n")
        self.assertEqual(convert.mutual_pair(ll("  %p = call i32 @b(i32 1)\n"), set()), ("b", "a"))
        self.assertEqual(convert.mutual_pair(ll("  %p = call i32 @a(i32 1)\n"), set()), ("a", "b"))
        # both called from outside: the one defined first
        self.assertEqual(convert.mutual_pair(ll("  %p = call i32 @b(i32 1)\n  %q = call i32 @a(i32 1)\n"), set()),
                         ("a", "b"))
        # main does not reach them; the address of one is taken
        self.assertIsNone(convert.mutual_pair(ll(""), set()))
        self.assertIsNone(convert.mutual_pair(ll("  %p = call i32 @b(i32 1)\n  store ptr @a, ptr null\n"), set()))
        # one takes a variable number of arguments; main is one of the two
        self.assertIsNone(convert.mutual_pair(ll("  %p = call i32 @b(i32 1)\n").replace("@a(i32 %x) {", "@a(i32 %x, ...) {"), set()))
        self.assertIsNone(convert.mutual_pair("define i32 @a() {\nentry:\n  %r = call i32 @main()\n  ret i32 %r\n}\n\n"
                                              "define i32 @main() {\nentry:\n  %r = call i32 @a()\n  ret i32 %r\n}\n", set()))

    def test_llvm_works_out_nothing_while_it_puts_one_in_the_other(self):
        # 2147483647 + 1 ends the run, and LLVM's inliner would write -2147483648 for it
        text = ("define i32 @a(i32 %x) {\nentry:\n  %r = call i32 @b(i32 %x, i32 2147483647)\n  ret i32 %r\n}\n\n"
                "define i32 @b(i32 %x, i32 %k) {\nentry:\n  %t = add nsw i32 %k, 1\n  %r = call i32 @a(i32 %t)\n  ret i32 %r\n}\n\n"
                "define i32 @main() {\nentry:\n  %p = call i32 @a(i32 1)\n  ret i32 0\n}\n")
        out, made = convert.merge_mutual(text, "/usr/lib/llvm-18/bin")
        self.assertEqual(made, [("a", "b")])
        self.assertRegex("\n".join(convert.functions_of(out)["a"]), r"add nsw i32 2147483647, 1")

    def test_a_local_of_one_of_the_two_that_is_read_before_it_is_written(self):
        # each call has a y of its own, which only some calls write
        source = N + ("int b(int n);\nint a(int n) { int y; if (n > 3) y = 0; while (y) ; if (n <= 0) return 0; return b(n - 1); }\n"
                      "int b(int n) { if (n <= 0) return 0; return a(n - 1); }\nint main(void) { return a(nondet()); }\n")
        self.assertIn("a local of a, which is called again before it returns, is read before it is written",
                      self.refused(source, mutual="inline"))
        self.assertNotIn("call", self.convert(source.replace("y = 0;", "y = 0; else y = 0;"), mutual="inline")[1])

    def test_cycles_of_calls_that_are_left_alone(self):
        three = N + ("int c(int n);\nint a(int n) { if (n <= 0) return 0; return c(n - 1); }\n"
                     "int b(int n) { if (n <= 0) return 0; return a(n - 1); }\n"
                     "int c(int n) { if (n <= 0) return 0; return b(n - 1); }\n"
                     "int main(void) { return a(nondet()); }\n")
        self.assertIn("call i32 @", self.refused(three, mutual="inline", returns="slice"))   # some call of the cycle
        own = N + ("int b(int n);\nint a(int n) { if (n <= 0) return 0; if (n == 7) return a(n - 2); return b(n - 1); }\n"
                   "int b(int n) { if (n <= 0) return 0; return a(n - 1); }\n"
                   "int main(void) { return a(nondet()); }\n")
        self.assertIn("call i32 @", self.refused(own, mutual="inline", returns="slice"))

    def test_a_value_nothing_reads(self):
        source = N + FACT + "int main(void) { fact(nondet()); return 0; }\n"
        self.assertIn("call i32 @fact", self.refused(source, returns="forward"))   # y * x is not y
        name, text, notes, _ = self.convert(source, returns="slice")
        self.assertNotIn("call", text)
        self.assertNotIn("muli", text)                          # what was worked out after the call
        self.assertIn("^stop_signed_overflow", text)            # x - 1, before the call, still ends a run
        self.assertTrue(any("recursion returns (slice): fact" in n and "1 of them where a run can end" in n
                            for n in notes))

    def test_a_value_that_is_read(self):
        # by main
        self.assertIn("call i32 @fact", self.refused(
            N + FACT + "int main(void) { int r = fact(nondet()); if (r > 3) { while (1) { } } return 0; }\n",
            returns="slice"))
        # by a loop of the function itself
        self.assertIn("call i32 @rec", self.refused(
            N + "int rec(int a) { if (a == 0) return 0; int r = rec(a - 1); int c = r; while (c > 0) c--; return 1 + r; }\n"
                "int main(void) { int i = nondet(); if (i <= 0) return 0; rec(i); return 0; }\n", returns="slice"))
        # by the next call to itself
        self.assertIn("call i32 @g", self.refused(
            N + "int g(int x) { if (x <= 0) return 1; return g(g(x - 1) - 1); }\n"
                "int main(void) { g(nondet()); return 0; }\n", returns="slice"))

    def test_a_branch_that_looks_at_the_value(self):
        t = N + "int t(int a) { if (a <= 0) return 0; int r = t(a - 1); if (r > 5) return 1; return r + 1; }\n"
        for main in ("t(nondet()); return 0;", "int i = nondet(); if (i > 3) t(i); return i;"):
            _, text, notes, _ = self.convert(t + f"int main(void) {{ {main} }}\n", returns="slice")
            self.assertNotIn("call", text)
            self.assertNotIn("arith.addi", text)                # r + 1 is gone, and the branch before it
            self.assertTrue(any("recursion returns (slice): t" in n and "nothing reads the result" in n for n in notes))
        # r + 1 can overflow: a run that ended there would go on here
        on = t + "int main(void) { t(nondet()); while (1) ; }\n"
        self.assertIn("call i32 @t", self.refused(on, returns="slice"))
        self.assertNotIn("call", self.convert(on, "wrap", returns="slice")[1])
        # main goes on by the value
        self.assertIn("call i32 @t", self.refused(t + "int main(void) { if (t(nondet()) > 3) while (1) ; return 0; }\n", returns="slice"))
        # on the way to the return: a loop, one more call, a call of a function that may not come back, a store, a load
        for way in ("while (1) ;", "r = u(r);", "r = v(r);", "w();", "k = r;", "r = k;"):
            for returns in ("forward", "slice"):
                self.assertIn("call i32 @u", self.refused(
                    N + "int k; int v(int x) { while (x > 7) ; return x; }\nvoid w(void) { while (1) ; }\n"
                        f"int u(int a) {{ if (a <= 0) return 0; int r = u(a - 1); if (r > 5) {way} return r; }}\n"
                        "int main(void) { u(nondet()); return 0; }\n", returns=returns), way)

    def test_a_branch_after_the_call_and_the_same_value(self):
        # forward: main goes on by the value, which is the one the program works out
        source = N + ("int d(int n) { int r, t = 0; if (n <= 0) return n; r = d(n - 2); if (r == 0) t = 1; return %s; }\n"
                      "int main(void) { int x = nondet(); while (d(x) < 0) { x = x + 2; } return 0; }\n")
        self.assertNotIn("call", self.convert(source % "r", returns="forward")[1])
        for returns in ("forward", "slice"):
            self.assertIn("call i32 @d", self.refused(source % "r + t", returns=returns))

    ENDS = ("void abort(void) __attribute__((noreturn));\nvoid exit(int) __attribute__((noreturn));\n"
            "void stop(void) { abort(); }\nvoid other(void) { }\nint k;\n")

    def test_a_value_by_which_main_only_chooses_its_end(self):
        source = N + self.ENDS + HANOI + "int main(void) { int r = h(nondet()); %s return 0; }\n"
        for then in ("if (r == 2) abort();", "if (r == 2) stop();", "if (r > 3) return 1;", "switch (r) { case 1: return 2; case 5: exit(0); }",
                     "if ((r >> 1) + 7 > 9) return 1;", "return r;"):
            for overflow in ("stop", "wrap"):
                _, text, notes, _ = self.convert(source % then, overflow, returns="slice")
                self.assertNotIn("call", text, then)
                self.assertNotIn("muli", text)                  # 2 * h(n - 1) + 1
                self.assertTrue(any("recursion returns (slice): h" in n and "main reads the result only to choose how it ends" in n for n in notes))
            self.assertIn("call i32 @h", self.refused(source % then, returns="forward"))
        # it may go on for ever; what has no meaning for some r; memory; a call that is not the end of the run
        for then in ("if (r > 3) while (1) ;", "while (r & 2) ;", "if (r == 2) stop(); while (1) ;", "if (r != 1) return 0; while (1) ;",
                     "if (10 / r) return 1;", "if (10 % r) return 1;", "if (1 << r) return 1;", "if (9 >> r) return 1;",
                     "if (r == 1) __builtin_unreachable();", "switch (r) { case 3: return 1; default: __builtin_unreachable(); }",
                     "k = r;", "if (k > r) return 1;", "if (r > 3) nondet();", "if (r > 3) other();"):
            for overflow in ("stop", "wrap"):
                self.assertIn("call i32 @h", self.refused(source % then, overflow, returns="slice"), then)

    def test_a_condition_of_the_answer_does_not_get_lost(self):
        # A branch by 1 << r is undefined where r is 40, and the analysis says so: PROVEN_TERMINATING_IF_DEFINED. It must not go
        # with what follows the call, and main must not come past it by another result.
        source = (N + self.ENDS + "int c(int n, int m) { int t = 0; %s if (n <= 0) return 40; int r = c(n - 1, m); %s }\n"
                                  "int main(void) { int n = nondet(), m = nondet(); %s return 0; }\n")
        for lines in (("", "if ((1 << r) == 8) return 3; return r;", "c(n, m);"),                   # a branch of the function
                      ("", "if ((r >> m) == 8) return 3; return r;", "c(n, m);"),
                      ("", "if ((r >> 32) == 8) return 3; return r;", "c(n, m);"),
                      ("", "if ((1 << 40) == r) return 3; return r;", "c(n, m);"),
                      ("t = 1 << m;", "if (t > 3) return 1; return r;", "c(n, m);"),
                      ("", "if (m > 3) return 1; return r;", "c(n, 1 << n);"),
                      ("", "if (100 / r == 8) return 3; return r;", "c(n, m);"),
                      ("", "return 1 << r;", "if (c(n, m) == 8) return 1;"),                        # main reads it
                      ("", "return 100 / r;", "if (c(n, m) == 8) return 1;"),
                      ("", "return 2 * r + 1;", "if (c(n, m) == 7) { if ((1 << m) == 8) return 1; }"),
                      ("", "return 2 * r + 1;", "if (c(n, m) == 7) { if (100 / m == 8) return 1; }"),
                      ("", "if ((1 << r) == 8) t = 1; return r;", "while (c(n, m) > 50) n--;")):    # forward: r is what is returned
            for overflow in ("stop", "wrap"):
                for returns in ("forward", "slice"):
                    self.assertIn("call i32 @c", self.refused(source % lines, overflow, returns=returns), lines)
        # by a number that is written there every value is defined; and a shift that no branch reads is no condition
        for lines in (("", "if ((r << 3) == 8 || (r >> 31) == 1) return 3; return r;", "c(n, m);"),
                      ("", "if (r / 3 == 8 || r % 7 == 2) return 3; return r;", "c(n, m);"),
                      ("", "return 1 << r;", "c(n, m);"),
                      ("", "return r + 1;", "if ((c(n, m) >> 2) == 7) return 1;"),
                      ("", "return r / 5 + 1;", "if (c(n, m) % 7 == 3) return 1;")):
            for overflow in ("stop", "wrap"):
                self.assertNotIn("call", self.convert(source % lines, overflow, returns="slice")[1], lines)

    def test_a_value_by_which_something_else_goes_on(self):
        made = lambda rest: convert.return_calls(Recursion.compiled(self, N + self.ENDS + HANOI + rest), "/usr/lib/llvm-18/bin", "h", "slice")
        # each of two calls is followed by nothing but the end
        self.assertIsNotNone(made("int main(void) { int i = nondet(); if (i > 3) { if (h(i) == 2) abort(); } else if (h(-i) == 1) stop(); return 0; }\n"))
        for rest in ("int main(void) { int i = nondet(); if (h(i) > 3) return 1; h(i); return 0; }\n",              # the second is asked for by the first
                     "int main(void) { int i = nondet(); while (i > 0) { if (h(i) == 2) abort(); i--; } return 0; }\n",
                     "void g(int x) { if (h(x) == 2) abort(); }\nint main(void) { g(nondet()); return 0; }\n",     # not main reads it
                     "int main(void);\nvoid g(void) { main(); while (1) ; }\n"
                     "int main(void) { int i = nondet(); if (i < 0) g(); if (h(i) == 2) abort(); return 0; }\n",
                     "int (*p)(int);\nint main(void) { p = h; if (h(nondet()) == 2) abort(); return 0; }\n"):
            self.assertIsNone(made(rest), rest)

    def test_of_a_pair_the_one_that_nobody_calls_is_gone(self):
        half = "unsigned %s(unsigned x) { if (x == 0) return 0; unsigned r = %s(x - 1) + 1; if (r > 3) return 3; return r; }\n"
        pair = N + self.ENDS + "unsigned g(unsigned x);\n" + half % ("f", "g") + half % ("g", "f")
        for main in ("if (f(nondet()) == 2) abort();", "int i = nondet(); if (i > 3) { if (f(i) == 2) abort(); } else if (g(i) == 1) stop();"):
            source = pair + f"int main(void) {{ {main} return 0; }}\n"
            out, made = convert.merge_mutual(Recursion.compiled(self, source), "/usr/lib/llvm-18/bin")
            self.assertEqual(made, [("f", "g")])
            self.assertEqual(sorted(convert.functions_of(out)), ["f", "main", "other", "stop"])
            self.assertNotIn("@g", out)
        # and what it did with the result of f does not keep f from being a loop
        source = pair + "int main(void) { if (f(nondet()) == 2) abort(); return 0; }\n"
        self.assertNotIn("call", self.convert(source, mutual="inline", returns="slice")[1])
        self.assertIn("call i32 @f", self.refused(source, mutual="inline", returns="forward"))

    def test_more_than_working_out_the_return_after_the_call(self):
        # a second call; a loop that does not read the result
        self.assertIn("call i32 @fib", self.refused(
            N + "int fib(int n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }\n"
                "int main(void) { fib(nondet()); return 0; }\n", returns="slice"))
        self.assertIn("call i32 @c", self.refused(
            N + "int c(int n) { if (n <= 0) return 0; int r = c(n - 1); int i = n; while (i > 0) i--; return r + 1; }\n"
                "int main(void) { c(nondet()); return 0; }\n", returns="slice"))

    def test_an_operation_that_can_end_a_run(self):
        once = N + HANOI + "int main(void) { h(nondet()); return 0; }\n"
        in_loop = N + HANOI + "int main(void) { int i = nondet(); while (i > 0) { h(i); i = i - 1; } return 0; }\n"
        before_loop = N + HANOI + "int main(void) { int i = nondet(); h(i); while (i > 0) { i = i - 1; } return 0; }\n"
        self.assertNotIn("call", self.convert(once, returns="slice")[1])
        # 2 * h + 1 can overflow, and the run ends there: not dropped where main goes on after
        self.assertIn("call i32 @h", self.refused(in_loop, returns="slice"))
        self.assertIn("call i32 @h", self.refused(before_loop, returns="slice"))
        # with wrapping arithmetic nothing after the call can end a run
        for source in (once, in_loop, before_loop):
            self.assertNotIn("call", self.convert(source, "wrap", returns="slice")[1])

    def test_what_is_read_with_nothing_that_ends_a_run(self):
        # wrapping arithmetic: only what is read says no
        source = N + HANOI + "int main(void) { int r = h(nondet()); %s return 0; }\n"
        self.assertNotIn("call", self.convert(source % "", "wrap", returns="slice")[1])
        self.assertIn("call i32 @h", self.refused(source % "while (r > 3) ;", "wrap", returns="slice"))
        self.assertIn("call i32 @h", self.refused(source % "", "wrap", returns="forward"))      # 2 * r + 1 is not r

    def test_a_division_stays(self):
        # by 0 the run stops there, read or not, and the analysis says so: PROVEN_TERMINATING_IF_DEFINED
        source = N + "int g(int n, int m) { if (n <= 0) return 1; return %s; }\nint main(void) { g(nondet(), nondet()); return 0; }\n"
        for overflow in ("stop", "wrap"):
            for way in ("5 / g(n - 1, m)", "g(n - 1, m) / m", "g(n - 1, m) % m", "g(n - 1, m) / 0", "g(n - 1, m) / -1",
                        "(unsigned)g(n - 1, m) / m", "(unsigned)g(n - 1, m) % m"):
                for returns in ("forward", "slice"):
                    self.assertIn("call i32 @g", self.refused(source % way, overflow, returns=returns), way)
            for way in ("g(n - 1, m) / 3", "g(n - 1, m) % 7", "(unsigned)g(n - 1, m) / 3", "(unsigned)g(n - 1, m) % 7"):    # there it cannot
                self.assertNotIn("call", self.convert(source % way, overflow, returns="slice")[1], way)

    def test_a_loop_after_the_call_that_reads_nothing(self):
        source = N + ("int f(int n) { int r; if (n <= 0) return 0; r = f(n - 1); switch (n) { case 5: %s } return r; }\n"
                      "int main(void) { f(nondet()); return 0; }\n")
        self.assertNotIn("call", self.convert(source % "break;")[1])
        for returns in ("forward", "slice"):
            self.assertIn("call i32 @f", self.refused(source % "while (1) ;", returns=returns))

    def test_an_operation_that_ends_a_run_and_that_nothing_reads(self):
        # f(1) comes back from f(0) and ends there; without the operation main would go on for ever
        source = N + ("int f(int n) { int r, t; if (n <= 0) return %s; r = f(n - 1); %s return r; }\n"
                      "int main(void) { f(nondet()); while (1) ; }\n")
        self.assertNotIn("call", self.convert(source % ("0", "t = r;"))[1])
        for returns in ("forward", "slice"):
            self.assertIn("call i32 @f", self.refused(source % ("2147483647", "t = r + 1;"), returns=returns))
            self.assertIn("call i32 @f", self.refused(source % ("0", "t = 5 / r;"), "wrap", returns=returns))

    def test_what_a_run_that_ended_after_the_call_does_not_come_to(self):
        # as there, and main goes on in a function, is not the caller, or is called; and calls by address
        made = lambda rest: convert.return_calls(Recursion.compiled(self, N + HANOI + rest), "/usr/lib/llvm-18/bin", "h", "slice")
        self.assertIsNotNone(made("int main(void) { h(nondet()); return 0; }\n"))
        for rest in ("void spin(void) { while (1) ; }\nint main(void) { h(nondet()); spin(); return 0; }\n",
                     "void g(int x) { h(x); while (1) ; }\nint main(void) { g(nondet()); return 0; }\n",
                     "int main(void);\nvoid g(void) { main(); while (1) ; }\n"
                     "int main(void) { int i = nondet(); if (i < 0) g(); h(i); return 0; }\n",
                     "int (*p)(int);\nint main(void) { p = h; h(nondet()); return 0; }\n"):
            self.assertIsNone(made(rest), rest)

    def test_forward_asks_nothing_of_the_caller(self):
        source = N + ("int d(int n, int k) { int r; if (n <= 0) r = k; else if (k > 5) r = d(n - 1, k); "
                      "else r = d(n - 2, k); return r; }\n"
                      "int main(void) { int x = nondet(); while (d(x, 3) > 3) { x = x - 1; } return 0; }\n")
        name, text, notes, _ = self.convert(source, returns="forward")
        self.assertNotIn("call", text)

    def test_the_first_line_of_the_file_names_the_options_that_count(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.c")
            with open(path, "w") as f:
                f.write("int main(void) { return 0; }\n")
            on = "--mutual-recursion=inline --recursion-returns=slice --recursion-stack=tabled"
            for given, ends in (([], "--calls=inline\n"),
                                (on.split(), "--calls=inline\n"),                               # nothing without --recursion=loop
                                (["--recursion", "loop"], f"--recursion=loop {on}\n"),
                                (["--recursion", "loop", *on.split()], f"--recursion=loop {on}\n"),
                                (["--recursion", "loop", "--mutual-recursion", "refuse"],
                                 "--recursion=loop --recursion-returns=slice --recursion-stack=tabled\n"),
                                (["--recursion", "loop", "--recursion-returns", "forward"],
                                 "--recursion=loop --mutual-recursion=inline --recursion-returns=forward --recursion-stack=tabled\n"),
                                (["--recursion", "loop", "--recursion-returns", "keep"],
                                 "--recursion=loop --mutual-recursion=inline --recursion-stack=tabled\n"),
                                (["--recursion", "loop", "--recursion-stack", "explicit"],
                                 "--recursion=loop --mutual-recursion=inline --recursion-returns=slice --recursion-stack=explicit\n"),
                                (["--recursion", "loop", "--mutual-recursion", "refuse", "--recursion-returns", "keep", "--recursion-stack", "refuse"],
                                 "--recursion=loop\n")):
                subprocess.run([sys.executable, convert.__file__, "--clang-dir", "/usr/lib/llvm-18/bin", "--out", d, "--calls", "inline",
                                *given, path], capture_output=True, text=True, check=True)
                with open(os.path.join(d, "t.mlir")) as f:
                    self.assertTrue(f.readline().endswith(ends), given)

    def test_they_are_the_default(self):
        import tempfile
        sources = {"pair": EVEN_ODD, "value": N + FACT + "int main(void) { fact(nondet()); return 0; }\n"}
        with tempfile.TemporaryDirectory() as d:
            for name, source in sources.items():
                with open(os.path.join(d, name + ".c"), "w") as f:
                    f.write(source)
            alone = lambda name, **more: convert.convert(os.path.join(d, name + ".c"), LLVM, "call", overflow="stop", calls="inline",
                                                         recursion="loop", stack="refuse", **more)
            def line(name, *given):         # the file the command makes, or the call it refuses
                made = os.path.join(d, name + ".mlir")
                done = subprocess.run([sys.executable, convert.__file__, "--clang-dir", LLVM, "--out", d, "--signed-overflow=stop", "--calls=inline",
                                       "--recursion=loop", "--recursion-stack=refuse", *given, os.path.join(d, name + ".c")],
                                      capture_output=True, text=True, check=True)
                if not os.path.exists(made):
                    return done.stderr.strip()
                with open(made) as f:
                    text = f.read()
                os.remove(made)
                return text
            for name, options, off, call in (("pair", {"mutual": "inline"}, "--mutual-recursion=refuse", "isOdd"),
                                             ("value", {"returns": "slice"}, "--recursion-returns=forward", "fact"),
                                             ("value", {"returns": "slice"}, "--recursion-returns=keep", "fact")):
                self.assertEqual(alone(name), alone(name, **options))
                self.assertEqual(line(name), line(name, "--mutual-recursion=inline", "--recursion-returns=slice"))
                self.assertIn("func.func @wdk_" + name, line(name))
                self.assertRegex(line(name, off), rf"^refused {name}: call i32 @{call}\(")          # and each can be taken back

LLVM = "/usr/lib/llvm-18/bin"
RECURSIVE = {   # function -> its C and the arguments it is run with
    "fib": ("int fib(int n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }", range(-3, 17)),
    "mc": ("int mc(int n) { if (n > 100) return n - 10; return mc(mc(n + 11)); }", range(-5, 130, 9)),
    "loops": ("int loops(int n) { if (n <= 0) return 1; int a = loops(n / 2); int b = 7;\n"
              "  while (b > 3) { b--; a += b ^ n; } if (a & 1) return a + loops(n - 3); return a - loops(n / 3) * 2; }",
              range(-3, 40)),
    "cases": ("int cases(int n) { switch (n % 4) { case 0: return n <= 0 ? 0 : cases(n - 1) + 1; case 1: return cases(n - 1) * 3 - n;\n"
              "  case 2: { int s = cases(n - 1); s ^= cases(n - 2); return s; }\n"
              "  default: return n < 0 ? -1 : cases(n - 3) - cases(n - 2) + cases(n - 1); } }", range(-4, 13)),
    "pair": ("unsigned pair(unsigned short a, unsigned short b) { if (a == 0) return b + 1; if (b == 0) return pair(a - 1, 1);\n"
             "  return pair(a - 1, pair(a, b - 1)); }", [(a, b) for a in range(3) for b in range(5)]),
}


MORE_THAN_32 = (       # what the stack does not take, and the table does
    "int f(long long n) { if (n <= 0) return 0; return f(n - 1) + 1; }",
    "int f(int n, int m) { if (n <= 0) return m; return f(n - 1, m) + 1; }",
    "int f(int n, short m, char k) { if (n <= 0) return m; return f(n - 1, k, m) + 1; }",
)
NOT_BY_ARGUMENTS = (   # what neither machine takes, and what is said of it
    ("int f(int n, int m, char k) { if (n <= 0) return m; return f(n - 1, k, m) + 1; }", "arguments of more than"),
    ("int f(int n, long long m) { if (n <= 0) return m; return f(n - 1, m) + 1; }", "arguments of more than"),
    ("int k; int f(int n) { if (k > 9) return 0; k++; return f(n) + 1; }", "memory that is not a local"),
    ("int nondet(void); int f(int n) { if (nondet()) return 0; return f(n) + 1; }", "a call to nondet"),
    ("int f(int n) { int a[3]; a[n & 1] = n; if (n <= 0) return 0; return f(n - 1) + a[1]; }", "memory that is not a local"),
    ("int f(int n) { int (*g)(int) = f; if (n <= 0) return 0; return g == f ? f(n - 1) + 1 : 0; }", "its address is taken"),
    ("int f(int n) { float s; if (n <= 0) return 0; s = n; f(n - 1); return f(n - 2) + (int)s; }", "a value that is not an integer"),
    ("float f(int n) { if (n <= 0) return 0; return f(n - 1) + 1; }", "returns neither an integer nor nothing"),
    ("int f(int n) { int y; if (n <= 0) return 0; return f(n - 1) + f(y); }", "a value that is not one"),
)


class RunsWhatIsMade(unittest.TestCase):
    def run_ll(self, text, seconds=20, *more):
        return subprocess.run([LLVM + "/lli", *more, "-"], input=text, capture_output=True, text=True, timeout=seconds)

    def compiled(self, source):
        return subprocess.run([LLVM + "/clang", "-x", "c", "-", "-S", "-emit-llvm", "-O0", "-Xclang", "-disable-O0-optnone",
                               "-fno-discard-value-names", "-fwrapv", "-w", "-o", "-"],
                              input=source, capture_output=True, text=True, check=True).stdout

    def convert(self, source, **more):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.c")
            with open(path, "w") as f:
                f.write(source)
            return convert.convert(path, LLVM, "call", overflow="stop", calls="inline", recursion="loop",
                                   **{"mutual": "refuse", "returns": "forward", **more})        # what they take is not taken from the stack

    def each_run(self, functions):
        """The C of a program that prints what each function returns for each of its arguments."""
        source = "int printf(const char *, ...);\n" + "\n".join(c for c, _ in functions.values()) + "\nint main(void) {\n"
        for name, (_, arguments) in functions.items():
            for a in arguments:
                given = ", ".join(map(str, a if isinstance(a, tuple) else (a,)))
                source += f'  printf("{name} {given} %d\\n", {name}({given}));\n'
        return source + "  return 0;\n}\n"

    def called(self, source):
        """The module of a function f and a main that calls it with a small number for each argument."""
        given = ", ".join(str(3 + k) for k in range(source[source.index(" f(") + 3:source.index(")")].count(",") + 1))
        return self.compiled(source + f"\nint main(void) {{ return f({given}); }}\n")

    def refuses(self, made_one_loop):
        for source, reason in NOT_BY_ARGUMENTS:
            made, why = made_one_loop(self.called(source), LLVM, "f")
            self.assertTrue(made is None, source)
            self.assertIn(reason, why)


@unittest.skipUnless(os.path.exists(LLVM + "/lli"), "no lli of LLVM 18")
class ExplicitStack(RunsWhatIsMade):
    """--recursion-stack=explicit: a function that still calls itself, made one loop with a stack."""

    def test_the_result_does_what_the_function_did(self):
        before = after = self.compiled(self.each_run(RECURSIVE))
        for name in RECURSIVE:
            after, why = convert.explicit_stack(after, LLVM, name, 16)
            self.assertIsNone(why)
        self.assertEqual(convert.calls_itself(after), set())
        want, got = self.run_ll(before), self.run_ll(after)
        self.assertGreater(len(want.stdout.splitlines()), 90)
        self.assertEqual((want.returncode, want.stdout), (got.returncode, got.stdout))

    def test_a_frame_is_the_call_and_what_is_live_after_it(self):
        text, _ = convert.explicit_stack(self.compiled("int f(int n) { if (n < 2) return n; return f(n - 1) + f(n - 2); }\n"),
                                         LLVM, "f")
        body = "\n".join(convert.functions_of(text)["f"])
        self.assertEqual(sorted(re.findall(r"(%rs\.frame\.\S+) = alloca \[(\d+) x (i\d+)\]", body)),
                         [("%rs.frame.call", "4294967296", "i8"), ("%rs.frame.i32.1", "4294967296", "i32")])
        # one call: there is one place to go on at, and nothing says which
        text, _ = convert.explicit_stack(self.compiled("int f(int n) { if (n < 2) return n; return n * f(n - 1); }\n"), LLVM, "f")
        self.assertNotIn("%rs.frame.call", text)

    def test_the_last_frame(self):
        # 255 frames of 8 bits: 256 calls inside one another come back, as many as an 8-bit
        # argument has values, and one more does not.
        source = "int printf(const char *, ...);\nint f(int n) { if (n <= 0) return 0; return f(n - 1) + 1; }\n"
        for depth, comes_back in ((255, True), (256, False)):
            text, _ = convert.explicit_stack(self.compiled(source + f'int main(void) {{ printf("%d\\n", f({depth})); return 0; }}\n'),
                                             LLVM, "f", 8)
            if comes_back:
                self.assertEqual(self.run_ll(text).stdout, f"{depth}\n")
            else:
                with self.assertRaises(subprocess.TimeoutExpired):
                    self.run_ll(text, 2)

    def test_what_is_not_decided_by_the_arguments_is_left(self):
        self.refuses(convert.explicit_stack)
        for source in MORE_THAN_32:
            self.assertEqual(convert.explicit_stack(self.called(source), LLVM, "f"), (None, "arguments of more than 32 bits"))

    def test_the_frames_are_arguments(self):
        source = N + "int f(int n) { if (n < 2) return n; return f(n - 1) + f(n - 2); }\nint main(void) { f(nondet()); return 0; }\n"
        with self.assertRaises(convert.Refused) as e:
            self.convert(source, stack="refuse")
        self.assertIn("call i32 @f", str(e.exception))
        _, text, notes, _ = self.convert(source, stack="explicit")
        self.assertIn("memref<4294967296xi8> {llvm.noalias}", text)
        self.assertNotIn("memref.alloca() : memref<4294967296", text)   # an alloca is any contents at every read to the checker
        self.assertNotIn("call @", text)
        self.assertTrue(any("explicit stack: f made one loop" in n for n in notes))


# The table is given these rows and, in each cell, a number like those the machine writes: a small
# one mostly. __asm__ is the name the machine calls it by. A table whose rows have two numbers is
# asked for how many values the first has, and then for how many the second has; it is given those
# numbers once, and each call after the first finds what the one before it left there.
TABLE_OF = """
static int rows = ROWS, second = SECOND, columns = COLUMNS, wide = WIDE; static unsigned seed = 7;
static void fill(void *t, long long cells) {
  long long k; unsigned v;
  for (k = 0; k < cells; k++) {
    seed = seed * 1103515245u + 12345u; v = (seed >> 9) % 40; if ((seed >> 29) == 0) v = seed;
    if (second && (seed >> 27) == 9) v = (seed >> 9) % 65536;
    if (wide) ((long long *)t)[k] = v; else ((int *)t)[k] = v; } }
long long rows_of(void *t) __asm__("rs.rows");
long long rows_of(void *t) { fill(t, (long long)rows * columns); return rows; }
long long rows_of_0(void *t) __asm__("rs.rows.0");
long long rows_of_0(void *t) { static int given; if (!given) fill(t, 256ll * 256 * columns); given = 1; return rows; }
long long rows_of_1(void *t) __asm__("rs.rows.1");
long long rows_of_1(void *t) { return second; }
void no_row(void) __asm__("rs.no.row");
void exit(int); void no_row(void) { exit(3); }
"""


@unittest.skipUnless(os.path.exists(LLVM + "/lli"), "no lli of LLVM 18")
class TabledStack(RunsWhatIsMade):
    """--recursion-stack=tabled: as explicit, and no call that has returned is made again."""

    made = {}       # (what is made, by its C) -> its module: the same function is run with several tables

    def run_made(self, functions, bits, rows=None, seconds=20):
        """What the program of each_run prints with the functions as made, one program per function."""
        printed = ""
        for name, one in functions.items():
            source = self.each_run({name: one})
            if (source, bits) not in self.made:
                text, why = convert.tabled_stack(self.compiled(source), LLVM, name, bits)
                self.assertIsNone(why)
                self.assertEqual(convert.calls_itself(text), set())
                self.made[source, bits] = text
            text = self.made[source, bits]
            two, columns, word = re.search(rf"alloca \[{1 << bits} x (\[{1 << bits} x )?\[(\d+) x (i\d+)\]\]", text).groups()
            first, second = rows if isinstance(rows, tuple) else (rows or 1 << bits, 1 << bits)
            given = TABLE_OF.replace("ROWS", str(first)).replace("SECOND", str(second if two else 0)).replace("COLUMNS", columns)
            given = given.replace("WIDE", str(int(word == "i64")))
            with tempfile.NamedTemporaryFile("w", suffix=".ll") as f:
                f.write(self.compiled(given))
                f.flush()
                done = self.run_ll(text, seconds, "--extra-module=" + f.name)
            self.assertEqual(done.stderr, "")
            printed += done.stdout + ("" if done.returncode == 0 else f"ended {done.returncode}\n")
        return printed

    def in_16_bits(self):
        """RECURSIVE with arguments of 16 bits in all, so that 2^16 rows are enough; and one of 64-bit values."""
        made = {name: (code.replace(name + "(int n)", name + "(short n)").replace("unsigned short", "unsigned char"), arguments)
                for name, (code, arguments) in RECURSIVE.items()}
        self.assertTrue(all("short" in code or "unsigned char" in code for code, _ in made.values()))
        made["wide"] = ("long long wide(short n) { if (n <= 0) return 1; return wide(n - 1) * 5 + (wide(n - 2) >> 33); }", range(-2, 40))
        return made

    def test_the_result_does_what_the_function_did(self):
        functions = self.in_16_bits()
        want = self.run_ll(self.compiled(self.each_run(functions))).stdout
        self.assertGreater(len(want.splitlines()), 130)
        self.assertEqual(self.run_made(functions, 16), want)

    def test_where_there_is_no_row_the_run_ends(self):
        # and says nothing wrong up to there: what is printed is a beginning of what should be
        functions = self.in_16_bits()
        for name, one in functions.items():
            want = self.run_ll(self.compiled(self.each_run({name: one}))).stdout.splitlines()
            for rows in (1, 6, 90):
                printed = self.run_made({name: one}, 16, rows).splitlines()
                if rows == 90 and name in ("fib", "loops", "cases", "wide"):    # one argument, from -45 to 44: every row is there
                    self.assertEqual(printed, want)
                else:                                                           # mc is called with 111, and pair is of two
                    self.assertEqual(printed[-1], "ended 3", (name, rows))
                    self.assertEqual(printed[:-1], want[:len(printed) - 1])

    def rows_of(self, given, arguments, bits):
        """The row of a call with each of these arguments: with that many rows the run ends at the call, and with one more it
        does not. Of rows of two numbers the first is 0 here, and this is the second."""
        names = [q.split()[-1] for q in given.split(",")]
        source = f"int f({given}) {{ if ({names[0]} > 40000) return f({', '.join(names)}) + 1; return 0; }}\n"       # it never is
        source += "int printf(const char *, ...); void rows(int); void **here(void);\nint main(void) { static int k; void **at = here();\n"
        for a in arguments:
            source += f"  for (k = 0; ; k++) {{ rows(k); if (!__builtin_setjmp(at)) {{ f({', '.join(map(str, a))}); break; }} }} printf(\"%d\\n\", k - 1);\n"
        made, why = convert.tabled_stack(self.compiled(source + "  return 0;\n}\n"), LLVM, "f", bits)
        self.assertIsNone(why)
        with tempfile.NamedTemporaryFile("w", suffix=".ll") as f:
            f.write(self.compiled("""
static int many; static void *place[5]; void rows(int n) { many = n; } void **here(void) { return place; }
long long rows_of(void *t) __asm__("rs.rows"); long long rows_of(void *t) { return many; }
long long rows_of_0(void *t) __asm__("rs.rows.0"); long long rows_of_0(void *t) { return 1; }
long long rows_of_1(void *t) __asm__("rs.rows.1"); long long rows_of_1(void *t) { return many; }
void no_row(void) __asm__("rs.no.row"); void no_row(void) { __builtin_longjmp(place, 1); }
"""))
            f.flush()
            done = self.run_ll(made, 20, "--extra-module=" + f.name)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        return [int(l) for l in done.stdout.split()]

    def test_the_rows_of_the_arguments(self):
        every = range(-128, 128)
        zigzag = [2 * n if n >= 0 else -2 * n - 1 for n in every]                   # 0, -1, 1, -2, 2 in the rows 0 to 4
        self.assertEqual(sorted(zigzag), list(range(256)))                          # and no two in the same
        self.assertEqual(self.rows_of("signed char n", [(n,) for n in every], 8), zigzag)
        self.assertEqual(self.rows_of("short n", [(n,) for n in every], 16), zigzag)
        self.assertEqual(self.rows_of("short n", [(n,) for n in every], 8), zigzag)                 # rows of two numbers
        self.assertEqual(self.rows_of("unsigned char n", [(0,), (1,), (127,), (128,), (255,)], 8), [0, 2, 254, 255, 1])
        self.assertEqual(self.rows_of("_Bool n", [(0,), (1,)], 8), [0, 1])
        # two arguments: side by side, as they are
        self.assertEqual(self.rows_of("signed char n, signed char m", [(0, 0), (1, 0), (-1, 0), (0, 1), (-1, -1)], 16), [0, 1, 255, 256, 65535])

    def test_small_numbers_of_either_sign_and_few_rows(self):
        one = ("int f(short n) { if (n == 0) return 0; if (n < 0) return f(n + 1) - 1; return f(n - 1) + 1; }", range(-3, 4))
        lines = [f"f {n} {n}\n" for n in range(-3, 4)]
        for bits, rows, fewer in ((16, 7, 6), (8, (1, 7), (1, 6))):
            self.assertEqual(self.run_made({"f": one}, bits, rows), "".join(lines))
            self.assertEqual(self.run_made({"f": one}, bits, fewer), "".join(lines[:-1]) + "ended 3\n")        # 3 has the last of the 7
        # f(0) calls f(-1), which returns, and then f(0) inside of itself: with 7 rows, too, that is a run without an end
        endless = ("int f(short n) { if (n < 0) return n; return f(n - 1) + f(n); }", [0])
        self.assertEqual(self.run_made({"f": endless}, 16, 1), "ended 3\n")
        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_made({"f": endless}, 16, 7, 1)

    def in_two_numbers(self):
        """in_16_bits and one more, for rows of two numbers of 8 bits: more bits of arguments than one number has."""
        functions = self.in_16_bits()
        functions["wide"] = (functions["wide"][0], range(-2, 26))   # the function itself makes 10^8 calls for 39
        functions["parts"] = ("int parts(signed char p, signed char q) { if (p <= 0) return 1; if (q <= 0) return 0;\n"
                              "  if (q > p) return parts(p, p); return parts(p - q, q) + parts(p, q - 1); }",
                              [(p, q) for p in range(-1, 9) for q in range(-1, 11)] + [(40, 40), (45, 127)])
        return functions, {name: self.run_ll(self.compiled(self.each_run({name: one}))).stdout for name, one in functions.items()}

    def test_rows_of_two_numbers(self):
        functions, want = self.in_two_numbers()
        self.assertEqual(self.run_made(functions, 8), "".join(want.values()))
        self.assertTrue(all("alloca [256 x [256 x [" in self.made[self.each_run({name: one}), 8] for name, one in functions.items()))

    def test_rows_of_two_numbers_that_run_out(self):
        functions, want = self.in_two_numbers()
        early = 0
        for name, one in functions.items():         # a beginning of what it prints, and then the end of the run
            for rows in ((1, 1), (256, 3), (2, 256), (1, 40)):
                printed = self.run_made({name: one}, 8, rows).splitlines()
                if printed != want[name].splitlines():
                    early += 1
                    self.assertEqual(printed[-1], "ended 3", (name, rows))
                    self.assertEqual(printed[:-1], want[name].splitlines()[:len(printed) - 1])
        self.assertGreater(early, 20)

    def test_a_call_inside_of_itself_does_not_return_with_rows_of_two_numbers(self):
        for code in ("int f(short n) { if (n <= 0) return 0; return f(n - 1) + f(n); }",
                     "int f(short n) { if (n <= 0) return 0; return f(n - 1) + f(3 - n); }"):
            self.assertEqual(self.run_made({"f": (code, [0])}, 8), "f 0 0\n")
            with self.assertRaises(subprocess.TimeoutExpired):
                self.run_made({"f": (code, [2])}, 8, None, 1)

    def test_no_call_that_has_returned_is_made_again(self):
        a, b = 0, 1                                                 # made again, it would be 10^18 calls
        for _ in range(90):
            a, b = b, a + b
        value = (a + 2**31) % 2**32 - 2**31
        self.assertEqual(self.run_made({"fib": (self.in_16_bits()["fib"][0], [90])}, 16), f"fib 90 {value}\n")

    def test_a_call_inside_of_itself_does_not_return(self):
        for code in ("int f(short n) { if (n <= 0) return 0; return f(n - 1) + f(n); }",
                     "int f(short n) { if (n <= 0) return 0; return f(n - 1) + f(3 - n); }"):
            self.assertEqual(self.run_made({"f": (code, [0])}, 16), "f 0 0\n")
            with self.assertRaises(subprocess.TimeoutExpired):
                self.run_made({"f": (code, [2])}, 16, None, 1)

    def test_what_is_not_decided_by_the_arguments_is_left(self):
        self.refuses(convert.tabled_stack)
        for source in MORE_THAN_32:
            made, why = convert.tabled_stack(self.called(source), LLVM, "f")
            self.assertIsNone(why)
            self.assertIn("alloca [4294967296 x [4294967296 x [", made)

    def test_the_table_is_an_argument_of_any_number_of_rows(self):
        source = N + "int f(int n) { if (n < 2) return n; return f(n - 1) + f(n - 2); }\nint main(void) { f(nondet()); return 0; }\n"
        _, text, notes, _ = self.convert(source, stack="tabled")
        # returned, key, value, running, argument, call, and f(n - 1) while f(n - 2) is waited for with n
        self.assertIn("memref<?x7xi32> {llvm.noalias}", text)
        self.assertEqual(text.count("memref.dim"), 1)
        # as many rows as there are arguments: an index type that cannot hold the number is refused by the analysis
        self.assertIn("arith.constant 4294967296 : index", text)
        self.assertNotIn("memref.alloca", text)
        self.assertNotIn("call @", text)
        self.assertTrue(any("tabled stack: f made one loop" in n for n in notes))
        self.assertTrue(any(n.startswith("tables: 1 memory arguments") for n in notes))
        # two arguments of 32 bits: rows of two numbers, each of which can have as many values as that
        source = N + ("int g(int p, int q) { if (p < 1 || q < 1) return 1; return g(p - q, q) + g(p, q - 1); }\n"
                      "int main(void) { int p = nondet(); g(p, nondet()); return 0; }\n")
        _, text, notes, _ = self.convert(source, stack="tabled")
        self.assertIn("memref<?x?x7xi64> {llvm.noalias}", text)
        self.assertEqual(len(re.findall(r"= memref\.dim %\w+, %c_index_0 ", text)), 1)
        self.assertEqual(len(re.findall(r"= memref\.dim %\w+, %c_index_1 ", text)), 1)
        self.assertIn("arith.constant 4294967296 : index", text)
        self.assertNotIn("memref.alloca", text)
        self.assertNotIn("call @g", text)
        # arguments that are constants: LLVM works out the rows, and row 0, column 0 is the table itself
        source = "int f(int n) { if (n == 9) return f(0) / 2; return f(n + 1) / 2; }\nint main(void) { f(0); return 0; }\n"
        _, text, _, _ = self.convert(source, stack="tabled")
        self.assertRegex(text, r"memref\.load %m_rs_table\w*\[%c_index_0, %c_index_0\]")

    def test_it_is_the_default(self):
        source = N + "int f(int n) { if (n < 2) return n; return f(n - 1) + f(n - 2); }\nint main(void) { f(nondet()); return 0; }\n"
        self.assertEqual(self.convert(source), self.convert(source, stack="tabled"))
        with tempfile.TemporaryDirectory() as d:        # and of the command line, with --recursion=loop alone
            path, made = os.path.join(d, "t.c"), os.path.join(d, "t.mlir")
            with open(path, "w") as f:
                f.write(source)
            files = {}
            for given in ("--recursion=loop", "--recursion=loop --recursion-stack=tabled", "--recursion=loop --recursion-stack=refuse", "", "--recursion-stack=tabled"):
                done = subprocess.run([sys.executable, convert.__file__, "--clang-dir", LLVM, "--out", d, "--calls=inline", *given.split(), path],
                                      capture_output=True, text=True, check=True)
                files[given] = None
                if os.path.exists(made):
                    with open(made) as f:
                        files[given] = f.read()
                    os.remove(made)
                else:
                    self.assertIn("refused t: call i32 @f", done.stderr)
            self.assertIn("memref<?x7xi32> {llvm.noalias}", files["--recursion=loop"])
            self.assertEqual(files["--recursion=loop"], files["--recursion=loop --recursion-stack=tabled"])
            self.assertEqual([given for given, text in files.items() if text is None], ["--recursion=loop --recursion-stack=refuse", "", "--recursion-stack=tabled"])

    def test_the_names_of_the_machine_are_no_names_of_the_program(self):
        # declared under such a name, a function nothing is known of would be the end of the run (for
        # Linux, as the runner has it: for Windows clang writes the name with a mark before it)
        plain_run = convert.run
        self.addCleanup(setattr, convert, "run", plain_run)
        convert.run = lambda cmd: plain_run([re.sub("^--target=.*", "--target=x86_64-unknown-linux-gnu", c) for c in cmd])
        for name in ("rs.no.row", "rs.rows", "rs.rows.1", "cv.ends.add.nsw.i32"):
            source = N + f'extern void halt(void) __asm__("{name}") __attribute__((noreturn));\n' \
                "int main(void) { if (nondet() > 3) halt(); return 0; }\n"
            for stack in ("refuse", "tabled"):
                with self.assertRaisesRegex(convert.Refused, "a name that has a meaning of its own"):
                    self.convert(source, stack=stack)


STRUCTS = """%struct.In = type { i32, i32 }
%struct.Out = type { %struct.In, i32, [4 x i32] }
%struct.Other = type { [2 x i32], i32 }
%struct.Odd = type { [0 x i32], i32, [2 x %struct.In] }

define dso_local i32 @main(i32 %nd.k) #0 {
entry:
  %s = alloca %struct.Out, align 4
  %odd = alloca %struct.Odd, align 4
  %ints = alloca [4 x i32], align 4
  %chars = alloca [16 x i8], align 1
BODY
  ret i32 0
}
"""
# what is in %s -> the ways to its address: each step is a getelementptr from what the one before gave
WAYS = {
    "in.x": ["", "%struct.Out 0", "%struct.Out 0 0", "%struct.Out 0 0 0", "%struct.Out 0 0; %struct.In 0 0", "%struct.In 0 0",
             "i32 0", "i8 0"],
    "in.y": ["%struct.Out 0 0 1", "%struct.Out 0 0; %struct.In 0 1", "%struct.In 0 1"],
    "n": ["%struct.Out 0 1", "%struct.Out 0 1; i32 0"],
    "a[0]": ["%struct.Out 0 2", "%struct.Out 0 2 0", "%struct.Out 0 2; [4 x i32] 0 0", "%struct.Out 0 2; i32 0"],
    "a[3]": ["%struct.Out 0 2 3", "%struct.Out 0 2; [4 x i32] 0 3", "%struct.Out 0 2; i32 3", "%struct.Out 0 2 3; i32 0"],
    "a[k]": ["%struct.Out 0 2 %nd.k", "%struct.Out 0 2; [4 x i32] 0 %nd.k", "%struct.Out 0 2; i32 %nd.k"],
}
# a way from a local of main, the type of the access, and why it is refused
NO_WAYS = (
    ("%s", "i8 4", "i32", "i8, ptr %s, i32 4: not to a part of what is known to be at %s"),
    ("%s", "i32 1", "i32", "i32, ptr %s, i32 1: not to a part"),
    ("%s", "%struct.Out 1 1", "i32", "%struct.Out, ptr %s, i32 1, i32 1: not to a part"),
    ("%s", "%struct.Out %nd.k 1", "i32", "%struct.Out, ptr %s, i32 %nd.k, i32 1: not to a part"),
    ("%s", "%struct.Other 0 1", "i32", "%struct.Other, ptr %s, i32 0, i32 1: not to a part"),
    ("%s", "%struct.Out 0 1; i32 -1", "i32", "i32 -1: not to a part"),
    ("%s", "%struct.Out 0 1; i32 %nd.k", "i32", "i32 %nd.k: not to a part"),
    ("%s", "%struct.Out 0 2; i8 4", "i32", "i32 4: not to a part"),
    ("%s", "%struct.Out 0 2 1; i32 1", "i32", "an offset from an offset pointer"),
    ("%s", "", "i64", "a field of type i32, accessed at i64"),
    ("%s", "%struct.Out 0 1", "i64", "a field of type i32, accessed at i64"),
    ("%s", "%struct.Out 0 2", "i64", "read at i64 and at i32"),
    ("%s", "%struct.Out 0 2 1", "i64", "read at i64 and at i32"),
    ("%odd", "", "i32", "a field of type [0 x i32], accessed at i32"),
    ("%odd", "%struct.Odd 0 2", "i32", "a field of type [2 x %struct.In], accessed at i32"),
    ("%odd", "%struct.Odd 0 2 1", "i32", "into a field of type [2 x %struct.In]"),
    ("%ints", "%struct.In 0 1", "i32", "%struct.In, ptr %ints, i32 0, i32 1: not to a part"),
)
# a local of main, the type of an access, the index of an element (the last two are out of range, and stay so), and the ways to it
OFFSETS = (
    ("%ints", "i32", "0", ["", "[4 x i32] 0 0", "i32 0", "i8 0", "[16 x i8] 0 0"]),
    ("%ints", "i32", "1", ["[4 x i32] 0 1", "i32 1", "i8 4", "i16 2", "[16 x i8] 0 4", "[8 x i16] 0 2"]),
    ("%ints", "i32", "2", ["i32 2", "i8 8", "i64 1", "[2 x i64] 0 1"]),
    ("%chars", "i8", "4", ["[16 x i8] 0 4", "i8 4", "i16 2", "i32 1", "[4 x i32] 0 1"]),
    ("%ints", "i32", "5", ["i32 5", "i8 20"]),
    ("%ints", "i32", "m1", ["i32 -1", "i8 -4"]),
)
NO_OFFSETS = (      # as NO_WAYS
    ("%ints", "i8 2", "i32", "i8, ptr %ints, i32 2: not known to be the start of an element of ints, a memory of i32"),
    ("%ints", "[8 x i16] 0 1", "i16", "[8 x i16], ptr %ints, i32 0, i32 1: not known to be the start"),
    ("%ints", "i8 -2", "i32", "i32 -2: not known to be the start"),
    ("%ints", "i8 %nd.k", "i32", "i8, ptr %ints, i32 %nd.k: not known to be the start"),
    ("%ints", "i64 %nd.k", "i32", "i64, ptr %ints, i32 %nd.k: not known to be the start"),
    ("%ints", "i24 4", "i32", "i24, ptr %ints, i32 4: not known to be the start"),
    ("%ints", "i8 4; i8 4", "i32", "an offset from an offset pointer"),
    ("%ints", "i8 4", "i8", "memory ints read at i8 and at i32"),
)
# programs, and whether they end
S = "struct S { int a; int b; };\n"
TWO = "struct In { int x; int y; };\nstruct Out { struct In in; int n; struct In last; };\n"
ROW = "struct Row { int a[4]; int n; };\n"
FIELDS = {
    "the_first_field": (S + """void set(struct S *p) { p->a = 1; }
int main(void) { struct S s; s.a = 0; s.b = 0; set(&s); while (s.a == 0) { } return 0; }""", True),
    "the_first_field_endless": (S + """void clear(struct S *p) { p->a = 0; }
int main(void) { struct S s; s.a = 1; s.b = 1; clear(&s); while (s.a == 0) { } return 0; }""", False),
    "the_second_field": (S + """void set(struct S *p) { p->b = 1; }
int main(void) { struct S s; s.a = 0; s.b = 0; set(&s); while (s.a == 1 || s.b == 0) { } return 0; }""", True),
    "the_first_of_the_first": (TWO + """void set(struct Out *p) { p->in.x = 1; }
int main(void) { struct Out s; s.in.x = 0; s.in.y = 0; s.n = 0; set(&s); while (s.in.x == 0) { } return 0; }""", True),
    "a_struct_in_it": (TWO + """void set(struct In *p) { p->x = 1; p->y = 2; }
int main(void) { struct Out s; s.in.x = 5; s.last.x = 0; s.last.y = 0; set(&s.last);
  while (s.last.x + 2 * s.last.y + 8 * s.in.x != 45) { } return 0; }""", True),
    "an_array_in_it": (ROW + """void set(struct Row *p, int i) { p->a[i] = 1; }
int main(void) { struct Row s; s.n = 2; s.a[0] = 0; s.a[1] = 0; s.a[2] = 0; s.a[3] = 0; set(&s, s.n); while (s.a[2] == 0) { } return 0; }""", True),
    "an_array_in_it_endless": (ROW + """void clear(int *p, int i) { p[i] = 0; }
int main(void) { struct Row s; s.n = 2; s.a[0] = 1; s.a[1] = 1; s.a[2] = 1; s.a[3] = 1; clear((int *)&s, s.n); while (s.a[2] == 0) { } return 0; }""", False),
    "a_union": ("""union U { struct { int a; int b; } s; int x; };
int main(void) { union U u; u.s.a = 0; u.s.b = 0; u.x = 1; while (u.s.a == 0) { } return 0; }""", True),
    # the memory of the field b of s had this local's name, and the two were one
    "a_local_called_s_f0_1": (S + """int main(void) { struct S s; int s_f0_1 = 0; s.a = 0; s.b = 0; (&s_f0_1)[0] = 1; while (s.b == 0) { } return 0; }""", False),
}
BYTES = {
    "a_1_by_bytes": ("""int main(void) { int a[20]; a[1] = 0; a[4] = 0; *(int *)((char *)a + 4) = 1; while (a[1] == 0) { } return 0; }""", True),
    "a_1_by_bytes_endless": ("""int main(void) { int a[20]; a[1] = 1; a[4] = 1; *(int *)((char *)a + 4) = 0; while (a[1] == 0) { } return 0; }""", False),
    "a_1_of_a_few": ("""int main(void) { short a[5]; a[1] = 0; a[2] = 0; *(short *)((char *)a + 2) = 1; while (a[1] == 0) { } return 0; }""", True),
    "a_4_by_ints": ("""int main(void) { char a[40]; a[1] = 0; a[4] = 0; *(char *)((int *)a + 1) = 1; while (a[4] == 0) { } return 0; }""", True),
}


class Addresses(unittest.TestCase):
    def made_of(self, *accesses):
        """What is made of a main that stores 0, 1, 2, ... by these ways, each (a local, the steps, the type)."""
        lines = []
        for i, (pointer, steps, type_) in enumerate(accesses):
            for j, step in enumerate(filter(None, steps.split("; "))):
                source, indices = re.match(r"(\[.*\]|\S+) (.*)", step).groups()
                lines.append(f"  %p{i}.{j} = getelementptr inbounds {source}, ptr {pointer}, " + ", ".join("i32 " + k for k in indices.split()))
                pointer = f"%p{i}.{j}"
            lines.append(f"  store {type_} {i}, ptr {pointer}, align 4")
        return emit(STRUCTS.replace("BODY", "\n".join(lines)), "stop")[0]

    def stores(self, mlir):
        """[(memref, index)] of the stores, an index that is no constant by the value it is made from."""
        values = dict(re.findall(r"(%ix\d+) = arith\.index_cast (\S+) : ", mlir))
        return [(m, values.get(i, i)) for m, i in re.findall(r"memref\.store \S+, (%m_\w+)\[(\S+)\]", mlir)]

    def refuses(self, no_ways):
        for pointer, steps, type_, why in no_ways:
            with self.assertRaises(convert.Refused, msg=steps) as raised:
                self.made_of((pointer, steps, type_))
            self.assertIn(why, str(raised.exception))

    def each_ends_or_not(self, programs):
        """Runs what is made of each of these programs: it has to end where the program does."""
        with tempfile.TemporaryDirectory() as d:
            for name, (source, ends) in programs.items():
                path = os.path.join(d, name + ".c")
                with open(path, "w") as f:
                    f.write(source)
                function, mlir = convert.convert(path, LLVM, "call", overflow="stop", calls="inline", cells="typed", allocas="arguments",
                                                 arrays="scalars")[:2]
                # a read of what was not written is a call to a function that is only declared
                mlir = re.sub(r"func\.func private @(input___unwritten_(i\d+))\(\) -> i\d+ attributes \{gg\.pure_input\}",
                              r"func.func @\1() -> \2 { %any = arith.constant 77 : \2 return %any : \2 }", mlir)
                lowered = subprocess.run([LLVM + "/mlir-opt", "--convert-arith-to-llvm", "--finalize-memref-to-llvm", "--convert-cf-to-llvm",
                                          "--convert-func-to-llvm", "--reconcile-unrealized-casts"], input=mlir, capture_output=True, text=True, check=True).stdout
                try:
                    subprocess.run([LLVM + "/mlir-cpu-runner", "-e", function, "--entry-point-result=void"], input=lowered,
                                   capture_output=True, text=True, check=True, timeout=10 if ends else 1)
                    made_ends = True
                except subprocess.TimeoutExpired:
                    made_ends = False
                with self.subTest(name):
                    self.assertEqual(made_ends, ends)


class StructFields(Addresses):
    """One address is one memory, whichever getelementptr gave it, and two are two."""
    def test_one_address_is_one_memory(self):
        found = self.stores(self.made_of(*[("%s", way, "i32") for ways in WAYS.values() for way in ways]))
        places = {}
        for what, ways in WAYS.items():
            here, found = found[:len(ways)], found[len(ways):]
            self.assertEqual(len(here), len(ways))
            self.assertEqual(len(set(here)), 1, (what, here))
            places[what] = here[0]
        self.assertEqual(len(set(places.values())), len(places), places)
        # the array is one memory of its size, read by index; every other field is one of one element
        self.assertEqual(len({places[what][0] for what in ("a[0]", "a[3]", "a[k]")}), 1)
        self.assertEqual(len({memory for memory, _ in places.values()}), 4)
        self.assertIn(places["a[0]"][0] + " = memref.alloca() : memref<4xi32>", self.made_of(("%s", "%struct.Out 0 2", "i32")))

    def test_what_may_be_another_field_is_refused(self):
        self.refuses(NO_WAYS)

    def test_the_fields_a_type_has(self):
        self.assertEqual(convert.types_in(" i32, { i8, [2 x i16] }, ptr, <4 x i32> "), ["i32", "{ i8, [2 x i16] }", "ptr", "<4 x i32>"])
        self.assertEqual(convert.types_in(""), [])

    def test_a_pointer_has_the_size_it_has_on_the_target(self):
        text = """target datalayout = "LAYOUT"
%union.U = type { ptr }

define dso_local i32 @main() #0 {
entry:
  %u = alloca %union.U, align 4
  store i64 1, ptr %u, align 4
  ret i32 0
}
"""
        self.assertEqual(len(self.stores(emit(text.replace("LAYOUT", "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64"), "stop")[0])), 1)
        with self.assertRaisesRegex(convert.Refused, "a field of type ptr, accessed at i64"):
            emit(text.replace("LAYOUT", "e-m:e-p:32:32-p270:32:32-p271:32:32-p272:64:64"), "stop")

    def test_two_objects_are_two_memories(self):
        text = STRUCTS.replace("BODY", """  %s_f0_1 = alloca i32, align 4
  store i32 1, ptr %s_f0_1, align 4
  %b = getelementptr inbounds %struct.Out, ptr %s, i32 0, i32 1
  store i32 2, ptr %b, align 4""")
        mlir = emit(text, "stop")[0]
        memories = [memory for memory, _ in self.stores(mlir)]
        self.assertEqual(len(set(memories)), 2, memories)
        for memory in memories:
            self.assertEqual(mlir.count(f"{memory} = memref.alloca()"), 1)

    @unittest.skipUnless(os.path.exists(LLVM + "/clang") and os.path.exists(LLVM + "/mlir-cpu-runner"), "no clang and MLIR of LLVM 18")
    def test_what_is_made_ends_where_the_program_does(self):
        self.each_ends_or_not(FIELDS)


class Offsets(Addresses):
    """An offset counts in the type that the getelementptr names, and the index in elements of the memory."""
    def test_one_address_is_one_element(self):
        for pointer, type_, index, ways in OFFSETS:
            found = self.stores(self.made_of(*[(pointer, way, type_) for way in ways]))
            self.assertEqual(found, [("%m_" + pointer[1:], "%c_index_" + index)] * len(ways))

    def test_what_may_be_no_element_is_refused(self):
        self.refuses(NO_OFFSETS)

    @unittest.skipUnless(os.path.exists(LLVM + "/clang") and os.path.exists(LLVM + "/mlir-cpu-runner"), "no clang and MLIR of LLVM 18")
    def test_what_is_made_ends_where_the_program_does(self):
        self.each_ends_or_not(BYTES)

    @unittest.skipUnless(os.path.exists(LLVM + "/clang") and os.path.exists(LLVM + "/mlir-opt"), "no clang and MLIR of LLVM 18")
    def test_an_access_out_of_a_memory_of_one_element_stays_one(self):
        # mem2reg takes every access to such a memory for one to its element
        for line, at in (("(&x)[1] = 1;", "1"), ("*(int *)((char *)&x + 4) = 1;", "1"), ("(&x)[-1] = 1;", "m1"), ("*(int *)((char *)&x + 0) = 1;", None)):
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "t.c")
                with open(path, "w") as f:
                    f.write("int main(void) { int x = 0; " + line + " while (x == 0) { } return 0; }")
                subprocess.run([sys.executable, convert.__file__, "--clang-dir", LLVM, "--mlir-opt", LLVM + "/mlir-opt", "--nondet=call", "--out", d, path],
                               capture_output=True, check=True)
                with open(os.path.join(d, "t.mlir")) as f:
                    made = f.read()
                with open(os.path.join(d, "conversion.tsv")) as f:
                    notes = f.read()
            self.assertEqual("mem2reg: not applied, a cell is accessed at an index that is not 0" in notes, at is not None, line)
            if at:
                self.assertRegex(made, rf"memref\.store \S+, %m_x\[%c_index_{at}\] : memref<1xi32>")
            else:
                self.assertNotIn("memref", made)


if __name__ == "__main__":
    unittest.main()
