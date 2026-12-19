#!/usr/bin/env python3
"""convert.py --signed-overflow, on LLVM IR written here (no clang needed): what is emitted
after an add, sub or mul that clang marked nsw, and that nothing changes without the option."""
import importlib.util, os, re, unittest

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


if __name__ == "__main__":
    unittest.main()
