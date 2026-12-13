# For record_checker.test: three copies of tools/record-checker/check_nest_records.py, each
# with one check of its integer_check taken out, run through the script's own --self-test. The
# self-test compares integer_check with the enumeration of the claim's definition, so each
# copy must fail it: a line per copy, and exit status 0 only when every one was caught.
import contextlib
import io
import sys

source = open(sys.argv[1]).read()
MUTANTS = [
    ("the least subscript is not checked",
     '    if least < 0:\n        raise Reject("%s may be below 0', '    if False:\n        raise Reject("%s may be below 0'),
    ("a conjunct that may wrap is taken",
     "> 2 ** w - 1:", "> 2 ** 999:"),
    ("the greatest subscript is taken for the greatest plus one",
     "low, high = Form(dim.const), Form(dim.const + 1)", "low, high = Form(dim.const), Form(dim.const)"),
]
missed = 0
for label, old, new in MUTANTS:
    if source.count(old) != 1:
        print("mutant [%s]: the text to change is not in the script once" % label)
        missed += 1
        continue
    namespace = {"__name__": "mutant"}
    exec(compile(source.replace(old, new), "mutant", "exec"), namespace)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        status = namespace["self_test"](4000, 20261212)
    caught = status != 0 and "UNSOUND" in output.getvalue()
    print("mutant [%s]: %s" % (label, "caught by the self-test" if caught else "NOT CAUGHT"))
    missed += not caught
sys.exit(1 if missed else 0)
