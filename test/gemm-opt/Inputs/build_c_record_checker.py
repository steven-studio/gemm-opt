# For record_checker_c.test: builds tools/record-checker/check_nest_records.c into a directory,
# with the C compiler of the environment (CC, or cc), every warning an error, and the address
# and undefined-behaviour sanitizers, so that a signed overflow or a read outside an array in
# any run of the test stops that run. Besides the checker, three copies with one check of its
# integer_check compiled out (-DMUTANT_...), which the checker's own --self-test must fail.
# Nothing of the repository's build runs this, and nothing of gemm-opt uses what it builds.
import os
import shutil
import subprocess
import sys

source, out = sys.argv[1], sys.argv[2]
compiler = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
if not compiler:
    print("no C compiler: set CC")
    sys.exit(1)
os.makedirs(out, exist_ok=True)
FLAGS = ["-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Wshadow", "-Wconversion", "-Werror",
         "-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
TARGETS = [("check_nest_records", []),
           ("mutant_no_lower_bound", ["-DMUTANT_NO_LOWER_BOUND"]),
           ("mutant_no_wrap_check", ["-DMUTANT_NO_WRAP_CHECK"]),
           ("mutant_no_plus_one", ["-DMUTANT_NO_PLUS_ONE"])]
for name, defines in TARGETS:
    result = subprocess.run([compiler] + FLAGS + defines + ["-o", os.path.join(out, name), source],
                            capture_output=True, text=True)
    if result.returncode != 0:
        print("%s: NOT BUILT\n%s%s" % (name, result.stdout, result.stderr))
        sys.exit(1)
    print("%s: built with every warning an error, and the address and undefined-behaviour sanitizers" % name)
