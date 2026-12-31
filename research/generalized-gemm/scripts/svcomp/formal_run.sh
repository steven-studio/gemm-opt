#!/bin/bash
# formal_run.sh CHECKOUT OUT_DIR [--limit N] [--witness-no-run]
#
# One run of gemm-opt over the termination tasks of SV-COMP 2026 it is given (49 directories of
# sv-benchmarks, 1044 tasks with termination.prp at the tag svcomp26), with everything the Provenance
# Protocol of CLAUDE.md asks for written by the run. --limit N: at most N tasks of each directory (a
# smoke test: --limit 1 is 43 tasks, six of the directories having none with this property); such a run is a trial and its tables are not those of the whole.
#
# --witness-no-run: no C program is compiled or run for a witness (run_termination.py). Without it the C program of an
# answer false is run on this machine, as the user, where its witness needs that (cycle.py); with it such an answer has none.
#
# CHECKOUT  a clean checkout of gemm-opt with a configured build directory (BUILD_DIR, default
#           CHECKOUT/build-rc): cmake -S CHECKOUT/research/generalized-gemm -B BUILD_DIR -G Ninja
#           -DCMAKE_BUILD_TYPE=Release -DLLVM_DIR=... -DMLIR_DIR=...   The driver is built again by the run.
# OUT_DIR   new. The run writes there and into OUT_DIR.launch (new, too): this script, its command line,
#           everything printed, start, end and exit code, with a SHA256SUMS of its own.
#
# From the environment, each needed:
#   SV_BENCHMARKS     a checkout of sv-benchmarks; its commit must be BENCHMARK_COMMIT
#                     (default 7efe28dd29576b46927b7a34e8f742bd90966a75, the tag svcomp26)
#   OFFICIAL_RESULTS  the directory of the competition's result files *.xml.bz2 (score.py all)
#   MLIR_OPT          mlir-opt of the LLVM the driver is built with
#   ULTIMATE_DIR      UAutomizer (the directory of Ultimate.py); JAVA_BIN: the directory of its java
# With defaults: JOBS=4, CPU=900 (seconds a task, the limit), WALL=1800 (a backstop), CLANG_DIR=/usr/lib/llvm-18/bin.
# TASK_MEMORY (e.g. 15GB; not set: not used): every analysis in a control group of its own (limited.py) with
#   this limit of memory and TASK_CORES (default 2) CPUs of its own; CPU is then the limit of the group. The run
#   of the release candidate had no such limit: RLIMIT_CPU of the driver process only.
#
# PROPERTY_SHA256 (default: that of termination.prp at the tag svcomp26): the SHA-256 the property file must have;
#   the file is listed with its hash in provenance/manifest.json (hashed_files).
# No variable GG_* may be set where this is started: they switch parts of the proposers, and the only one of
#   the run is the one set here. The memory of the jobs together (JOBS times TASK_MEMORY) must be within that
#   of the machine (run_termination.py). After the run the kernel's log since the start is kept in
#   OUT_DIR.launch/kernel-oom.txt: a process ended for lack of memory in the machine, and not by the limit of
#   its own group, makes the exit code 3, and the run is then not one to take numbers from.
# SUBSETS (default main): main is the 49 directories below, the 1044 tasks of the runs of the release candidates.
#   other: the 9 directories of ECA, Floats, ProductLines and Sequentialized, the 1104 tasks of the official
#   sub-category Other that main does not hold (SV_BENCHMARKS has to hold these directories).
#   all: both, 2148 tasks in one run (SV_BENCHMARKS has to hold the 58 directories).
# TASK_BUDGET=1 (not set: not used; needs TASK_MEMORY): CPU and WALL are the limits of a task's conversion and
#   analysis together (run_termination.py --task-budget): each program is converted in a control group of its own
#   and its analysis gets what is left. Not set, as in the runs of the release candidates: the conversion has no
#   limit and its time is not recorded. With it the witness of an answer is written within the same limits, too
#   (witness.py under limited.py with what the conversion and the analysis left): a task whose witness export a
#   limit ends has no answer.
#
# Fixed here, as in the run of the release candidate: GG_TERM_BIT_INVARIANTS=1; convert.py with
# --signed-overflow stop --calls inline --recursion loop --arrays scalars --cells typed --allocas arguments
# --pure-input '__VERIFIER_nondet_*' --out-of-range access (and its defaults: --unwritten fresh, --undef
# refuse); the driver with --piecewise-ranks --max-rank-candidates=400. Validator: validate_uautomizer.py,
# 2 cores, 7 GB, 90 s of CPU time for a violation witness and 300 s for a correctness witness, each for
# the validator's whole process tree (limited.py).
# Since 2026-12-31, and not in the runs of the release candidates and of v0.5: --mutual-recursion inline,
# --recursion-returns slice and --recursion-stack tabled. They are convert.py's defaults and given all the same, so
# that no change of a default changes a run.
#
# The first line of a converted file names the options convert.py worked with. Before anything is built and before
# OUT_DIR is made, one small program is converted with the options of the run, and that line has to name each of
# them: with a checkout whose convert.py does not know one, or an argument that takes one back, nothing is started.
# The line is printed and kept in OUT_DIR.launch/command.txt.
set -u
[ $# -ge 2 ] || { sed -n '2,60p' "$0"; exit 2; }
SET=$(env | grep -o '^GG_[A-Za-z0-9_]*' | tr '\n' ' ')
[ -z "$SET" ] || { echo "formal_run.sh: set in the environment, and not by this script: $SET(unset them: the run sets its own)"; exit 2; }
RC=$(readlink -f "$1"); OUT=$2; shift 2
for v in SV_BENCHMARKS OFFICIAL_RESULTS MLIR_OPT ULTIMATE_DIR JAVA_BIN; do
  [ -n "${!v:-}" ] || { echo "formal_run.sh: \$$v is not set"; exit 2; }
done
[ ! -e "$OUT" ] && [ ! -e "$OUT.launch" ] || { echo "formal_run.sh: $OUT or $OUT.launch exists: a run goes to a new directory"; exit 2; }
[ -z "$(git -C "$RC" status --porcelain)" ] || { echo "formal_run.sh: the checkout $RC is not clean"; exit 2; }
WANT=${BENCHMARK_COMMIT:-7efe28dd29576b46927b7a34e8f742bd90966a75}
[ "$(git -C "$SV_BENCHMARKS" rev-parse HEAD)" = "$WANT" ] || { echo "formal_run.sh: $SV_BENCHMARKS is not at $WANT"; exit 2; }
B=$(readlink -f "$SV_BENCHMARKS")/c
PRP=$B/properties/termination.prp; PRP_WANT=${PROPERTY_SHA256:-1e9ed9441e9f7768516957a8b76e53c94ea717b44e652edefc6cf4b53e5931f9}
PRP_IS=$(sha256sum "$PRP" 2>/dev/null | cut -d' ' -f1)
[ "$PRP_IS" = "$PRP_WANT" ] || { echo "formal_run.sh: $PRP has SHA-256 ${PRP_IS:-(no such file)}, not $PRP_WANT"; exit 2; }
S=$RC/research/generalized-gemm/scripts/svcomp
MAIN=(
  "Arrays.array-examples=$B/array-examples/*.yml"
  "Arrays.array-industry-pattern=$B/array-industry-pattern/*.yml"
  "Arrays.array-memsafety=$B/array-memsafety/*.yml"
  "Arrays.reducercommutativity=$B/reducercommutativity/*.yml"
  "BitVectors.bitvector=$B/bitvector/*.yml"
  "BitVectors.bitvector-loops=$B/bitvector-loops/*.yml"
  "BitVectors.bitvector-regression=$B/bitvector-regression/*.yml"
  "BitVectors-Termination.termination-bwb=$B/termination-bwb/*.yml"
  "ControlFlow.locks=$B/locks/*.yml"
  "ControlFlow.openssl-simplified=$B/openssl-simplified/*.yml"
  "ControlFlow.signedintegeroverflow-regression=$B/signedintegeroverflow-regression/*.yml"
  "ControlFlow-Termination.termination-crafted=$B/termination-crafted/*.yml"
  "ControlFlow-Termination.termination-crafted-lit=$B/termination-crafted-lit/*.yml"
  "ControlFlow-Termination.termination-input-range-calls=$B/termination-input-range-calls/*.yml"
  "ControlFlow-Termination.termination-input-range-control-flow=$B/termination-input-range-control-flow/*.yml"
  "ControlFlow-Termination.termination-input-range-derived=$B/termination-input-range-derived/*.yml"
  "ControlFlow-Termination.termination-input-range-types=$B/termination-input-range-types/*.yml"
  "ControlFlow-Termination.termination-nla=$B/termination-nla/*.yml"
  "ControlFlow-Termination.termination-numeric=$B/termination-numeric/*.yml"
  "ControlFlow-Termination.termination-restricted-15=$B/termination-restricted-15/*.yml"
  "Heap.ldv-memsafety=$B/ldv-memsafety/*.yml"
  "Heap.ldv-memsafety-bitfields=$B/ldv-memsafety-bitfields/*.yml"
  "Heap.ldv-regression=$B/ldv-regression/*.yml"
  "Heap.ldv-sets=$B/ldv-sets/*.yml"
  "Heap.list-ext2-properties=$B/list-ext2-properties/*.yml"
  "Heap.list-ext-properties=$B/list-ext-properties/*.yml"
  "Heap.memsafety=$B/memsafety/*.yml"
  "Heap.memsafety-ext=$B/memsafety-ext/*.yml"
  "Heap-Termination.termination-15=$B/termination-15/*.yml"
  "Heap-Termination.termination-dietlibc=$B/termination-dietlibc/*.yml"
  "Heap-Termination.termination-input-range-memory=$B/termination-input-range-memory/*.yml"
  "Heap-Termination.termination-memory-alloca=$B/termination-memory-alloca/*.yml"
  "Heap-Termination.termination-memory-linkedlists=$B/termination-memory-linkedlists/*.yml"
  "Heap-Termination.termination-memory-state=$B/termination-memory-state/*.yml"
  "Heap-Termination.termination-recursive-malloc=$B/termination-recursive-malloc/*.yml"
  "Loops.loop-acceleration=$B/loop-acceleration/*.yml"
  "Loops.loop-crafted=$B/loop-crafted/*.yml"
  "Loops.loop-invariants=$B/loop-invariants/*.yml"
  "Loops.loop-invariants64=$B/loop-invariants64/*.yml"
  "Loops.loop-invgen=$B/loop-invgen/*.yml"
  "Loops.loop-lit=$B/loop-lit/*.yml"
  "Loops.loop-new=$B/loop-new/*.yml"
  "Loops.loops=$B/loops/*.yml"
  "Loops.loop-simple=$B/loop-simple/*.yml"
  "Recursive.recursified_loop-crafted=$B/recursified_loop-crafted/*.yml"
  "Recursive.recursified_loop-invariants=$B/recursified_loop-invariants/*.yml"
  "Recursive.recursified_loop-simple=$B/recursified_loop-simple/*.yml"
  "Recursive.recursive=$B/recursive/*.yml"
  "Recursive.recursive-simple=$B/recursive-simple/*.yml"
)
OTHER=(
  "ECA.eca-rers2012=$B/eca-rers2012/*.yml"
  "ECA.psyco=$B/psyco/*.yml"
  "Floats.float-benchs=$B/float-benchs/*.yml"
  "Floats.floats-cbmc-regression=$B/floats-cbmc-regression/*.yml"
  "Floats.floats-cdfpl=$B/floats-cdfpl/*.yml"
  "ProductLines.product-lines=$B/product-lines/*.yml"
  "Sequentialized.seq-mthreaded=$B/seq-mthreaded/*.yml"
  "Sequentialized.seq-pthread=$B/seq-pthread/*.yml"
  "Sequentialized.systemc=$B/systemc/*.yml"
)
case "${SUBSETS:-main}" in
main) LIST=("${MAIN[@]}") ;;
other) LIST=("${OTHER[@]}") ;;
all) LIST=("${MAIN[@]}" "${OTHER[@]}") ;;
*) echo "formal_run.sh: SUBSETS=${SUBSETS} is none of main, other, all"; exit 2 ;;
esac
[ -z "${TASK_BUDGET:-}" ] || [ "$TASK_BUDGET" = 1 ] || { echo "formal_run.sh: TASK_BUDGET is 1 or not set"; exit 2; }
[ -z "${TASK_BUDGET:-}" ] || [ -n "${TASK_MEMORY:-}" ] || { echo "formal_run.sh: TASK_BUDGET=1 needs TASK_MEMORY (the conversion runs in the control group of the task)"; exit 2; }
CLANG=${CLANG_DIR:-/usr/lib/llvm-18/bin}
# The options of the conversion, once for the check and for the run, each as the first line of a converted file names
# it. Those of RECURSION go through --convert-flag: run_termination.py has no options of these names.
OPTIONS=("--pure-input=__VERIFIER_nondet_*" --signed-overflow=stop --calls=inline --recursion=loop --arrays=scalars --cells=typed --allocas=arguments)
RECURSION=(--mutual-recursion=inline --recursion-returns=slice --recursion-stack=tabled)
# The check of that line. GIVEN: what the arguments of this script say of the conversion; it counts after the options here.
GIVEN=(); BEFORE=
for A in "$@"; do
  case "$BEFORE $A" in "--convert-flag "*) GIVEN+=("$A") ;; *" --convert-flag="*) GIVEN+=("${A#*=}") ;; esac
  for O in "${OPTIONS[@]%%=*}"; do case "$BEFORE $A" in "$O "*) GIVEN+=("$O=$A") ;; *" $O="*) GIVEN+=("$A") ;; esac; done
  BEFORE=$A
done
T=$(mktemp -d) || exit 2
# Refused where one of RECURSION is off: even and odd without --mutual-recursion, minus (its arguments are too many
# bits for the table) without --recursion-returns=slice, fib without --recursion-stack.
cat > "$T/first.c" << 'END'
extern int __VERIFIER_nondet_int(void); int odd(int n);
int even(int n) { if (n < 1) return 1; return odd(n - 1); }
int odd(int n) { if (n < 1) return 0; return even(n - 1); }
unsigned minus(long long n, long long m) { if (n < 1) return 0; return 3u - minus(n - 1, m); }
int fib(int n) { if (n < 2) return n; return fib(n - 1) + fib(n - 2); }
int main(void) { int n = __VERIFIER_nondet_int(); even(n); minus(n, n); fib(n); return 0; }
END
python3 "$S/conversion.py" --converter "$S/../../benchmarks/cook_wdk/convert.py" --target x86_64-unknown-linux-gnu -- \
  --clang-dir "$CLANG" --mlir-opt "$MLIR_OPT" --out "$T/first" "${OPTIONS[@]}" --out-of-range=access "${RECURSION[@]}" "${GIVEN[@]}" "$T/first.c" > "$T/first.txt" 2>&1
FIRST=$(head -n 1 "$T/first/first.mlir" 2> /dev/null)
[ -n "$FIRST" ] || { echo "formal_run.sh: a small program with functions that call themselves is not converted with the options of the run:"; tail -n 5 "$T/first.txt"; rm -rf "$T"; exit 2; }
for O in "${OPTIONS[@]}" "${RECURSION[@]}"; do
  case "$FIRST," in *" $O"[\ ,]*) ;; *) echo "formal_run.sh: the first line of a converted file does not name $O: $FIRST"; rm -rf "$T"; exit 2 ;; esac
done
echo "formal_run.sh: first line of a converted file: $FIRST"
V="python3 $S/validate_uautomizer.py --ultimate $(readlink -f "$ULTIMATE_DIR") --java-bin $(readlink -f "$JAVA_BIN")"
# Before hours of analysis: the validator is where it was said to be, and its limits can be put in place here.
for f in "$ULTIMATE_DIR/Ultimate.py" "$JAVA_BIN/java"; do
  [ -x "$f" ] || { echo "formal_run.sh: $f is not there (or not executable)"; rm -rf "$T"; exit 2; }
done
python3 "$S/limited.py" --record "$T/r.json" --cpu 5 --memory 100MiB --cores "${TASK_CORES:-2}" -- true \
  || { echo "formal_run.sh: limited.py cannot put its limits in place here (see above): no validation would run"; rm -rf "$T"; exit 2; }
$V describe > "$T/described.txt" 2>&1 || { echo "formal_run.sh: '$V describe' failed:"; cat "$T/described.txt"; rm -rf "$T"; exit 2; }
rm -rf "$T"
L=$OUT.launch; mkdir "$L" || exit 2
cp "$0" "$L/formal_run.sh"
{ echo "cwd: $(pwd)"; echo "command: $0 $RC $OUT $*"
  for v in SV_BENCHMARKS OFFICIAL_RESULTS MLIR_OPT ULTIMATE_DIR JAVA_BIN BUILD_DIR JOBS CPU WALL CLANG_DIR BENCHMARK_COMMIT PROPERTY_SHA256 TASK_MEMORY TASK_CORES TASK_BUDGET SUBSETS; do echo "$v=${!v:-(not set: the default)}"; done
  echo "first line of a converted file, before the start: $FIRST"
} > "$L/command.txt"
date -Is > "$L/started"; SINCE=$(date '+%Y-%m-%d %H:%M:%S')
export GG_TERM_BIT_INVARIANTS=1
python3 "$S/run_termination.py" --build-dir "${BUILD_DIR:-$RC/build-rc}" --clean-build \
  --mlir-opt "$MLIR_OPT" --clang-dir "$CLANG" --out "$OUT" \
  --wall "${WALL:-1800}" --cpu "${CPU:-900}" --jobs "${JOBS:-4}" \
  ${TASK_MEMORY:+--task-memory "$TASK_MEMORY" --task-cores "${TASK_CORES:-2}"} ${TASK_BUDGET:+--task-budget} \
  --witness --validator "$V" --describe-cmd "$V describe" --hash-file "$PRP" \
  --score-cmd "python3 $S/score.py all $(readlink -f "$OFFICIAL_RESULTS") {scored} {out}" \
  "${OPTIONS[@]}" --out-of-range=access "${RECURSION[@]/#/--convert-flag=}" \
  --driver-flag=--piecewise-ranks --driver-flag=--max-rank-candidates=400 "$@" \
  "${LIST[@]}" \
  > "$L/stdout.log" 2>&1
code=$?
date -Is > "$L/finished"
# What the kernel ended for lack of memory during the run. constraint=CONSTRAINT_MEMCG: the limit of a group
# (a task or a validation over its own limit, recorded as such). Anything else: the machine had too little.
if journalctl -k --since "$SINCE" --no-pager > "$L/kernel.log" 2> "$L/kernel.err"; then
  { echo "# journalctl -k --since '$SINCE': the lines with oom-kill:"; grep 'oom-kill:' "$L/kernel.log"; } > "$L/kernel-oom.txt"
  ALL=$(grep -c 'oom-kill:' "$L/kernel.log"); MACHINE=$(grep 'oom-kill:' "$L/kernel.log" | grep -vc 'constraint=CONSTRAINT_MEMCG')
  echo "# $ALL in all; $MACHINE not by the limit of a group" >> "$L/kernel-oom.txt"
  [ "$MACHINE" -eq 0 ] || { echo "formal_run.sh: the kernel ended $MACHINE process(es) for lack of memory in the machine during the run: not a run to take numbers from"; [ "$code" -ne 0 ] || code=3; }
else
  echo "UNKNOWN: journalctl -k could not be read: $(tr '\n' ' ' < "$L/kernel.err")" > "$L/kernel-oom.txt"
  echo "formal_run.sh: the kernel's log could not be read: whether the machine ran out of memory is UNKNOWN"; [ "$code" -ne 0 ] || code=3
fi
rm -f "$L/kernel.log" "$L/kernel.err"
echo "$code" > "$L/exit"
( cd "$L" && sha256sum command.txt exit finished formal_run.sh kernel-oom.txt started stdout.log > SHA256SUMS )
tail -n 25 "$L/stdout.log"; tail -n 1 "$L/kernel-oom.txt"
echo "exit $code; the run: $OUT; this launch: $L (sha256 of its SHA256SUMS: $(sha256sum "$L/SHA256SUMS" | cut -d' ' -f1))"
[ -f "$OUT/SHA256SUMS" ] && echo "sha256 of $OUT/SHA256SUMS: $(sha256sum "$OUT/SHA256SUMS" | cut -d' ' -f1)"
exit $code
