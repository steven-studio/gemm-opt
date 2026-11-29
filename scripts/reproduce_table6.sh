#!/usr/bin/env bash
# Reproduce Table 6 (single MoE FFN layer of Qwen1.5-MoE-A2.7B and deepseek-moe-16b-base:
# CP vs Static-Pad vs Dyn-Pad vs Loop) and compare the new numbers with the reference run.
#
#   scripts/reproduce_table6.sh --quick     N = 1, 8, 32 (eager + CUDA graph); measured 148 s with a warm file
#                                           cache, 315 s cold on a loaded host (REPRODUCE.md, section 3)
#   scripts/reproduce_table6.sh             the full table: N = 1, 8, 32, 128, 512 (about 4 minutes)
#   options: --out DIR   (default results/reproduce_table6/<quick|full>)
#            --tol F     latency tolerance of the comparison (default 0.25)
#            --ref CSV   reference numbers (default results/moe_real_qwen_deepseek.csv)
#            --skip-env  do not stop on a source difference from the pinned commit
#
# Reference: results/moe_real_qwen_deepseek.csv as committed in PIN below. It never writes
# into results/moe_real_*: a reproduction cannot overwrite the reference.
# Exit status: 0 match, 1 failure (sources, correctness or routing differ), 2 latency drift only.
# See REPRODUCE.md for the setup, the timing boundaries and what the comparison means.
set -uo pipefail

PIN=8cc54e26f06ddbde16fec5eaeb44b708abe8b660     # the commit that holds the benchmark and its results
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PYTHON:-$ROOT/.venv-moe/bin/python}
MODE=full; OUT=; TOL=0.25; REF=$ROOT/results/moe_real_qwen_deepseek.csv; SKIP_ENV=0
while [ $# -gt 0 ]; do
  case $1 in
    --quick) MODE=quick ;;
    --full) MODE=full ;;
    --out) OUT=$2; shift ;;
    --tol) TOL=$2; shift ;;
    --ref) REF=$2; shift ;;
    --skip-env) SKIP_ENV=1 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown option $1" >&2; exit 64 ;;
  esac
  shift
done
OUT=${OUT:-$ROOT/results/reproduce_table6/$MODE}
case $(realpath -m "$OUT") in "$ROOT/results") echo "--out must not be results/ itself" >&2; exit 64 ;; esac
if [ "$MODE" = quick ]; then
  ARGS=(--tokens 1,8,32 --graph-tokens 1,8,32 --rounds 3 --iters 10 --warmup 3)
else
  ARGS=(--tokens 1,8,32,128,512 --graph-tokens 1,8,32 --rounds 6 --iters 10 --warmup 3)
fi
NAME=table6_$MODE
mkdir -p "$OUT"
cd "$ROOT" || exit 1
T0=$SECONDS

echo "== 1/3 pinned sources and environment (pin ${PIN:0:12})"
LOCKPIN=$("$PY" -c "import json;print(json.load(open('scripts/table6.lock.json'))['pinned_commit'])")
[ "$LOCKPIN" = "$PIN" ] || { echo "scripts/table6.lock.json pins $LOCKPIN, this script $PIN" >&2; exit 1; }
"$PY" scripts/table6_check.py env; ENV_RC=$?
if [ $ENV_RC -eq 1 ] && [ $SKIP_ENV -eq 0 ]; then
  echo "sources differ from the pinned commit: stop (rerun with --skip-env to measure anyway)" >&2; exit 1
fi
echo "   load average: $(cut -d' ' -f1-3 /proc/loadavg);  GPU: $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)"

echo "== 2/3 benchmark ($MODE): bench_moe_real.py ${ARGS[*]}"
echo "   log: $OUT/${NAME}_raw.log"
"$PY" -u tools/grouped-gemm-triton/bench/bench_moe_real.py --out "$OUT" --name "$NAME" "${ARGS[@]}" \
    > "$OUT/${NAME}_raw.log" 2>&1; BENCH_RC=$?
grep -E "^SUMMARY|official cross-check|x\(this script\)" "$OUT/${NAME}_raw.log" | cut -c1-260
echo "   benchmark exit status $BENCH_RC, $((SECONDS - T0)) s so far"
[ -f "$OUT/$NAME.csv" ] || { echo "no CSV was written: see the log" >&2; tail -5 "$OUT/${NAME}_raw.log" >&2; exit 1; }

echo "== 3/3 comparison with $(realpath --relative-to="$ROOT" "$REF")"
"$PY" scripts/table6_check.py compare --ref "$REF" --new "$OUT/$NAME.csv" --log "$OUT/${NAME}_raw.log" \
    --tol "$TOL" --md "$OUT/${NAME}_compare.md"; CMP_RC=$?
echo "== done in $((SECONDS - T0)) s; outputs in $(realpath --relative-to="$ROOT" "$OUT")/"
[ $BENCH_RC -ne 0 ] && exit 1
exit $CMP_RC
