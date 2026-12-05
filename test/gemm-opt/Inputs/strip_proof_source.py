# For rule_fast_path.test. Prints a records file without the fields that say where the proof
# of gemm.dynamic_bounds.in_bounds was made (the solver's own numbers, each obligation's
# answer, `verified_by` and `verified_rule`), so that two runs of gemm-opt on one input, one
# through the rule fast path and one through the solver, can be compared on everything else.
import json
import sys

with open(sys.argv[1]) as handle:
    functions = json.load(handle)
for function in functions:
    for nest in function["nests"]:
        bounds = (nest.get("gemm") or {}).get("dynamic_bounds")
        if not bounds:
            continue
        for key in ("queries", "solver", "solver_ms"):
            bounds["in_bounds"].pop(key)
        for obligation in bounds["in_bounds"]["obligations"]:
            obligation.pop("answer")
        bounds.pop("verified_by")
        bounds.pop("verified_rule", None)
json.dump(functions, sys.stdout, sort_keys=True, indent=1)
print()
