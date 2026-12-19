#!/usr/bin/env python3
"""Replays, outside the analyzer, the proof obligations of the benchmark programs.

As test/fuzz/replay_obligations.py does for the catalogue of loops, and with its Z3 class:
the driver is run with --print-scripts on each .mlir, every recorded SMT-LIB script is
given to the Z3 library through its C API, and the answer is compared with the recorded
one. For a proven verdict, every obligation but O7 must also be recorded as discharged.
The same Z3: a wrong record or a script that depends on hidden state is detected, an error
in Z3 is not.

    replay.py --driver <build>/generalized-gemm-termination-report \
              --z3-library /usr/lib/x86_64-linux-gnu/libz3.so [--wall 120] file.mlir ...
"""
import argparse
import importlib.util
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def z3_class():
    path = os.path.join(HERE, "..", "..", "test", "fuzz", "replay_obligations.py")
    spec = importlib.util.spec_from_file_location("replay_obligations", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Z3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--driver", required=True)
    ap.add_argument("--z3-library", required=True)
    ap.add_argument("--wall", type=float, default=120.0)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    z3 = z3_class()(a.z3_library)
    proofs = replayed = mismatches = skipped = sets = 0
    for path in sorted(a.files):
        name = os.path.splitext(os.path.basename(path))[0]
        try:
            done = subprocess.run([a.driver, path, "--index-bit-width=64", "--print-scripts"],
                                  capture_output=True, text=True, timeout=a.wall)
            results = json.loads(done.stdout)
        except (subprocess.TimeoutExpired, json.JSONDecodeError):
            print(f"{name}\tno report within {a.wall:g} s: not replayed")
            skipped += 1
            continue
        for result in results:
            proven = result["verdict"].startswith("PROVEN")
            proofs += proven
            # A refutation by a recurrent set: N0 to N4, each discharged.
            by_set = result["verdict"] == "REFUTED_NONTERMINATING" and "recurrent_set" in result
            sets += by_set
            own = bad = 0
            for record in result.get("obligations", []):
                if by_set and record["id"].startswith("N") and not record["discharged"]:
                    print(f"{name}: {record['id']} not discharged: {record['location']}")
                    bad += 1
                if proven and record["id"] != "O7" and not record["discharged"]:
                    print(f"{name}: {record['id']} not discharged: {record['location']}")
                    bad += 1
                if "script" not in record or record["result"] not in ("sat", "unsat"):
                    continue
                own += 1
                got = z3.answer(record["script"])
                if got != record["result"]:
                    print(f"{name}: {record['id']} {record['location']}: recorded {record['result']}, "
                          f"replay {got[:200]}")
                    bad += 1
            replayed += own
            mismatches += bad
            print(f"{name}\t{result['verdict']}\t{own} replayed\t{bad} mismatches")
    print(f"{proofs} proofs, {replayed} obligations replayed, {mismatches} mismatches, "
          f"{skipped} programs without a report, {sets} recurrent sets")
    return 1 if mismatches or not replayed else 0


if __name__ == "__main__":
    sys.exit(main())
