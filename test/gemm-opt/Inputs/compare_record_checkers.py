# For record_checker_c.test: the two checkers of tools/record-checker, the Python script and
# the C program, on the same files.
#
#   compare_record_checkers.py SCRIPT PROGRAM same ARGUMENTS...
#       Runs both with ARGUMENTS. When the two print the same on the standard output and end
#       with the same status, prints what the program printed (both streams) and ends with
#       that status. Otherwise says how they differ, prints nothing else, and ends with 3.
#
#   compare_record_checkers.py SCRIPT PROGRAM fuzz DIRECTORY COUNT SEED CERTIFICATE (RECORDS INPUT)...
#       COUNT times: one of the files of records with one to three of its values changed at
#       random (a number for another, a value of another kind, a key or an element taken
#       away, an element twice), or its input with a line changed, and both checkers on it,
#       with the input or without. They must agree as above, but for the two cases the C
#       program's head names:
#         - the script stops with a Python exception (a traceback, no verdict): the program
#           must then reject;
#         - the program rejects because an integer is beyond 64 bits or the claim's arithmetic
#           leaves 128 bits, which the script's integers do not: the script may say anything.
#       A line at the end counts the outcomes.
import copy
import json
import os
import random
import subprocess
import sys

script, program, mode = sys.argv[1], sys.argv[2], sys.argv[3]


def run(arguments):
    a = subprocess.run([sys.executable, script] + arguments, capture_output=True, text=True)
    b = subprocess.run([program] + arguments, capture_output=True, text=True)
    return a, b


if mode == "same":
    a, b = run(sys.argv[4:])
    if a.stdout == b.stdout and a.returncode == b.returncode:
        # What the program printed, which is what the script printed; and their status.
        sys.stdout.write(b.stdout)
        sys.stderr.write(b.stderr)
        sys.exit(b.returncode)
    print("THE TWO CHECKERS DIFFER\nthe script ends with %d and prints:\n%s%s\nthe program ends with %d and prints:\n%s%s"
          % (a.returncode, a.stdout, a.stderr, b.returncode, b.stdout, b.stderr))
    sys.exit(3)

directory, count, seed, certificate = sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
pairs = list(zip(sys.argv[8::2], sys.argv[9::2]))
rng = random.Random(seed)
os.makedirs(directory, exist_ok=True)

NUMBERS = [0, 1, -1, 2, 3, 4, 5, 7, 8, 15, 16, 63, 64, 127, 128, 255, 256, 2 ** 31, 2 ** 32, 2 ** 62, 2 ** 63 - 1,
           -2 ** 63, 2 ** 63, 2 ** 64 - 1, 2 ** 64, -2 ** 63 - 1, 10 ** 30]
OTHERS = [None, True, False, "x", "", 1.5, [], {}, [1], {"level": 0}]
STRINGS = ["PROVEN", "UNKNOWN", "SYMBOLIC", "PROPOSED", "live_z3", "offline_rule_spec", "extent_at_least", "argument",
           "extent", "C", "A", "B", "level0", "memref<4x4xf32>", "memref<?x?xf32>", "memref<f32>", "memref<4x?>",
           "extent 0 of root 0 >= argument 3", "extent 1 of root 0 >= 4", "extent 1 of root 0 >= 2 * argument 3 + 1",
           "extent 0 of root 2 >= argument 3 - 1 + ", "not asked: an instance of rule dynamic-bounds.unsigned",
           "dynamic-bounds.unsigned", "gather.pull", "generalized-gemm-nest/2", "NOT_VERIFIED"]


def places(value, path, out):
    """Every (container, key) below `value`."""
    if isinstance(value, dict):
        for key in value:
            out.append((value, key))
            places(value[key], path + [key], out)
    elif isinstance(value, list):
        for index in range(len(value)):
            out.append((value, index))
            places(value[index], path + [index], out)


def mutate(document):
    """One change, inside the first nest of the first function: where the claim is."""
    function = document[0]
    nests = function.get("nests")
    nest = nests[0] if isinstance(nests, list) and nests and isinstance(nests[0], dict) else function
    gemm = nest.get("gemm") if isinstance(nest.get("gemm"), dict) and nest.get("gemm") else nest
    bounds = gemm.get("dynamic_bounds") if isinstance(gemm.get("dynamic_bounds"), dict) else gemm
    region = rng.choice([gemm, gemm, gemm, bounds or gemm, bounds or gemm, nest, function])
    found = []
    places(region, [], found)
    if not found:
        return
    container, key = rng.choice(found)
    value = container[key]
    kind = rng.random()
    if kind < 0.45 and isinstance(value, int) and not isinstance(value, bool):
        container[key] = rng.choice(NUMBERS + [value + 1, value - 1, -value, value * 2])
    elif kind < 0.60 and isinstance(value, str):
        container[key] = rng.choice(STRINGS)
    elif kind < 0.70 and isinstance(value, bool):
        container[key] = not value
    elif kind < 0.80:
        container[key] = copy.deepcopy(rng.choice(OTHERS))
    elif kind < 0.90:
        del container[key]
    elif isinstance(container, list):
        container.insert(key, copy.deepcopy(value))
    else:
        container[key] = rng.choice(NUMBERS)


LINE_EDITS = [("%k]", "3 - %k]"), ("%k]", "%k + 1]"), ("[%i,", "[2 * %i,"), ("%i,", "%j,"), ("3 - %k", "%k"),
              ("3 - %k", "3 - 2 * %k"), ("3 - %k", "%k * %k"), ("to %M", "to %N"), ("to 4", "to 5"), ("to %K", "to 4"),
              ("= 0 to", "= 1 to"), ("step %c1", "step %c0"), ("?x?", "4x4"), ("4x4", "?x?"), ("arith.mulf", "arith.divf"),
              ("{llvm.noalias}", ""), ("%C[", "%A["), ("affine.load", "memref.load"), ("%M: index", "%M: i64"),
              ("}", ""), ("return", "return %c")]


def mutate_input(text, name):
    lines = text.split("\n")
    begin = next(n for n, line in enumerate(lines) if "@%s(" % name in line)
    end = next(n for n in range(begin, len(lines)) if lines[n] == "}")
    for _ in range(40):
        at = rng.randint(begin, end)
        kind = rng.random()
        if kind < 0.75:
            old, new = rng.choice(LINE_EDITS)
            if old in lines[at]:
                lines[at] = lines[at].replace(old, new, 1)
                break
        elif kind < 0.9:
            lines.insert(at, lines[at])
            break
        else:
            del lines[at]
            break
    return "\n".join(lines)


counts = {"the same": 0, "the script stops with an exception and the program rejects": 0,
          "the program rejects for 64 or 128 bits": 0}
outcomes = {"CONFIRMED": 0, "REJECTED": 0, "no claim": 0, "not read": 0}
for number in range(count):
    records, source = rng.choice(pairs)
    document = json.load(open(records))
    name = document[0]["function"]
    if not isinstance(document[0], dict) or not isinstance(name, str):
        sys.exit("fuzz: %s is no file of records to change" % records)
    changed_records = os.path.join(directory, "records.json")
    changed_input = os.path.join(directory, "input.mlir")
    text = open(source).read()
    if rng.random() < 0.25:
        text = mutate_input(text, name)
    else:
        for _ in range(rng.choice((1, 1, 1, 2, 3))):
            mutate(document)
    json.dump(document, open(changed_records, "w"))
    open(changed_input, "w").write(text)
    arguments = [changed_records] + (["--record-only"] if rng.random() < 0.3 else ["--mlir", changed_input])
    if rng.random() < 0.85:
        arguments += ["--certificate", certificate]
    a, b = run(arguments)
    said = b.stdout.split("\n")[0]
    outcomes["CONFIRMED" if "CONFIRMED" in said else "REJECTED" if "REJECTED" in said
             else "no claim" if b.returncode == 0 else "not read"] += 1
    if a.stdout == b.stdout and a.returncode == b.returncode:
        counts["the same"] += 1
    elif "Traceback" in a.stderr and b.returncode == 1 and "REJECTED" in b.stdout:
        counts["the script stops with an exception and the program rejects"] += 1
    elif b.returncode == 1 and ("beyond 64 bits" in b.stdout or "does not fit 128 bits" in b.stdout):
        counts["the program rejects for 64 or 128 bits"] += 1
    else:
        keep = os.path.join(directory, "differ-%d" % number)
        os.makedirs(keep, exist_ok=True)
        os.replace(changed_records, os.path.join(keep, "records.json"))
        os.replace(changed_input, os.path.join(keep, "input.mlir"))
        print("THE TWO CHECKERS DIFFER on change %d (kept in %s), with %s" % (number, keep, " ".join(arguments[1:])))
        print("the script ends with %d and prints:\n%s%s" % (a.returncode, a.stdout, a.stderr[-600:]))
        print("the program ends with %d and prints:\n%s%s" % (b.returncode, b.stdout, b.stderr[-600:]))
        sys.exit(1)
print("fuzz: %d changed files (seed %d): %s" % (count, seed, "; ".join("%d %s" % (v, k) for k, v in counts.items())))
print("fuzz: the program said %s" % ", ".join("%d %s" % (v, k) for k, v in outcomes.items()))
sys.exit(0 if outcomes["CONFIRMED"] and outcomes["REJECTED"] else 1)
