# For records_gate_mutants.test and contract_mutants.test. Runs a reader of records
# (gemm-opt --check-nest-records, or gemm-opt --target=abstract) on mutants of a records file,
# one change each, and prints what the reader says of one nest of one function:
#
#   - a deletion mutant for every key of that function's object, at every depth, in the
#     order of the keys (generated: a key the record gains later gets its mutant by itself);
#   - the edits of a file of edits (--edits), each a list of steps
#       {"path": P, "delete": true} | {"path": P, "set": V} | {"path": P, "append": V},
#     with P a path such as nests[0].gemm.box from the function's object, or from the whole
#     document when it starts with $ ($[0].schema).
#
# A deletion mutant the reader says the same of as of the file itself is not printed: the
# reader does not read that key, or does not depend on it. Every other one is a line, the
# reason as the reader gave it. An edit is always a line, "as written" when the reader says
# the same. The output is compared with a file of the test.
import argparse
import copy
import json
import os
import re
import subprocess
import sys


def steps_of(path):
    """nests[0].gemm.box -> ["nests", 0, "gemm", "box"]"""
    out = []
    for part in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        out.append(int(part[1:-1]) if part.startswith("[") else part)
    return out


def paths_of(value, prefix=""):
    """Every key of every object in `value`, as a path, the keys sorted."""
    if isinstance(value, dict):
        for key in sorted(value):
            path = f"{prefix}.{key}" if prefix else key
            yield path
            yield from paths_of(value[key], path)
    elif isinstance(value, list):
        for index, element in enumerate(value):
            yield from paths_of(element, f"{prefix}[{index}]")


def apply(document, function, step):
    path = step["path"]
    root = function
    if path.startswith("$"):
        root, path = document, path[1:].lstrip(".")
    parts = steps_of(path)
    if not parts:  # The whole document: only `set` replaces it.
        return step["set"]
    at = root
    for part in parts[:-1]:
        at = at[part]
    last = parts[-1]
    if step.get("delete"):
        del at[last]
    elif "set" in step:
        at[last] = step["set"]
    elif "append" in step:
        at[last].append(step["append"])
    else:
        raise ValueError(f"an edit of {step['path']} says nothing to do")
    return document


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gemm-opt", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--records", required=True)
    parser.add_argument("--function", required=True)
    parser.add_argument("--nest", type=int, default=0)
    parser.add_argument("--mode", choices=["gate", "contract"], required=True)
    parser.add_argument("--edits")
    parser.add_argument("--no-deletions", action="store_true")
    parser.add_argument("--scratch", required=True, help="a file this script may overwrite")
    parser.add_argument("extra", nargs="*", help="more arguments of gemm-opt")
    args = parser.parse_args()

    with open(args.records) as handle:
        document = json.load(handle)
    index = next(i for i, f in enumerate(document) if f.get("function") == args.function)
    where = f"nest {args.nest} of {args.function}: "

    def say(mutant):
        """What the reader says of the nest with `mutant` as the records file."""
        with open(args.scratch, "w") as handle:
            json.dump(mutant, handle)
        command = [args.gemm_opt, args.input, f"--function={args.function}"] + args.extra
        if args.mode == "gate":
            command.append(f"--check-nest-records={args.scratch}")
        else:
            command += ["--target=abstract", f"--records={args.scratch}"]
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode != 0:
            text = done.stderr.strip().splitlines()
            return "error: " + (text[-1] if text else "").replace(args.scratch, "<records>")
        for line in done.stdout.splitlines():
            if line.startswith(where):
                rest = line[len(where):]
                # A hash of the nest and the path of the file are not what is compared.
                rest = re.sub(r"\(binding [0-9a-f]+,", "(binding <sha>,", rest)
                return rest.replace(args.scratch, "<records>")
        return "nothing said of the nest"

    baseline = say(document)
    print(f"as written: {baseline}")

    if not args.no_deletions:
        for path in paths_of(document[index]):
            mutant = copy.deepcopy(document)
            apply(mutant, mutant[index], {"path": path, "delete": True})
            said = say(mutant)
            if said != baseline:
                print(f"delete {path}: {said}")

    if args.edits:
        with open(args.edits) as handle:
            edits = json.load(handle)
        for edit in edits:
            mutant = copy.deepcopy(document)
            for step in edit["steps"]:
                mutant = apply(mutant, mutant[index] if isinstance(mutant, list) and len(mutant) > index else None,
                               step)
            said = say(mutant)
            print(f"{edit['name']}: " + (said if said != baseline else "as written"))
    os.remove(args.scratch)


if __name__ == "__main__":
    sys.exit(main())
