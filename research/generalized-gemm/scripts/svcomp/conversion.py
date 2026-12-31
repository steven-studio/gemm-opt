#!/usr/bin/env python3
"""One program from C to MLIR in a process of its own, so that the conversion of a task can be put
under the limits of the task (limited.py) and what it used can be recorded.

    conversion.py --converter .../cook_wdk/convert.py --target TRIPLE [--effective FILE] -- ARGS

ARGS are the arguments of convert.py, with one file. convert.py is not changed and not copied: it is
loaded from --converter and its main() is called, with the ONE change run_termination.py always made
from outside (the clang target, see there). FILE gets what convert.py parsed, defaults included.
The exit code is 0 where convert.py came to its end (the file converted or refused: the line of its
conversion.tsv says which), and that of an uncaught error otherwise.

one(...) is what run_termination.py --task-budget calls for each task: this script under limited.py.
"""
import argparse, importlib.util, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def one(source, flags, work, *, target, converter, limiter, cpu, wall, memory, cpus, python=sys.executable):
    """Converts source in a control group of its own (cpu and wall in seconds, memory as limited.py reads
    it, cpus as "2,3"), into the new directory work. Returns a dict:
      status   converted | refused | timeout | memory | not limited | failed
      note     the converter's note, or why there is no result
      mlir     the file made (converted only)
      cpu_seconds, wall_seconds, peak_memory_bytes, ended_by ("" or cpu, wall, memory): of the whole
               process tree, from the limiter's record; "" where there is no record (not limited)
      effective  what convert.py parsed, or None"""
    os.makedirs(work)
    made, record, log = os.path.join(work, "out"), os.path.join(work, "limits.json"), os.path.join(work, "log.txt")
    effective = os.path.join(work, "effective.json")
    cmd = [python, limiter, "--record", record, "--cpu", str(cpu), "--wall", str(wall), "--memory", str(memory),
           "--cpus", cpus, "--stdout", log, "--",
           python, os.path.join(HERE, "conversion.py"), "--converter", converter, "--target", target,
           "--effective", effective, "--"] + list(flags) + ["--out", made, source]
    done = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    base = os.path.splitext(os.path.basename(source))[0]
    r = {"status": "failed", "note": "", "mlir": "", "cpu_seconds": "", "wall_seconds": "", "peak_memory_bytes": "",
         "ended_by": "", "effective": None, "command": cmd}
    try:
        with open(effective) as f:
            r["effective"] = json.load(f)
    except (OSError, ValueError):
        pass
    try:
        with open(record) as f:
            used = json.load(f)
    except (OSError, ValueError):
        r.update(status="not limited", ended_by="not limited",
                 note="conversion: the limits could not be put in place, nothing was converted: "
                      + (done.stderr.strip().splitlines() or ["no record"])[-1][:200])
        return r
    r.update(cpu_seconds=f"{float(used.get('cpu_seconds') or 0):.2f}", wall_seconds=f"{float(used.get('wall_seconds') or 0):.2f}",
             peak_memory_bytes=used.get("peak_memory_bytes") or 0, ended_by=used.get("terminated_by") or "")
    if r["ended_by"] in ("cpu", "wall"):
        r.update(status="timeout", note=f"conversion: ended at the limit of {'CPU' if r['ended_by'] == 'cpu' else 'wall'} time "
                                        f"({cpu if r['ended_by'] == 'cpu' else wall:g} s), after {r['cpu_seconds']} s of CPU time")
        return r
    if r["ended_by"] == "memory":
        r.update(status="memory", note=f"conversion: ended at the limit of memory ({memory})")
        return r
    line = []
    try:
        with open(os.path.join(made, "conversion.tsv")) as f:
            line = [l.split("\t") for l in f.read().splitlines()[1:] if l.split("\t")[0] == base]
    except OSError:
        pass
    path = os.path.join(made, base + ".mlir")
    if used.get("exit") == 0 and line and line[0][2] == "converted" and os.path.isfile(path):
        r.update(status="converted", note=line[0][-1], mlir=path)
    elif used.get("exit") == 0 and line and line[0][2] == "refused":
        r.update(status="refused", note=line[0][-1])
    else:
        last = ""
        try:
            with open(log, errors="replace") as f:
                last = (f.read().strip().splitlines() or [""])[-1][:200]
        except OSError:
            pass
        r.update(note=f"conversion failed: the converter ended with exit code {used.get('exit')}: {last}")
    return r


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--converter", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--effective")
    ap.add_argument("rest", nargs="+")
    a = ap.parse_args(argv)
    rest = a.rest[1:] if a.rest[0] == "--" else a.rest
    spec = importlib.util.spec_from_file_location("convert", a.converter)
    convert = importlib.util.module_from_spec(spec); spec.loader.exec_module(convert)
    plain_run = convert.run
    convert.run = lambda cmd: plain_run([("--target=" + a.target) if c.startswith("--target=") else c for c in cmd])
    plain_parse = argparse.ArgumentParser.parse_args
    seen = {}

    def parse(self, *args, **kwargs):  # what convert.py works with, defaults included
        values = plain_parse(self, *args, **kwargs)
        seen.update(vars(values))
        if a.effective:  # at once: a conversion that a limit ends has parsed its arguments, too
            with open(a.effective, "w") as f:
                json.dump({k: v for k, v in seen.items() if k != "files"}, f, indent=1, sort_keys=True, default=str)
        return values
    argparse.ArgumentParser.parse_args = parse
    sys.argv = ["convert.py"] + rest
    try:
        convert.main()
    finally:
        argparse.ArgumentParser.parse_args = plain_parse


if __name__ == "__main__":
    main(sys.argv[1:])
