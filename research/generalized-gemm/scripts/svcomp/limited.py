#!/usr/bin/env python3
"""Runs a command with limits that hold for the whole process tree it starts, and records what it used.

    limited.py --record FILE [--cpu S] [--wall S] [--memory BYTES|7GB] [--cores N] [--cpus LIST]
               [--stdout FILE] -- COMMAND ...

Why this file: `ulimit -t` (RLIMIT_CPU) is a limit of one process. A program that starts others
(a validator that starts a JVM and SMT solvers) passes it: each child has a budget of its own.
Here the command is put into a control group (cgroup v2) of its own, and the limits are those of
the group:

  CPU time   --cpu S: usage_usec of the group's cpu.stat, every process in it, read every 50 ms;
             at S the group is killed (cgroup.kill). A command that ends by itself with more than
             S is recorded as over the limit, too.
  cores      --cores N (or --cpus LIST, the CPUs themselves): cpu.max of the group is N CPUs'
             worth of time per period, which no process of the group can lift while it is in the group, and the CPU
             affinity of the command is N CPUs (LIST, or $GG_LIMITED_CPUS, or the first N this
             process may use). The affinity alone could be widened by the program; the quota not.
             The cpuset controller is not used: systemd gives a user's session cpu, memory and
             pids only.
  memory     --memory: memory.max of the group, with memory.swap.max 0 and memory.oom.group 1:
             the kernel kills the whole group when it cannot stay under the limit. What is
             counted is what the kernel charges to the group: anonymous memory, page cache and
             kernel memory of its processes. peak_memory_bytes is the group's memory.peak.
  wall time  --wall S: a backstop; at S the group is killed.

FILE (new) gets one JSON object: the limits, cpu_seconds, wall_seconds, peak_memory_bytes,
terminated_by ("" or cpu, wall, memory), exit, and how each limit was put in place. Exit code:
that of the command; 124 where a limit ended it; where the limits could not be put in place the
command is NOT run and the exit code is 125 (no cgroup v2, a controller or a file of the group
missing, the command cannot be started) or what systemd-run gave (no user session to ask for a
scope: 1). There is no record then; a caller takes "no record" as "not run".

What the limits do not hold for:
  - a process that asks systemd for a scope of its own (`systemd-run --user --scope ...`) is put
    into a new group outside this one: outside the quota, the memory limit, the accounting and
    the kill. Only its CPU affinity stays, and that it can widen. A program that does not ask
    for such a scope cannot leave.
  - the limits of CPU seconds and of wall time are kept by this script while it runs: when it is
    killed (SIGKILL) the command goes on with the limits of memory and of CPUs alone, and no
    record is written.

How: this script runs itself again inside a new systemd user scope with Delegate=yes; there it
makes two groups, one for itself and one for the command, turns the controllers on, writes the
limits and starts the command in its group. The script's own CPU time and memory are not the
command's.
"""
import argparse, json, os, signal, subprocess, sys, threading, time

INNER = "GG_LIMITED_INNER"
PERIOD = 100000  # microseconds, cpu.max
POLL = 0.05


def size(text):
    m = {"KB": 1000, "MB": 1000**2, "GB": 1000**3, "KIB": 1 << 10, "MIB": 1 << 20, "GIB": 1 << 30}
    t = text.strip().upper()
    for unit in sorted(m, key=len, reverse=True):
        if t.endswith(unit):
            return int(float(t[:-len(unit)]) * m[unit])
    return int(t)


def read(path):
    with open(path) as f:
        return f.read()


def put(path, text):
    with open(path, "w") as f:
        f.write(text)


def stat(text):
    return {k: int(v) for k, v in (line.split() for line in text.splitlines() if line.strip())}


def arguments(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", required=True, help="new file: what was limited and what was used (JSON)")
    ap.add_argument("--cpu", type=float, default=0, help="CPU seconds of the whole process tree; 0: no limit")
    ap.add_argument("--wall", type=float, default=0, help="wall seconds; 0: no limit")
    ap.add_argument("--memory", type=size, default=0, help="bytes, or 7GB / 512MiB; 0: no limit")
    ap.add_argument("--cores", type=int, default=0, help="number of CPUs; 0: no limit")
    ap.add_argument("--cpus", default="", help="the CPUs themselves, as 2,3 (then --cores is their number)")
    ap.add_argument("--stdout", help="file for what the command prints (stdout and stderr); default: passed on")
    ap.add_argument("command", nargs="+")
    a = ap.parse_args(argv)
    if a.command[0] == "--":
        a.command = a.command[1:]
    if os.path.lexists(a.record):
        raise SystemExit(f"limited.py: {a.record} exists: a record is written once; the command was not run")
    return a


def chosen_cpus(a):
    usable = sorted(os.sched_getaffinity(0))
    text = a.cpus or os.environ.get("GG_LIMITED_CPUS", "")
    if text:
        cpus = [int(x) for x in text.split(",")]
        if a.cores and a.cores != len(cpus):
            raise SystemExit(f"limited.py: --cores {a.cores} and the CPUs {text} do not agree")
        missing = [c for c in cpus if c not in usable]
        if missing:
            raise SystemExit(f"limited.py: CPUs {missing} are not usable by this process ({usable})")
        return cpus
    if a.cores:
        if a.cores > len(usable):
            raise SystemExit(f"limited.py: {a.cores} cores asked for, {len(usable)} usable")
        return usable[:a.cores]
    return []


def outer(argv):
    """Starts this script again in a delegated scope. systemd-run with --scope runs the command
    as its own child's replacement: its exit code is that of the inner script."""
    env = dict(os.environ, **{INNER: "1"})
    cmd = ["systemd-run", "--user", "--scope", "--quiet", "--collect", "-p", "Delegate=yes", "--",
           sys.executable, os.path.abspath(__file__)] + argv
    try:
        return subprocess.run(cmd, env=env).returncode
    except OSError as e:
        print(f"limited.py: cannot start systemd-run: {e}; the command was not run", file=sys.stderr)
        return 125


def inner(argv):
    a = arguments(argv)
    cpus = chosen_cpus(a)
    record = {"command": a.command, "limits": {"cpu_seconds": a.cpu or None, "wall_seconds": a.wall or None,
                                               "memory_bytes": a.memory or None, "cores": len(cpus) or None},
              "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    try:
        line = [l for l in read("/proc/self/cgroup").splitlines() if l.startswith("0::")][0]
        top = "/sys/fs/cgroup" + line[3:]
        run, monitor = os.path.join(top, "run"), os.path.join(top, "monitor")
        os.mkdir(monitor); os.mkdir(run)
        put(os.path.join(monitor, "cgroup.procs"), str(os.getpid()))
        put(os.path.join(top, "cgroup.subtree_control"), "+cpu +memory +pids")
        how = {"cgroup": run, "controllers": read(os.path.join(run, "cgroup.controllers")).split(),
               "kernel": os.uname().release}
        if a.memory:
            put(os.path.join(run, "memory.max"), str(a.memory))
            put(os.path.join(run, "memory.swap.max"), "0")
            put(os.path.join(run, "memory.oom.group"), "1")
        if cpus:
            put(os.path.join(run, "cpu.max"), f"{len(cpus) * PERIOD} {PERIOD}")
        how.update({"memory.max": read(os.path.join(run, "memory.max")).strip(),
                    "memory.swap.max": read(os.path.join(run, "memory.swap.max")).strip(),
                    "memory.oom.group": read(os.path.join(run, "memory.oom.group")).strip(),
                    "cpu.max": read(os.path.join(run, "cpu.max")).strip(),
                    "cpu_affinity": cpus or sorted(os.sched_getaffinity(0)),
                    "cpu_time": f"cpu.stat usage_usec of the group, read every {POLL} s; cgroup.kill at the limit"})
        for need in ("cpu", "memory"):
            if need not in how["controllers"]:
                raise OSError(f"the controller {need} is not delegated to {run}")
        for need in ("cgroup.kill", "cpu.stat", "memory.peak", "memory.swap.peak", "memory.events", "pids.peak"):
            if not os.path.exists(os.path.join(run, need)):  # used below: found missing now, not after the command
                raise OSError(f"{run} has no {need}")
    except (OSError, IndexError) as e:
        print(f"limited.py: the limits could not be put in place ({e}); the command was not run", file=sys.stderr)
        return 125
    record["enforcement"] = how

    def enter():  # in the child, before the command replaces it: every later process is born in the group
        put(os.path.join(run, "cgroup.procs"), "0")
        if cpus:
            os.sched_setaffinity(0, cpus)

    usage = lambda: stat(read(os.path.join(run, "cpu.stat")))
    kill = lambda: put(os.path.join(run, "cgroup.kill"), "1")
    out = open(a.stdout, "wb") if a.stdout else None
    ended = []
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):  # before the command: no moment without them
        signal.signal(s, lambda n, _: (ended.append("signal " + str(n)), kill()))
    start = time.monotonic()
    try:
        child = subprocess.Popen(a.command, stdout=out, stderr=subprocess.STDOUT if out else None, preexec_fn=enter)
    except (OSError, subprocess.SubprocessError) as e:
        print(f"limited.py: cannot start {a.command[0]}: {e}; the command was not run", file=sys.stderr)
        return 125
    done = threading.Event()
    threading.Thread(target=lambda: (child.wait(), done.set()), daemon=True).start()
    while not done.wait(POLL):
        if ended:
            continue
        if a.cpu and usage()["usage_usec"] >= a.cpu * 1e6:
            ended.append("cpu"); kill()
        elif a.wall and time.monotonic() - start >= a.wall:
            ended.append("wall"); kill()
    wall = time.monotonic() - start
    # the command has ended; processes it left behind are still in the group: they end here, and
    # the numbers below are read after the last of them
    if read(os.path.join(run, "cgroup.procs")).strip():
        kill()
        for _ in range(200):
            if not read(os.path.join(run, "cgroup.procs")).strip():
                break
            time.sleep(0.01)
    if out:
        out.close()
    u = usage()
    events = stat(read(os.path.join(run, "memory.events")))
    cpu = u["usage_usec"] / 1e6
    by = ended[0] if ended else ""
    if events.get("oom_kill", 0) or events.get("oom_group_kill", 0):
        by = "memory"  # the kernel's kill comes first: it is why the command ended
    elif not by and a.cpu and cpu >= a.cpu:
        by = "cpu"  # ended by itself between two readings, with more than the limit
    record.update(finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"), exit=child.returncode, terminated_by=by,
                  cpu_seconds=round(cpu, 6), cpu_user_seconds=round(u.get("user_usec", 0) / 1e6, 6),
                  cpu_system_seconds=round(u.get("system_usec", 0) / 1e6, 6), wall_seconds=round(wall, 3),
                  peak_memory_bytes=int(read(os.path.join(run, "memory.peak"))),
                  peak_swap_bytes=int(read(os.path.join(run, "memory.swap.peak"))),
                  peak_processes=int(read(os.path.join(run, "pids.peak"))),
                  throttled_usec=u.get("throttled_usec"), memory_events=events)
    with open(a.record, "x") as f:
        json.dump(record, f, indent=1, sort_keys=True)
        f.write("\n")
    if by:
        return 124
    return child.returncode if child.returncode >= 0 else 128 - child.returncode


if __name__ == "__main__":
    if os.environ.get(INNER) == "1":
        del os.environ[INNER]  # the command, and a limited.py it may start, begin afresh
        sys.exit(inner(sys.argv[1:]))
    arguments(sys.argv[1:])  # a wrong command line is said here, before a scope is made
    sys.exit(outer(sys.argv[1:]))
