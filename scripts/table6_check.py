#!/usr/bin/env python3
"""Environment lock and result comparison for Table 6 (scripts/reproduce_table6.sh).

  table6_check.py env [--lock scripts/table6.lock.json] [--write]
      Compare this machine with the lock (package versions, GPU, the pinned sources).
      --write records the current environment and the file hashes of the reference log.
  table6_check.py compare --new NEW.csv [--log NEW_raw.log] [--ref results/moe_real_qwen_deepseek.csv]
                          [--tol 0.25] [--md OUT.md]
      Compare a new run of bench_moe_real.py with the reference CSV cell by cell.

What `compare` checks, and how strictly:
  exact      E, top-k, d_model, d_ff, shared width, rows, max M_p, empty experts, host syncs.
             The weights, the corpus and the router are deterministic, so the routing of a
             (model, routing, N) cell must be identical. A difference is a FAIL (exit 1).
  correct    in the new run: float64 check PASS, CP-vs-Loop check PASS, guard flag clear;
             the sha256 of every input file in the lock appears in the new log. Else FAIL.
  latency    total_ms of every (cell, mode, implementation) and the three speedups of CP,
             relative to the reference; outside --tol they are listed as DRIFT (exit 2).
             Latency is a property of the machine's state, not only of the code: see
             REPRODUCE.md, "Run-to-run variation".
Exit status: 0 all within tolerance, 1 FAIL, 2 only latency drift.
"""
import argparse
import csv
import hashlib
import importlib.metadata as md
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PINNED = ["tools/grouped-gemm-triton/bench/bench_moe_real.py",
          "tools/grouped-gemm-triton/bench/deepseek_official_ref.py",
          "tools/grouped-gemm-triton/bench/bench_bmm_capacity.py",
          "tools/grouped-gemm-triton/bench/bench_moe_e2e.py",
          "tools/grouped-gemm-triton/grouped_gemm_triton.py",
          "tools/grouped-gemm-triton/test/moe_grouped.record.json",
          "results/moe_real_qwen_deepseek.csv",
          "results/moe_real_qwen_deepseek_raw.log"]
# Imported by the benchmark, and different in the working tree from the pinned commit when
# Table 6 was produced: pinned by content hash instead.
BY_HASH = ["tools/grouped-gemm-triton/bench/bench_block_m.py"]
PACKAGES = ["torch", "triton", "numpy", "transformers", "safetensors", "tokenizers", "huggingface_hub", "pyarrow"]
COMPAT = os.path.join(ROOT, ".venv-moe", "compat-transformers-4.36")
EXACT = ["E", "top_k", "d_model", "d_ff", "d_ff_shared", "n_shared", "shared_gate", "rows", "max_rows", "empty_experts", "host_syncs"]
ORDER = ("ours_nosync", "B_static", "B_dynamic", "A_nosync")
LABEL = {"ours_nosync": "CP", "B_static": "Static-Pad", "B_dynamic": "Dyn-Pad", "A_nosync": "Loop"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*args):
    return subprocess.run(["git", "-C", ROOT] + list(args), capture_output=True, text=True)


def log_hashes(path):
    """{file name: sha256} of the 'file NAME: N bytes, sha256 H' lines of a raw log."""
    out = {}
    with open(path) as f:
        text = f.read()
    for name, h in re.findall(r"file (\S+): [\d,]+ bytes, sha256 ([0-9a-f]{64})", text):
        out.setdefault(name, set()).add(h)
    m = re.search(r"== corpus \S+ (\S+)\n.*\n\s+[\d,]+ bytes, sha256 ([0-9a-f]{64})", text)
    if m:
        out.setdefault(m.group(1), set()).add(m.group(2))
    for h in re.findall(r"modeling_deepseek\.py, UNMODIFIED \(trust_remote_code; [\d,]+ bytes, sha256 ([0-9a-f]{64})", text):
        out.setdefault("modeling_deepseek.py", set()).add(h)
    return {k: sorted(v) for k, v in out.items()}


def current_env():
    import torch
    env = {"python": sys.version.split()[0], "packages": {}}
    for p in PACKAGES:
        try:
            env["packages"][p] = md.version(p)
        except md.PackageNotFoundError:
            env["packages"][p] = None
    env["cuda_runtime"] = torch.version.cuda
    env["gpu"] = torch.cuda.get_device_name() if torch.cuda.is_available() else None
    r = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True)
    env["nvidia_driver"] = r.stdout.strip().split("\n")[0] if r.returncode == 0 else None
    env["compat_transformers"] = None
    for d in (os.listdir(COMPAT) if os.path.isdir(COMPAT) else []):
        m = re.match(r"transformers-(.+)\.dist-info", d)
        if m:
            env["compat_transformers"] = m.group(1)
    return env


def cmd_env(a):
    env = current_env()
    if a.write:
        lock = {"pinned_commit": git("rev-parse", "HEAD").stdout.strip(),
                "pinned_sources": PINNED,
                "by_hash": {f: sha256(os.path.join(ROOT, f)) for f in BY_HASH},
                "environment": env,
                "input_files_sha256": log_hashes(os.path.join(ROOT, "results", "moe_real_qwen_deepseek_raw.log"))}
        with open(a.lock, "w") as f:
            json.dump(lock, f, indent=1, sort_keys=True)
            f.write("\n")
        print(f"wrote {a.lock}")
        return 0
    with open(a.lock) as f:
        lock = json.load(f)
    bad = warn = 0
    pin = lock["pinned_commit"]
    head = git("rev-parse", "HEAD").stdout.strip()
    anc = git("merge-base", "--is-ancestor", pin, "HEAD").returncode == 0
    print(f"pinned commit {pin[:12]}; HEAD {head[:12]} ({'pin is an ancestor of HEAD' if anc else 'PIN IS NOT AN ANCESTOR OF HEAD'})")
    for f in lock["pinned_sources"]:
        same = git("diff", "--quiet", pin, "--", f).returncode == 0
        print(f"  [{'ok' if same else 'DIFF'}] {f}" + ("" if same else "   differs from the pinned commit"))
        bad += not same
    for f, h in lock["by_hash"].items():
        same = sha256(os.path.join(ROOT, f)) == h
        in_commit = git("diff", "--quiet", pin, "--", f).returncode == 0
        print(f"  [{'ok' if same else 'DIFF'}] {f}   sha256 {'matches' if same else 'DIFFERS FROM'} the lock"
              f" ({'same as' if in_commit else 'not the version in'} the pinned commit)")
        bad += not same
    want = lock["environment"]
    for k in ("python", "cuda_runtime", "gpu", "nvidia_driver", "compat_transformers"):
        ok = env[k] == want[k]
        print(f"  [{'ok' if ok else 'WARN'}] {k}: {env[k]}" + ("" if ok else f"   (lock: {want[k]})"))
        warn += not ok
    for p, v in want["packages"].items():
        ok = env["packages"].get(p) == v
        print(f"  [{'ok' if ok else 'WARN'}] {p} {env['packages'].get(p)}" + ("" if ok else f"   (lock: {v})"))
        warn += not ok
    print(f"environment: {bad} source difference(s), {warn} version difference(s)")
    return 1 if bad else (2 if warn else 0)


def load(path):
    with open(path) as f:
        return {(r["model"], r["routing"], int(r["N"]), r["mode"], r["impl"]): r for r in csv.DictReader(f)}


def cmd_compare(a):
    ref, new = load(a.ref), load(a.new)
    fails, drift, out = [], [], []
    P = out.append
    missing = [k for k in new if k not in ref]
    if missing:
        fails.append(f"{len(missing)} rows of the new run have no reference row, e.g. {missing[0]}")
    cells = sorted({k[:4] for k in new if k in ref}, key=lambda c: (c[0], ("wikitext", "zipf", "uniform").index(c[1]), c[3], c[2]))
    for k, r in new.items():
        if k not in ref:
            continue
        for f in EXACT:
            if r[f] != ref[k][f]:
                fails.append(f"{k}: {f} = {r[f]}, reference {ref[k][f]}")
        if r["pass_vs_f64"] != "1" or r["cp_vs_loop_pass"] != "1":
            fails.append(f"{k}: correctness check failed (f64 {r['pass_vs_f64']}, CP vs Loop {r['cp_vs_loop_pass']})")
        if r["guard_flag"] not in ("", "0"):
            fails.append(f"{k}: guard flag set")
    if a.log:
        with open(a.lock) as f:
            want = json.load(f)["input_files_sha256"]
        got = log_hashes(a.log)
        for name, hs in sorted(want.items()):
            if name in got and not set(got[name]) <= set(hs):
                fails.append(f"input file {name}: sha256 {got[name]} not in the lock {hs}")
            elif name not in got:
                P(f"note: input file {name} is not in the new log (model not run)")
    P(f"reference {os.path.relpath(a.ref, ROOT)}  vs  new {os.path.relpath(os.path.abspath(a.new), ROOT)};  tolerance +-{100 * a.tol:.0f}%")
    P("speedup = baseline / CP. Each pair is reference -> new; '!' marks a value outside the tolerance.\n")
    P("| model | routing | N | mode | max M_p | CP ms | Static-Pad ms | Dyn-Pad ms | Loop ms | CP vs Static | CP vs Dyn | CP vs Loop |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    n_lat = n_spd = 0
    for c in cells:
        if any(c + (i,) not in new or c + (i,) not in ref for i in ORDER):
            continue
        t0 = {i: float(ref[c + (i,)]["total_ms"]) for i in ORDER}
        t1 = {i: float(new[c + (i,)]["total_ms"]) for i in ORDER}
        cols = []
        for i in ORDER:
            d = t1[i] / t0[i] - 1
            n_lat += 1
            bad = abs(d) > a.tol
            if bad:
                drift.append(f"{c} {LABEL[i]} total_ms {t0[i]:.3f} -> {t1[i]:.3f} ({100 * d:+.0f}%)")
            cols.append(f"{t0[i]:.3f} -> {t1[i]:.3f} ({100 * d:+.0f}%){'!' if bad else ''}")
        for i in ORDER[1:]:
            s0, s1 = t0[i] / t0["ours_nosync"], t1[i] / t1["ours_nosync"]
            d = s1 / s0 - 1
            n_spd += 1
            bad = abs(d) > a.tol
            flip = (s0 - 1) * (s1 - 1) < 0
            if bad:
                drift.append(f"{c} speedup vs {LABEL[i]} {s0:.2f}x -> {s1:.2f}x ({100 * d:+.0f}%)")
            cols.append(f"{s0:.2f}x -> {s1:.2f}x{'!' if bad else ''}{' (winner flips)' if flip else ''}")
        P(f"| {c[0]} | {c[1]} | {c[2]} | {c[3]} | {new[c + ('ours_nosync',)]['max_rows']} | " + " | ".join(cols) + " |")
    P("")
    P(f"exact fields and correctness: {'OK' if not fails else f'{len(fails)} FAIL'} over {sum(k in ref for k in new)} rows")
    for f in fails[:20]:
        P(f"  FAIL {f}")
    P(f"latency: {n_lat + n_spd - len(drift)}/{n_lat + n_spd} values within +-{100 * a.tol:.0f}% ({n_lat} latencies, {n_spd} speedups)")
    for d in drift[:40]:
        P(f"  DRIFT {d}")
    status = 1 if fails else (2 if drift else 0)
    P(f"RESULT: {['MATCH', 'FAIL', 'DRIFT (latency only)'][status]}")
    text = "\n".join(out)
    print(text)
    if a.md:
        with open(a.md, "w") as f:
            f.write(text + "\n")
    return status


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("env")
    e.add_argument("--lock", default=os.path.join(ROOT, "scripts", "table6.lock.json"))
    e.add_argument("--write", action="store_true")
    c = sub.add_parser("compare")
    c.add_argument("--ref", default=os.path.join(ROOT, "results", "moe_real_qwen_deepseek.csv"))
    c.add_argument("--new", required=True)
    c.add_argument("--log")
    c.add_argument("--lock", default=os.path.join(ROOT, "scripts", "table6.lock.json"))
    c.add_argument("--tol", type=float, default=0.25)
    c.add_argument("--md")
    a = ap.parse_args()
    return cmd_env(a) if a.cmd == "env" else cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
