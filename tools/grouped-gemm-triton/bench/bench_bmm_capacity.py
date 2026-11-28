#!/usr/bin/env python3
"""Why padded batched cuBLAS (Dyn-Pad / Static-Pad of bench_moe_real.py) is a step function
of its capacity: torch.bmm([E, cap, K] x [E, K, N]) against cap, for the gate/up and the
down GEMM of each model, with the GPU kernel cuBLAS launched (torch.profiler).

  .venv-moe/bin/python bench_bmm_capacity.py [--out results] [--models qwen,deepseek]
                                             [--max-cap 132] [--iters 30] [--warmup 5]

E, d_model, d_ff are read from the official config.json (bench_moe_real.read_spec). The
operands are random fp32 tensors of those shapes (seed 0): only the shapes matter for which
kernel runs; allow_tf32 = False. Timing: CUDA events around one bmm, median of --iters.
Writes moe_real_bmm_capacity.csv (every capacity) and moe_real_bmm_capacity.md (segments;
bench_moe_real.py appends it to its report as section 7).
"""
import argparse
import csv
import json
import os
import statistics
import sys
import time

import torch
from torch.profiler import ProfilerActivity, profile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_moe_real as real  # noqa: E402


def timed(fn, iters, warmup):
    v = []
    for i in range(warmup + iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        if i >= warmup:
            v.append(s.elapsed_time(e))
    return statistics.median(v)


def gpu_kernels(fn):
    """Names of the GPU kernels one call launches (memcpy/memset left out)."""
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    names = []
    for ev in p.events():
        if ev.device_type.name == "CUDA" and "emcpy" not in ev.name and "emset" not in ev.name:
            n = ev.name.replace("std::enable_if<true, void>::type ", "").replace("internal::", "")
            n = n.split("<")[0].split("(")[0].replace("void ", "").strip()
            if n not in names:
                names.append(n)
    return "+".join(names) or "?"


def segments(rows):
    """Consecutive capacities with the same kernels and no jump of more than 25 % in either
    GEMM from one capacity to the next."""
    segs = []
    for r in rows:
        if segs:
            p = segs[-1][-1]
            same = (r["kernel_gate_up"], r["kernel_down"]) == (p["kernel_gate_up"], p["kernel_down"])
            jump = max(r["gate_up_ms"] / p["gate_up_ms"], p["gate_up_ms"] / r["gate_up_ms"],
                       r["down_ms"] / p["down_ms"], p["down_ms"] / r["down_ms"])
            if same and jump <= 1.25:
                segs[-1].append(r)
                continue
        segs.append([r])
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "results"))
    ap.add_argument("--models", default="qwen,deepseek")
    ap.add_argument("--max-cap", type=int, default=132)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    t_start = time.time()
    command = " ".join([os.path.relpath(sys.executable, os.getcwd())] + sys.argv)
    print(f"# bench_bmm_capacity.py  started {time.strftime('%Y-%m-%d %H:%M:%S %z')}\n# command: {command}")
    print(f"GPU {torch.cuda.get_device_name()}, torch {torch.__version__} (CUDA {torch.version.cuda}), fp32, "
          f"allow_tf32 = {torch.backends.cuda.matmul.allow_tf32}; median of {a.iters} (warmup {a.warmup})")
    rows, md = [], []
    md.append("## 7. Padded batched cuBLAS against its capacity (bench_bmm_capacity.py)\n")
    md.append(f"`torch.bmm([E, cap, K] x [E, K, N])` alone, for the gate/up GEMM (K = d_model, N = d_ff) and the down GEMM "
              f"(K = d_ff, N = d_model) of each model; random fp32 operands of the real shapes (only the shapes matter for "
              f"the kernel), allow_tf32 = False, CUDA events, median of {a.iters}. kernel = the GPU kernel cuBLAS launched "
              f"(torch.profiler). {torch.cuda.get_device_name()}, torch {torch.__version__} (CUDA {torch.version.cuda}). "
              f"Command: `{command}`. A segment = consecutive capacities with the same kernels and no step above 25 %. "
              f"Every capacity is in moe_real_bmm_capacity.csv.\n")
    md.append("Capacity = max_p M_p for Dyn-Pad and N for Static-Pad, so their latency in sections 3-4 and 6 is a step "
              "function of that number, not of the rows actually routed.\n")
    for name in a.models.split(","):
        repo, layer = real.MODELS[name]
        with open(real.fetch(repo, "config.json")) as f:
            cfg = json.load(f)
        with open(real.fetch(repo, "model.safetensors.index.json")) as f:
            keys = set(json.load(f)["weight_map"])
        s = real.read_spec(name, repo, layer, cfg, keys)
        g = torch.Generator().manual_seed(0)
        wg = torch.randn(s.E, s.d, s.dff, generator=g).cuda()
        wd = torch.randn(s.E, s.dff, s.d, generator=g).cuda()
        print(f"\n== {name}: E = {s.E}, d_model = {s.d}, d_ff = {s.dff} (from {repo} config.json)")
        print(f"{'cap':>4} {'gate/up ms':>11} {'down ms':>9}  kernel gate/up | kernel down")
        mine = []
        for cap in range(1, a.max_cap + 1):
            x = torch.randn(s.E, cap, s.d, generator=g).cuda()
            h = torch.randn(s.E, cap, s.dff, generator=g).cuda()
            f1, f2 = (lambda: torch.bmm(x, wg)), (lambda: torch.bmm(h, wd))
            r = {"model": name, "E": s.E, "d_model": s.d, "d_ff": s.dff, "capacity": cap,
                 "gate_up_ms": timed(f1, a.iters, a.warmup), "down_ms": timed(f2, a.iters, a.warmup),
                 "kernel_gate_up": gpu_kernels(f1), "kernel_down": gpu_kernels(f2)}
            r["three_gemms_ms"] = 2 * r["gate_up_ms"] + r["down_ms"]
            mine.append(r)
            print(f"{cap:4d} {r['gate_up_ms']:11.3f} {r['down_ms']:9.3f}  {r['kernel_gate_up']} | {r['kernel_down']}", flush=True)
            del x, h
        rows += mine
        del wg, wd
        torch.cuda.empty_cache()
        md.append(f"**{name}** (E = {s.E}, d_model = {s.d}, d_ff = {s.dff})\n")
        md.append("| capacity | kernel (gate/up) | kernel (down) | gate/up bmm ms | down bmm ms | gate + up + down ms |")
        md.append("|---|---|---|---|---|---|")
        for seg in segments(mine):
            def rng(k, seg=seg):
                lo, hi = min(r[k] for r in seg), max(r[k] for r in seg)
                return f"{lo:.2f}" if hi - lo < 0.005 else f"{lo:.2f}-{hi:.2f}"
            c = f"{seg[0]['capacity']}" if len(seg) == 1 else f"{seg[0]['capacity']}-{seg[-1]['capacity']}"
            md.append(f"| {c} | {seg[0]['kernel_gate_up']} | {seg[0]['kernel_down']} | {rng('gate_up_ms')} | {rng('down_ms')} | "
                      f"{rng('three_gemms_ms')} |")
        md.append("")
    os.makedirs(a.out, exist_ok=True)
    fields = ["model", "E", "d_model", "d_ff", "capacity", "gate_up_ms", "down_ms", "three_gemms_ms", "kernel_gate_up", "kernel_down"]
    with open(os.path.join(a.out, "moe_real_bmm_capacity.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    text = "\n".join(md)
    with open(os.path.join(a.out, "moe_real_bmm_capacity.md"), "w") as f:
        f.write(text + "\n")
    print("\n" + text)
    print(f"wrote {os.path.join(a.out, 'moe_real_bmm_capacity')}.csv, .md")
    print(f"# finished {time.strftime('%Y-%m-%d %H:%M:%S %z')}, elapsed {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
