#!/usr/bin/env python3
"""White-box walk through the CP path of the MoE layer benchmark (Table 6), on a case small
enough to read, and the same instrumentation on the real benchmark cases.

  .venv-moe/bin/python scripts/whitebox_demo.py                       # toy: E=4, 8 tokens, top-2
  .venv-moe/bin/python scripts/whitebox_demo.py --dump-ir DIR         # + write ttir/ttgir/llir/ptx
  .venv-moe/bin/python scripts/whitebox_demo.py --real qwen --tokens 128,512 [--routing wikitext]
                                                [--impls ours_nosync,B_dynamic]

It runs the classes of tools/grouped-gemm-triton/bench/bench_moe_real.py unchanged (the
benchmarked code), and prints, step by step:

  (a) what the CP record states (the output of generalized-gemm-nest-report that the Triton
      generator reads) and the two CSR index layers the dispatch derives from the routing;
  (b) the lowering: the source nest, the generated kernels and their launch configuration
      (buckets, work items, grids), and the IR Triton compiled for them;
  (c) where the time goes: GPU time per kernel from torch.profiler, grouped into
      compute / memory & gather-scatter / launch & sync, against the unprofiled CUDA-event
      total of the benchmark's own timer.

Toy case. E, N, K of the gate/up GEMM are the record's own (E = 4, N = 8, K = 4: this one
kernel is the verified shape); d_model = K = 4, d_ff = N = 8; the down GEMM (N = 4, K = 8) is
a shape override like every benchmark shape. Routing is chosen uneven on purpose:
row counts M_p = [8, 5, 3, 0].

Nothing here is a stub: every number printed is computed or measured in this run.
"""

import argparse
import collections
import json
import os
import statistics
import subprocess
import sys
import types

import torch
import torch.nn.functional as F
import triton
from torch.profiler import ProfilerActivity, profile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "tools", "grouped-gemm-triton", "bench")
sys.path.insert(0, os.path.dirname(BENCH))
sys.path.insert(0, BENCH)
import bench_moe_real as real  # noqa: E402
import grouped_gemm_triton as gen  # noqa: E402

DEV = "cuda"
RECORD = os.path.join(os.path.dirname(BENCH), "test", "moe_grouped.record.json")
MLIR = os.path.join(os.path.dirname(BENCH), "test", "moe_grouped.mlir")

# Kernel classes for (c), by the kernel's name. Everything that is not a GEMM, not
# elementwise arithmetic of the layer, falls in "memory".
GEMM = ("grouped_gemm", "sgemm", "gemmSN", "gemvx", "gemmk", "gemm_")
ARITH = ("silu", "sigmoid", "MulFunctor", "softmax", "SoftMax", "addcmul", "AddFunctor", "AUnaryFunctor",
         "BUnaryFunctor", "DivFunctor")


def classify(name):
    if any(s in name for s in GEMM):
        return "compute: GEMM"
    if "combine_csr" in name:
        return "memory: combine (gather + weighted sum)"
    if "Memcpy DtoH" in name:
        return "sync: device-to-host readback"
    if "Memcpy" in name or "Memset" in name:
        return "memory: memcpy / memset"
    if any(s in name for s in ARITH):
        return "compute: elementwise (act, gate, weights)"
    return "memory: gather / scatter / sort / index"


def short(name, n=74):
    name = name.replace("std::enable_if<true, void>::type ", "").replace("void ", "").replace("at::native::", "")
    name = name.replace("(anonymous namespace)::", "")
    return name if len(name) <= n else name[:n - 3] + "..."


def head(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


# ---------------------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------------------

class ToyLayer:
    """A layer with the interface of bench_moe_real.Layer and the record's own small shape.
    The router is the same computation (softmax over all experts, top-k, no renormalisation);
    its weight and bias are built so that the routing is uneven and readable."""

    def __init__(self, E, d, dff, topk):
        self.E, self.d, self.dff, self.topk = E, d, dff, topk
        self.s = types.SimpleNamespace(norm_topk=False, shared_gate=False, name="toy")
        g = torch.Generator().manual_seed(2026)
        self.wg = (torch.randn(E, d, dff, generator=g) / d ** 0.5).to(DEV)
        self.wu = (torch.randn(E, d, dff, generator=g) / d ** 0.5).to(DEV)
        self.wd = (torch.randn(E, dff, d, generator=g) / dff ** 0.5).to(DEV)
        self.sg = (torch.randn(d, dff, generator=g) / d ** 0.5).to(DEV)
        self.su = (torch.randn(d, dff, generator=g) / d ** 0.5).to(DEV)
        self.sd = (torch.randn(dff, d, generator=g) / dff ** 0.5).to(DEV)
        self.sgate = None
        # logit_e = 4 x[t, e] + bias_e. With toy_input(): expert 0 is always picked, expert 3
        # never, and the other pick is whichever of x[t, 1], x[t, 2] is larger.
        self.wr = (4.0 * torch.eye(d, E)).to(DEV)
        self.bias = torch.tensor([2.0, 0.0, 0.0, -30.0], device=DEV)

    def logits(self, x):
        return torch.addmm(self.bias, x, self.wr)

    router = real.Layer.router
    act = staticmethod(real.Layer.act)
    shared = real.Layer.shared


def toy_input(d):
    x = torch.randn(8, d, generator=torch.Generator().manual_seed(7))
    x[:, 0] = torch.linspace(0.2, 0.9, 8)
    x[:, 1] = torch.tensor([1.0, 0.9, 0.8, 0.7, 0.6, -0.5, -0.6, -0.7])   # 5 tokens prefer expert 1,
    x[:, 2] = torch.tensor([-1.0, -0.9, -0.8, -0.7, -0.6, 0.5, 0.6, 0.7])  # 3 tokens expert 2.
    return x.to(DEV)


def real_case(model, n_max, zipf=1.2):
    """The real block and the real hidden states, built with bench_moe_real's functions
    (the tokenisation lines repeat its main())."""
    import pyarrow.parquet as pq
    from safetensors import safe_open
    from tokenizers import Tokenizer
    repo, layer = real.MODELS[model]
    with open(real.fetch(repo, "config.json")) as f:
        cfg = json.load(f)
    with open(real.fetch(repo, "model.safetensors.index.json")) as f:
        wmap = json.load(f)["weight_map"]
    need = sorted(k for k in wmap if k == "model.embed_tokens.weight" or
                  (k.startswith("model.layers.") and int(k.split(".")[2]) <= layer))
    spec = real.read_spec(model, repo, layer, cfg, set(wmap))
    T = safe_open(real.fetch(repo, wmap[need[0]]), framework="pt")
    text = "\n\n".join(pq.read_table(real.fetch(*real.WIKITEXT, kind="dataset")).column("text").to_pylist())
    tok = Tokenizer.from_file(real.fetch(repo, "tokenizer.json"))
    with open(real.fetch(repo, "tokenizer_config.json")) as f:
        tcfg = json.load(f)
    ids = tok.encode(text[:16 * n_max]).ids
    if tcfg.get("add_bos_token"):
        b = tcfg["bos_token"]
        ids = [tok.token_to_id(b["content"] if isinstance(b, dict) else b)] + ids
    x_real, _ = real.hidden_states(spec, cfg, T, need, torch.tensor(ids[:n_max]))
    return spec, real.Layer(spec, T, seed=2026, zipf_s=zipf), x_real


# ---------------------------------------------------------------------------------------
# (a) record and CSR
# ---------------------------------------------------------------------------------------

def show_record():
    with open(RECORD) as f:
        rec = json.load(f)
    n = rec[0]["nests"][0]
    g = n["gemm"]
    acc = g["accumulation"]
    print(f"record   {os.path.relpath(RECORD, ROOT)}  (schema {rec[0]['schema']}; written by generalized-gemm-nest-report,")
    print("         see tools/grouped-gemm-triton/test/make_records.sh for the command)")
    print(f"nest     function {n['function']}, nest {n['nest']} at {n['location']}, status {n['status']}")
    print(f"update   {acc['statement']}   element {acc['element']}, reduction {acc['reduction']}, multiply {acc['multiply']}, fold {acc['fold']}")
    print("axes     " + ", ".join(f"{a} = level {l[0]}" for a, l in sorted(g["axes"].items())))
    for lv in g["levels"]:
        print(f"  level {lv['level']}: axis {lv['axis']}, [{lv['lower']}, {lv['upper']}), extent {lv['extent']}")
    ga = g["group_axis"]
    print(f"group axis   {ga['axis']} (level {ga['level']}), extent {ga['extent']}: the experts")
    for pe in g["parametric_extents"]:
        print("parametric extent   " + json.dumps({k: v for k, v in pe.items() if not isinstance(v, (dict, list))}))
    print("scope    " + ", ".join(f"argument {s['argument']} in [{s['lower']}, {s['upper']}]" for s in n["scope"]))
    for name, v in g["views"].items():
        print(f"view {name}: [" + ", ".join(d.get("form", "?") for d in v["dimensions"]) + "]")
    for t, d in g["tiers"].items():
        if isinstance(d, dict):
            print(f"tier {t}: " + ", ".join(f"{k} {v.get('status')}" for k, v in d.items() if isinstance(v, dict)))
        else:
            print(f"tier {t}: {str(d)[:150]}")
    ra = n["reassociation"]
    print(f"fold order   reassociation permitted = {ra['permitted']} (basis: {ra['basis']}); "
          f"float reorder fact: {g['reorder'].get('float', {}).get('status')}")
    print("separation   " + "; ".join(f"{s['name']}: {s['basis']}" + (" (used)" if s["used"] else "") for s in n["separation"]))
    print(f"binding  sha256 {n['binding']['sha256']} (index width {n['binding']['index_width']})")
    g0 = gen.read_record(rec)
    print(f"generator's reading (grouped_gemm_triton.read_record): E = {g0.groups}, N = {g0.n}, K = {g0.k}, "
          f"M symbol {g0.m_symbol!r} = argument {g0.m_argument}, scope {g0.m_scope}; reorder: {g0.reorder}")
    return g0


def show_csr(layer, x, nosync, verbose=True):
    topi, gate = layer.router(x)
    flat, perm, tok, counts = real.sort_by_expert(topi, layer.E, layer.topk)
    ar, ids, offs, rows, src, lists, hg, hu, a, y = nosync.prepare(x, topi)
    N, R = x.shape[0], perm.numel()
    cap = int(counts.max())
    if verbose:
        print(f"routing  idx[t, j] (expert of token t, slot j), {N} tokens x top-{layer.topk}:")
        for t in range(N):
            print(f"    token {t}: experts {topi[t].tolist()}  gate {[round(v, 4) for v in gate[t].tolist()]}")
        print("\nlayer 1 (expert -> rows), what the grouped GEMMs index with:")
        print(f"    group_rows    M_p   = {rows.tolist()}      (rows of each expert; sum = {R} = N * top_k)")
        print(f"    group_offsets       = {offs.tolist()}      (exclusive prefix sum: CSR row pointer)")
        print(f"    sorted_token_ids    = {ids.tolist()}")
        for p in range(layer.E):
            o, m = int(offs[p]), int(rows[p])
            print(f"      expert {p}: compact rows [{o}, {o + m}) <- tokens {ids[o:o + m].tolist()}")
        print("layer 2 (token -> rows), what the combine reads:")
        print(f"    src[t * top_k + j]  = {src.tolist()}")
        for t in range(N):
            print(f"      token {t}: out[{t}] = " + " + ".join(
                f"g[{t},{j}] * y[{int(src[t * layer.topk + j])}]" for j in range(layer.topk)))
    else:
        c = counts.tolist()
        print(f"routing  {N} tokens x top-{layer.topk} = {R} rows; M_p min {min(c)} / median {statistics.median(c):g} / max {max(c)}, "
              f"empty experts {c.count(0)}")
    print(f"\nrows computed   CP compact {R}   |   Dyn-Pad E * max M_p = {layer.E} * {cap} = {layer.E * cap} "
          f"({layer.E * cap / R:.2f}x)   |   Static-Pad E * N = {layer.E * N} ({layer.E * N / R:.2f}x)   |   "
          f"Loop (no-sync) E * N = {layer.E * N}")
    slots, per = 0, []
    for i, (name, lo, hi, bm, *_rest) in enumerate(nosync.k1.BUCKETS):
        ms = [m for m in counts.tolist() if m >= lo and (m <= hi or i == len(nosync.k1.BUCKETS) - 1)]
        sl = sum(-(-m // bm) * bm for m in ms)
        slots += sl
        per.append(f"{name}: {len(ms)} groups, {sum(ms)} rows -> {sl} slots")
    print(f"CP row slots    a program computes a whole BLOCK_M x BLOCK_N tile (rows past M_p are loaded as 0 and still go through\n"
          f"                the dot), so the GEMM work is sum_p ceil(M_p / BLOCK_M) * BLOCK_M = {slots} row slots ({slots / R:.2f}x the rows): " +
          "; ".join(per))
    show_csr.last = {"R": R, "slots": slots, "dyn_rows": layer.E * cap}
    lo, hi = nosync.k1.M_SCOPE
    print(f"scope check     every M_p within the record's scope [{lo}, {hi}]: {bool((rows >= lo).all() and (rows <= hi).all())}"
          f"{'' if int(rows.max()) <= hi else '  (larger groups run as chunks of the last bucket)'}")
    return topi, counts, lists, offs, rows


# ---------------------------------------------------------------------------------------
# (b) lowering
# ---------------------------------------------------------------------------------------

def show_lowering(layer, nosync, counts, lists, n_tokens, dump, verbose=True):
    with open(RECORD) as f:
        g0 = gen.read_record(json.load(f))
    if verbose:
        print(f"source nest ({os.path.relpath(MLIR, ROOT)}):")
        with open(MLIR) as f:
            for line in f.read().split("\n"):
                if line.strip() and not line.startswith("//"):
                    print("    " + line)
    for tag, mod, what in (("gate_proj / up_proj", nosync.k1, "x @ Wg, x @ Wu"), ("down_proj", nosync.k2, "a @ Wd")):
        print(f"\ngenerated module for {tag} ({what}): {os.path.relpath(mod.__file__, ROOT)}")
        with open(mod.__file__) as f:
            for line in f.read().split("\n")[:9]:
                print("    " + line)
        same = (mod.E, mod.N, mod.K) == (g0.groups, g0.n, g0.k)
        print(f"    E = {mod.E}, N = {mod.N}, K = {mod.K}, M_SCOPE = {mod.M_SCOPE}   -> " +
              ("this IS the record's shape: the header's 'SHAPE OVERRIDE / NOT covered' lines are the generic text of\n"
               "       bench_moe_real.generate_kernels and do not apply to this module" if same else
               "a shape override: not covered by the record (performance evidence only)"))
    print("\nkernel launch configuration (one launch per bucket and per GEMM; grid = items x ceil(N / BLOCK_N)):")
    print(f"  {'bucket':9s} {'M_p range':>10s} {'BLOCK_M':>7s} {'BLOCK_N':>7s} {'BLOCK_K':>7s} {'warps':>5s} | "
          f"{'items launched':>14s} {'alive':>5s} {'parked':>6s} | grid gate/up, grid down")
    plan = nosync.plan(n_tokens)
    total_alive = 0
    for (name, lo, hi, bm, bn, bk, warps), pl, wl in zip(nosync.k1.BUCKETS, plan, lists):
        if wl is None:
            print(f"  {name:9s} {f'[{lo}, {hi}]':>10s} {bm:7d} {bn:7d} {bk:7d} {warps:5d} | not launched: no M_p of this bucket "
                  f"is possible with {n_tokens} tokens")
            continue
        wg, wr = wl
        alive = int((wr != real.PARKED).sum())
        total_alive += alive
        g1 = (wg.numel(), triton.cdiv(nosync.k1.N, bn))
        g2 = (wg.numel(), triton.cdiv(nosync.k2.N, nosync.k2.BUCKETS[0][4]))
        print(f"  {name:9s} {f'[{lo}, {hi}]':>10s} {bm:7d} {bn:7d} {bk:7d} {warps:5d} | {wg.numel():14d} {alive:5d} "
              f"{wg.numel() - alive:6d} | {g1}, {g2}")
        if verbose:
            print(f"      work items (expert p, first row): " +
                  ", ".join(f"({int(p)}, {'parked' if int(r) == real.PARKED else int(r)})" for p, r in zip(wg, wr)))
    print(f"  fixed-length worklists: the launch length depends on N and top_k only (no readback); a parked item's first "
          f"row is {real.PARKED} >= M_p,\n  so its program returns before any load. Alive items in total: {total_alive}.")
    if verbose:
        host = nosync.k1.build_worklist(counts.to(torch.int32))
        print(f"  for comparison, the generator's own host dispatcher (build_worklist, needs the counts on the host): {host}")
    print("\ncompiled IR (Triton's cache for the kernels just launched):")
    print(f"  {'module':8s} {'kernel':10s} {'ttir':>6s} {'ttgir':>6s} {'llir':>6s} {'ptx':>6s}  lines;"
          f" in the ptx: fma.rn.f32 / ld.global / st.global")
    first = None
    for tag, mod in (("gate/up", nosync.k1), ("down", nosync.k2)):
        for name in mod.KERNELS:
            for dev_cache in mod.KERNELS[name].device_caches.values():
                for ck in dev_cache[0].values():
                    asm = ck.asm
                    ptx = asm["ptx"]
                    print(f"  {tag:8s} {name:10s} " + " ".join(f"{asm[k].count(chr(10)):6d}" for k in ("ttir", "ttgir", "llir", "ptx")) +
                          f"  {ptx.count('fma.rn.f32')} / {ptx.count('ld.global')} / {ptx.count('st.global')}"
                          f"   arch {ck.metadata.arch}, shared {ck.metadata.shared} B, warps {ck.metadata.num_warps}")
                    first = first or (tag, name, asm)
                    if dump:
                        os.makedirs(dump, exist_ok=True)
                        for k in ("ttir", "ttgir", "llir", "ptx"):
                            with open(os.path.join(dump, f"{tag.replace('/', '_')}_{name}_{ck.metadata.hash[:8]}.{k}"), "w") as f:
                                f.write(asm[k])
    if first and verbose:
        tag, name, asm = first
        ops = collections.Counter(line.split("=", 1)[1].split()[0].strip('"') for line in asm["ttgir"].split("\n")
                                  if "=" in line and line.split("=", 1)[1].split())
        print(f"\n  TTGIR op histogram of {tag} {name}: " + ", ".join(f"{k} x{v}" for k, v in ops.most_common(14)))
        print("  the dot (and the K loop, when it has more than one iteration) in its TTIR:")
        for line in asm["ttir"].split("\n"):
            if "tt.dot" in line or "scf.for" in line:
                print("      " + line.strip()[:170])
    if dump:
        print(f"  IR written to {dump}")


# ---------------------------------------------------------------------------------------
# (c) time
# ---------------------------------------------------------------------------------------

def event_timing(impl, x, n=40, warm=5):
    for _ in range(warm):
        real.run_once(impl, x)
    tot, wall, st = [], [], []
    for _ in range(n):
        _, s, t, w = real.run_once(impl, x)
        tot.append(t)
        wall.append(w)
        st.append(s)
    return statistics.median(tot), statistics.median(wall), [statistics.median(v) for v in zip(*st)]


def gpu_profile(impl, x, reps=10):
    """Per GPU kernel: launches per run and GPU microseconds per run; host time inside the
    CUDA runtime calls."""
    for _ in range(3):
        impl.run(x, lambda: None)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        for _ in range(reps):
            impl.run(x, lambda: None)
            torch.cuda.synchronize()
    kern, host = collections.OrderedDict(), collections.Counter()
    hostn = collections.Counter()
    for ev in p.events():
        us = ev.time_range.elapsed_us()
        if ev.device_type.name == "CUDA":
            c = kern.setdefault(ev.name, [0, 0.0])
            c[0] += 1
            c[1] += us
        elif ev.name.startswith("cuda") and "Synchronize" not in ev.name:
            host[ev.name] += us
            hostn[ev.name] += 1
    return ({k: (v[0] / reps, v[1] / reps) for k, v in kern.items()},
            {k: (hostn[k] / reps, host[k] / reps) for k in host})


def show_time(impl, x, label, verbose=True):
    total, wall, stages = event_timing(impl, x)
    kern, host = gpu_profile(impl, x)
    cls = collections.OrderedDict()
    for name, (n, us) in kern.items():
        c = cls.setdefault(classify(name), [0.0, 0.0])
        c[0] += n
        c[1] += us
    busy = sum(us for _, us in kern.values())
    launches = sum(n for n, _ in kern.values())
    print(f"\n-- {label}: CUDA-event total {total:.3f} ms, host wall {wall:.3f} ms (unprofiled, median of 40; the benchmark's timer)")
    print("   stages ms: " + " | ".join(f"{s} {v:.3f}" for s, v in zip(real.STAGES, stages)))
    print(f"   {'class':46s} {'launches':>8s} {'GPU ms':>8s} {'% of total':>10s}")
    order = sorted(cls.items(), key=lambda kv: -kv[1][1])
    for c, (n, us) in order:
        print(f"   {c:46s} {n:8.1f} {us / 1e3:8.3f} {100 * us / 1e3 / total:9.1f}%")
    gap = total - busy / 1e3
    print(f"   {'launch & sync: GPU idle between kernels':46s} {'':8s} {gap:8.3f} {100 * gap / total:9.1f}%   "
          f"(= event total - sum of kernel time)")
    hl = sum(us for n, us in host.values())
    print(f"   {launches:.0f} GPU kernels / memcpys per run; host time inside the CUDA runtime calls {hl / 1e3:.3f} ms per run: " +
          ", ".join(f"{k} x{n:.0f} {us / 1e3:.3f} ms" for k, (n, us) in sorted(host.items(), key=lambda kv: -kv[1][1])[:4]))
    print("   kernels (per run):")
    rows = sorted(kern.items(), key=lambda kv: -kv[1][1])
    for name, (n, us) in rows[: (len(rows) if verbose else 12)]:
        print(f"     {us / 1e3:8.3f} ms  x{n:<5.1f} {classify(name).split(':')[0]:7s} {short(name)}")
    if not verbose and len(rows) > 12:
        print(f"     ... {len(rows) - 12} more kernels, {sum(us for _, (n, us) in rows[12:]) / 1e3:.3f} ms; among them:")
        for name, (n, us) in rows[12:]:
            if "grouped_gemm" in name:
                print(f"     {us / 1e3:8.3f} ms  x{n:<5.1f} compute {short(name)}")
    summary = collections.OrderedDict((k, 0.0) for k in ("compute", "memory", "sync"))
    for c, (n, us) in cls.items():
        summary[c.split(":")[0]] += us / 1e3
    summary["launch & sync (idle)"] = gap + summary.pop("sync")
    print("   => " + ", ".join(f"{k} {v:.3f} ms ({100 * v / total:.1f}%)" for k, v in summary.items()))
    return {"total": total, "stages": stages, "summary": summary, "kernels": kern, "launches": launches}


# ---------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", choices=sorted(real.MODELS), help="a real block instead of the toy case")
    ap.add_argument("--tokens", default="128,512")
    ap.add_argument("--routing", default="wikitext", choices=real.ROUTINGS)
    ap.add_argument("--impls", default="ours_nosync,B_dynamic")
    ap.add_argument("--dump-ir", help="directory to write the kernels' ttir / ttgir / llir / ptx to")
    ap.add_argument("--kernels", default=os.path.join(ROOT, "results", "whitebox_generated"))
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(a.kernels, exist_ok=True)
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"# whitebox_demo.py at commit {commit}; {torch.cuda.get_device_name()}, torch {torch.__version__}, "
          f"triton {triton.__version__}; allow_tf32 = False")
    print("# command: " + " ".join([os.path.relpath(sys.executable, os.getcwd())] + sys.argv))

    if a.real is None:
        head("(a) CP: what the record states, and the CSR index layers derived from the routing")
        g0 = show_record()
        E, d, dff = g0.groups, g0.k, g0.n
        layer = ToyLayer(E, d, dff, topk=2)
        x = toy_input(d)
        cases = [("toy", layer, x)]
        print(f"\ntoy layer: E = {E} experts, top-2, d_model = {d}, d_ff = {dff} (gate/up GEMM = the record's N = {g0.n}, K = {g0.k}); "
              f"8 tokens")
        tag = "toy"
    else:
        spec, layer, x_real = real_case(a.real, max(int(t) for t in a.tokens.split(",")))
        E, d, dff = spec.E, spec.d, spec.dff
        tag = a.real
        cases = []
        layer.set_routing(a.routing)
        for n in (int(t) for t in a.tokens.split(",")):
            xx = x_real[:n].to(DEV).contiguous() if a.routing == "wikitext" else \
                torch.randn(n, d, generator=torch.Generator().manual_seed(1000 + n)).to(DEV)
            cases.append((f"{a.real} {a.routing} N={n}", layer, xx))
    k_in = real.generate_kernels(RECORD, a.kernels, f"{tag}_gate_up_skip", E, dff, d)
    k_down = real.generate_kernels(RECORD, a.kernels, f"{tag}_down_skip", E, d, dff)
    impls = {"ours_nosync": real.OursNoSync(layer, k_in, k_down), "B_static": real.PaddedCublas(layer, True),
             "B_dynamic": real.PaddedCublas(layer, False), "A_nosync": real.LoopNoSync(layer)}
    nosync = impls["ours_nosync"]
    verbose = a.real is None
    for label, layer, x in cases:
        if not verbose:
            head(f"{label}: (a) routing and CSR")
        topi, counts, lists, offs, rows = show_csr(layer, x, nosync, verbose)
        ref = real.reference(layer, x)[0]
        out = {n: real.run_once(im, x)[0] for n, im in impls.items()}       # Also compiles the kernels.
        print("correctness     max abs error against the float64 reference: " +
              ", ".join(f"{real.LABEL[n]} {(o.double() - ref).abs().max().item():.2e}" for n, o in out.items()) +
              f"   (max |ref| {ref.abs().max().item():.3e}); CP guard flag {'SET' if bool(nosync.flag.item()) else 'clear'}")
        del out
        head(f"{label}: (b) lowering: source nest -> generated kernels -> launch configuration -> compiled IR")
        show_lowering(layer, nosync, counts, lists, x.shape[0], a.dump_ir, verbose)
        head(f"{label}: (c) time: compute / memory & gather-scatter / launch & sync")
        print("GPU time per kernel from torch.profiler (10 profiled runs, averaged); the total is the benchmark's own CUDA-event\n"
              "timer without the profiler. 'launch & sync' is what the GPU did not spend in any kernel: host-side launch\n"
              "overhead, allocation, and (Dyn-Pad) the readback it waits for.")
        res = {}
        for n in a.impls.split(","):
            res[n] = show_time(impls[n], x, real.LABEL[n], verbose)
        if len(res) > 1:
            print(f"\n   {'side by side (ms)':28s} " + " ".join(f"{real.LABEL[n]:>16s}" for n in res))
            for k in ("compute", "memory", "launch & sync (idle)"):
                print(f"   {k:28s} " + " ".join(f"{res[n]['summary'][k]:16.3f}" for n in res))
            print(f"   {'event total':28s} " + " ".join(f"{res[n]['total']:16.3f}" for n in res))
            print(f"   {'GPU kernels per run':28s} " + " ".join(f"{res[n]['launches']:16.0f}" for n in res))
        if "ours_nosync" in res and "B_dynamic" in res:
            # The routed GEMMs alone. CP: its grouped kernels. Dyn-Pad: its GEMM kernels minus the
            # GEMMs both runs share (router, shared expert), taken from the CP run.
            gk = lambda r: sum(us for k, (c, us) in r["kernels"].items() if classify(k) == "compute: GEMM") / 1e3   # noqa: E731
            cpg = sum(us for k, (c, us) in res["ours_nosync"]["kernels"].items() if "grouped_gemm" in k) / 1e3
            dyg = gk(res["B_dynamic"]) - (gk(res["ours_nosync"]) - cpg)
            w = show_csr.last
            fl = 3 * 2 * layer.d * layer.dff          # flops of one row through gate, up and down
            print(f"\n   routed GEMMs alone (GPU kernel time): CP {cpg:.3f} ms over {w['slots']} row slots for {w['R']} rows; "
                  f"Dyn-Pad {dyg:.3f} ms over {w['dyn_rows']} padded rows")
            print(f"   throughput over the rows each one computes: CP {w['slots'] * fl / cpg / 1e9:.2f} TFLOP/s, "
                  f"Dyn-Pad {w['dyn_rows'] * fl / dyg / 1e9:.2f} TFLOP/s;  useful rows per ms: CP {w['R'] / cpg:.0f}, "
                  f"Dyn-Pad {w['R'] / dyg:.0f}")
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
