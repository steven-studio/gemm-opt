#!/usr/bin/env python3
"""Compute-bound sizes: CP compact kernels vs the affine padded rewrite (B0) vs the oracle
fixed tile (B2).

  python3 bench_large.py RECORD.json OUTDIR [--shapes 2048x2048,2048x4096] [--experts 8,64]
                         [--workloads a,b] [--warmup 3] [--iters 10] [--rounds 6]
  python3 bench_tables.py OUTDIR/bench_large.json > OUTDIR/tables.md

No verified record exists at these sizes: the record's cost is ~2 kB per traced event
(events = E*N*K*sum_{m<=CAP} m; see reports/2026-11-20-r2), so N = K = 2048 needs tens of
GB even at CAP = 1. This script therefore takes everything except the shape from RECORD
(read_record: the update, the views, the group axis, the scope of M_p, the fold-order
permission) and overrides E, N, K through the generator's own API (make_buckets/generate),
writing a header that says the shape is NOT covered by the record. The kernels and the
dispatcher are the generator's, unchanged; the variants are produced with the generator's
own options (default thresholds, --fixed-block-m). Results are checked against a float64
reference before timing; they are performance evidence, not verification evidence.

Variants (per shape and E; CAP = the record's scope bound, 128):
  CP, compact (the generated kernels: only the M_p rows of each group are computed)
    multi (16,64 thresholds: BLOCK_M 16/64/128), fixed128/64/32/16 (--fixed-block-m),
    split3_128 (harness-composed control: fixed128's kernel once per multi bucket).
  B0, the affine rewrite (padded_baselines.py): gather into a zero-padded [E, CAP, K]
    buffer, dense batched GEMM, scatter-add, every stage counted:
    B0_bmm (torch.bmm), B0max_bmm (padded to max_p M_p instead of CAP: one host sync),
    B0_tri64 (dense Triton kernel, fixed64's tile), B0_same64 (fixed64's own kernel on the
    padded buffer).
  B2, the oracle fixed tile: per workload and metric the fastest of fixed16/32/64/128,
    chosen on the even rounds and reported on the odd rounds (held out); the in-sample
    minimum is kept too.
Workloads: the six of round 3, Zipf routing (s = 1.2, 2.0; E*32 tokens, capped at CAP),
80% empty groups (others 1..4 rows), every group one row.

Timing: per workload, all variants are checked against float64 first, then `--rounds`
rounds; each round runs every variant (the starting variant rotates) for `--iters` samples
of each metric: device_us (CUDA-event span of the device work; for CP the worklist is built
beforehand, for B0 the whole pipeline), e2e_us (host wall clock of one call + synchronize,
CP with its run-time guards), e2e_unchecked_us (CP with check_inputs=False; B0 has no
guards, same call). Reported: median over all samples, median of the round medians, every
raw sample. B0 also gets a stage breakdown (pad / gemm / scatter).
"""

import argparse
import dataclasses
import json
import os
import random
import statistics
import sys
import time

import torch
import triton

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import grouped_gemm_triton as gen  # noqa: E402
from bench_block_m import make_variants, prepared_launches  # noqa: E402
from padded_baselines import Padded  # noqa: E402

OVERRIDE = ("\n# SHAPE OVERRIDE (bench_large.py): E = {E}, N = {N}, K = {K} replace the record's "
            "E = {e0}, N = {n0}, K = {k0}.\n# This shape is NOT covered by the record: performance "
            "only. Everything else is the record's.")


def emitter(record, E, N, K):
    with open(record) as f:
        g0 = gen.read_record(json.load(f))

    def emit(path, extra):
        g = dataclasses.replace(g0, groups=E, n=N, k=K, buckets=[])
        fixed = None
        if extra[:1] == ["--fixed-block-m"]:
            fixed = int(extra[1])
        g.buckets = gen.make_buckets(g, [16, 64], fixed)
        mode = OVERRIDE.format(E=E, N=N, K=K, e0=g0.groups, n0=g0.n, k0=g0.k)
        if fixed:
            mode += f"\n# Fixed BLOCK_M = {fixed} (--fixed-block-m)."
        with open(path, "w") as f:
            f.write(gen.generate(g, mode))
        return 0
    return emit, g0


def zipf_rows(E, hi, s, mean, rnd):
    """E * mean tokens routed to experts with P(rank r) ~ r^-s (ranks shuffled over the
    experts), each expert capped at hi (the capacity: tokens past it are dropped, as in
    capacity-factor MoE routing)."""
    rank = list(range(E))
    rnd.shuffle(rank)
    weight = [(rank[p] + 1) ** -s for p in range(E)]
    rows = [0] * E
    for p in rnd.choices(range(E), weights=weight, k=E * mean):
        rows[p] += 1
    return [min(m, hi) for m in rows]


def workloads(E, hi, seed=7):
    rnd = random.Random(seed)
    small = [rnd.randint(1, 16) for _ in range(E)]
    mixed = [rnd.randint(1, hi) for _ in range(E)]
    skew = [hi if p % 4 == 0 else rnd.randint(1, 16) for p in range(E)]
    mid = [rnd.randint(17, 64) for _ in range(E)]
    edges = [(16, 17, 64, 65)[p % 4] for p in range(E)]
    zipf12 = zipf_rows(E, hi, 1.2, 32, rnd)
    zipf20 = zipf_rows(E, hi, 2.0, 32, rnd)
    sparse = [0 if rnd.random() < 0.8 else rnd.randint(1, 4) for _ in range(E)]
    if not any(sparse):
        sparse[0] = 1
    return {"small_1_16": small, "mid_17_64": mid, "mixed_1_128": mixed,
            "skew_3small_1max": skew, "edges_16_17_64_65": edges, "all_max": [hi] * E,
            "zipf_s1.2": zipf12, "zipf_s2.0": zipf20, "sparse_80pct_empty": sparse,
            "decode_all_1": [1] * E}


def inputs(E, N, K, rows, seed):
    g = torch.Generator().manual_seed(seed)
    T = max(1, sum(rows))
    x = (torch.randn(T, K, generator=g) / K ** 0.5).cuda()
    w = torch.randn(E, K, N, generator=g).cuda()
    ids = torch.randint(0, T, (T,), generator=g, dtype=torch.int32).cuda()
    offs, cur = [], 0
    for m in rows:
        offs.append(cur)
        cur += m
    c0 = torch.randn(T, N, generator=g).cuda()
    return (x, w, c0, ids, torch.tensor(offs, dtype=torch.int32).cuda(),
            torch.tensor(rows, dtype=torch.int32).cuda())


def reference(x, w, c0, ids, offs, rows):
    ref = c0.double().clone()
    for p, (o, m) in enumerate(zip(offs.tolist(), rows.tolist())):
        if m:
            ref[o:o + m] += x[ids[o:o + m].long()].double() @ w[p].double()
    return ref


FIXED = (128, 64, 32, 16)
METRICS = ("device_us", "e2e_us", "e2e_unchecked_us")


def stats(xs):
    s = sorted(xs)
    q = lambda f: s[min(len(s) - 1, int(f * len(s)))]
    return {"median": statistics.median(s), "p10": q(0.1), "p90": q(0.9), "min": s[0], "n": len(s)}


class Runner:
    """One variant on one workload: a device-only callable (CUDA-event span) and the
    end-to-end call, with guards and without (B0 has no guards: both are the same call)."""

    def __init__(self, name, impl, base, cp):
        x, w, c0, ids, offs, rows = base
        self.name, self.cp = name, cp
        self.c = c0.clone()
        args = (x, w, self.c, ids, offs, rows)
        if cp:
            self.device, self.info = prepared_launches(impl, *args)
            self.e2e = lambda: impl.grouped_gemm(*args)
            self.e2e_unchecked = lambda: impl.grouped_gemm(*args, check_inputs=False)
        else:
            self.device = lambda: impl.grouped_gemm(*args)
            self.info = None
            self.e2e = self.e2e_unchecked = self.device
        self.samples = {m: [] for m in METRICS}   # per round: list of samples

    def time(self, metric, iters):
        out = []
        if metric == "device_us":
            for _ in range(iters):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                self.device()
                e.record()
                e.synchronize()
                out.append(s.elapsed_time(e) * 1e3)
        else:
            f = self.e2e if metric == "e2e_us" else self.e2e_unchecked
            for _ in range(iters):
                t0 = time.perf_counter()
                f()
                torch.cuda.synchronize()
                out.append((time.perf_counter() - t0) * 1e6)
        self.samples[metric].append(out)


def check(impl, base, ref, atol=1e-4, rtol=1e-4):
    x, w, c0, ids, offs, rows = base
    c = c0.clone()
    impl.grouped_gemm(x, w, c, ids, offs, rows)
    torch.cuda.synchronize()
    return (c.double() - ref).abs().max().item(), torch.allclose(c.double(), ref, atol=atol, rtol=rtol)


def breakdown(b0, base, iters):
    """B0's stages, CUDA-event spans: pad (index build, zero fill, gather), dense GEMM,
    scatter-add."""
    x, w, c0, ids, offs, rows = base
    c = c0.clone()
    t = {"pad": [], "gemm": [], "scatter": []}
    for _ in range(iters):
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        ev[0].record()
        xp, cap, pos, dst = b0.pad(x, ids, offs, rows)
        ev[1].record()
        yp = b0.gemm(xp, cap, w)
        ev[2].record()
        b0.scatter(c, yp, pos, dst)
        ev[3].record()
        ev[3].synchronize()
        for k, (a, b) in zip(t, zip(ev, ev[1:])):
            t[k].append(a.elapsed_time(b) * 1e3)
    return {k: statistics.median(v) for k, v in t.items()}


def oracle(results, metric):
    """B2: the fastest single fixed tile per workload, chosen on the even rounds, reported
    on the odd rounds (held out); and the in-sample minimum over all rounds."""
    cand = {f"fixed{b}": results[f"fixed{b}"] for b in FIXED}
    half = lambda r, par: [x for i, rnd in enumerate(r["rounds"][metric]) if i % 2 == par for x in rnd]
    pick = min(cand, key=lambda k: statistics.median(half(cand[k], 0)))
    best = min(cand, key=lambda k: cand[k][metric]["median"])
    return {"chosen_on_even_rounds": pick, "heldout_median": statistics.median(half(cand[pick], 1)),
            "heldout_medians": {k: statistics.median(half(v, 1)) for k, v in cand.items()},
            "insample_best": best, "insample_median": cand[best][metric]["median"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record")
    ap.add_argument("outdir")
    ap.add_argument("--shapes", default="2048x2048,2048x4096", help="NxK,...")
    ap.add_argument("--experts", default="8,64")
    ap.add_argument("--workloads", default="", help="names, comma-separated (default: all)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=10, help="samples per variant per round per metric")
    ap.add_argument("--rounds", type=int, default=6, help="interleaved rounds (even: oracle pick, odd: held out)")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    os.makedirs(a.outdir, exist_ok=True)
    out = {"record": os.path.abspath(a.record), "gpu": torch.cuda.get_device_name(),
           "torch": torch.__version__, "triton": triton.__version__, "warmup": a.warmup,
           "iters": a.iters, "rounds": a.rounds, "metrics": METRICS,
           "note": "shape overridden: not covered by the record", "configs": []}
    for shape in a.shapes.split(","):
        N, K = map(int, shape.split("x"))
        for E in map(int, a.experts.split(",")):
            tag = f"e{E}_n{N}_k{K}"
            d = os.path.join(a.outdir, tag)
            os.makedirs(d, exist_ok=True)
            emit, g0 = emitter(a.record, E, N, K)
            cp = make_variants(a.record, d, emit, fixed=FIXED)
            hi = cp["multi"].M_SCOPE[1]
            b0 = {"B0_bmm": Padded(E, N, K, hi, "bmm"),
                  "B0max_bmm": Padded(E, N, K, hi, "bmm", pad_to_max=True),
                  "B0_tri64": Padded(E, N, K, hi, "tri", tile=cp["fixed64"]),
                  "B0_same64": Padded(E, N, K, hi, "same", tile=cp["fixed64"])}
            impls = {**{k: (m, True) for k, m in cp.items()}, **{k: (v, False) for k, v in b0.items()}}
            cfg = {"E": E, "N": N, "K": K, "scope": [g0.m_scope[0], hi], "cap": hi,
                   "variants": {k: {"buckets": m.BUCKETS, "harness_composed": k.startswith("split")}
                                for k, m in cp.items()},
                   "baselines": {k: {"dense": v.dense, "cap": "max_p M_p" if v.pad_to_max else hi,
                                     "tile": (v.bm, v.bn, v.bk, v.warps) if v.dense != "bmm" else None}
                                 for k, v in b0.items()},
                   "workloads": []}
            wls = workloads(E, hi)
            if a.workloads:
                wls = {k: v for k, v in wls.items() if k in a.workloads.split(",")}
            for wname, rows in wls.items():
                base = inputs(E, N, K, rows, seed=1234)
                ref = reference(*base)
                useful = sum(rows)
                wl = {"workload": wname, "rows": rows, "useful_rows": useful,
                      "padded_rows": E * hi, "pad_factor": E * hi / max(1, useful),
                      "useful_gflop": 2.0 * useful * N * K / 1e9, "results": {}}
                runners = []
                for vname, (impl, is_cp) in impls.items():
                    err, ok = check(impl, base, ref)
                    r = Runner(vname, impl, base, is_cp)
                    for _ in range(a.warmup):
                        r.device(); r.e2e(); r.e2e_unchecked()
                    torch.cuda.synchronize()
                    wl["results"][vname] = {"max_abs_err": err, "allclose": ok}
                    runners.append(r)
                for rnd in range(a.rounds):           # interleaved: each round, every variant
                    k = rnd % len(runners)
                    for r in runners[k:] + runners[:k]:
                        for m in METRICS:
                            r.time(m, a.iters)
                for r in runners:
                    res = wl["results"][r.name]
                    res["rounds"] = r.samples
                    for m in METRICS:
                        allv = [x for rnd in r.samples[m] for x in rnd]
                        res[m] = stats(allv)
                        res[m]["median_of_round_medians"] = statistics.median(statistics.median(x) for x in r.samples[m])
                    if r.cp:
                        res["launches"] = [{k2: v2 for k2, v2 in l.items() if k2 != "work"} for l in r.info]
                        res["work_items"] = sum(l["items"] for l in r.info)
                    else:
                        res["breakdown_us"] = breakdown(impls[r.name][0], base, max(5, a.iters))
                    del r.c
                wl["B2_oracle_fixed"] = {m: oracle(wl["results"], m) for m in METRICS}
                cfg["workloads"].append(wl)
                res = wl["results"]
                o = wl["B2_oracle_fixed"]["e2e_unchecked_us"]
                print(f"{tag} {wname:18s} pad={wl['pad_factor']:.1f}x ok={all(v['allclose'] for v in res.values())} "
                      + " ".join(f"{v}={res[v]['e2e_unchecked_us']['median']:.0f}"
                                 for v in ("multi", "fixed64", "B0_bmm", "B0max_bmm", "B0_tri64", "B0_same64"))
                      + f" B2={o['chosen_on_even_rounds']}:{o['heldout_median']:.0f}us (e2e_unchecked, us)", flush=True)
                del base, ref, runners
                torch.cuda.empty_cache()
            out["configs"].append(cfg)
            del cp, b0, impls
            torch.cuda.empty_cache()
    path = os.path.join(a.outdir, "bench_large.json")
    with open(path, "w") as f:
        json.dump(out, f)
    print("raw:", path)
    ok = all(v["allclose"] for c in out["configs"] for wl in c["workloads"] for v in wl["results"].values())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
