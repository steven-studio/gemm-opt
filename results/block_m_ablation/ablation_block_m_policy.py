#!/usr/bin/env python3
"""BLOCK_M bucket-policy ablation on the Table 6 benchmark (independent of the backend).

  .venv-moe/bin/python results/block_m_ablation/ablation_block_m_policy.py --out DIR
        [any option of bench_moe_real.py: --models, --tokens, --rounds, --iters, --warmup]

Nothing in tools/grouped-gemm-triton is modified. This script imports bench_moe_real.py and
wraps its `bench_eager`, so the extra policies are timed in the SAME process, on the SAME
input, routing, weights and guard, interleaved round by round with the official CP
(policy A), Static-Pad, Dyn-Pad and Loop:

  A  {16, 64, 128}      the official instance of bench_moe_real.py (make_buckets(g, [16, 64]))
  B  {16, 32, 64, 128}  make_buckets(g, [16, 32, 64])
  C  {16, 32, 64}       buckets [1,16] [17,32] [33,128], the last with BLOCK_M = 64
                        (a group of more than 64 rows becomes ceil(M_p / 64) items)

The kernels of B and C come from the same generator (gen.generate, --skip-empty-items), the
dispatcher, the guard and the launch code are the unmodified OursNoSync. Only the bucket
list differs. BLOCK_N / BLOCK_K / num_warps follow the generator's own rule.

Per (cell, policy) it writes DIR/ablation.csv: the eight stage medians, the total with
p10/p90, the guard alone, float64 and CP-vs-Loop checks, the guard flag, and the static
facts of the routing under that policy (groups per bucket, items, row slots, utilization,
kernel launches, launched programs).
"""
import csv
import dataclasses
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BENCH = os.path.join(ROOT, "tools", "grouped-gemm-triton", "bench")
sys.path.insert(0, os.path.dirname(BENCH))
sys.path.insert(0, BENCH)

import torch  # noqa: E402
import bench_moe_real as bmr  # noqa: E402

gen = bmr.gen
POLICIES = ("A", "B", "C")
STATE = {"cache": {}, "rows": [], "out": None, "record": None, "kdir": None}


def policy_buckets(g, policy):
    if policy == "A":
        return gen.make_buckets(g, [16, 64], None)
    if policy == "B":
        return gen.make_buckets(g, [16, 32, 64], None)
    base = gen.make_buckets(g, [16, 32], None)          # [1,16] [17,32] [33,hi]
    assert [(b.lo, b.hi) for b in base] == [(1, 16), (17, 32), (33, g.m_scope[1])], base
    last = base[-1]
    base[-1] = gen.Bucket(last.name, last.lo, last.hi, 64, last.block_n, last.block_k, 4)
    return base


def kernels(policy, tag, groups, n, k):
    with open(STATE["record"]) as f:
        g0 = gen.read_record(json.load(f))
    g = dataclasses.replace(g0, groups=groups, n=n, k=k, buckets=[])
    g.buckets = policy_buckets(g, policy)
    mode = (f"\n# SHAPE OVERRIDE (ablation_block_m_policy.py, policy {policy}): E = {groups}, N = {n}, K = {k}."
            f"\n# NOT covered by the record: performance only.\n# --skip-empty-items.")
    path = os.path.join(STATE["kdir"], f"kernels_{policy}_{tag}.py")
    with open(path, "w") as f:
        f.write(gen.generate(g, mode, True))
    return bmr.load(path, f"k_{policy}_{tag}")


def variants(official):
    """Policy B and C instances for the layer of the official (policy A) instance."""
    l = official.l
    key = id(l)
    if key not in STATE["cache"]:
        STATE["cache"].clear()
        out = []
        for p in ("B", "C"):
            v = bmr.OursNoSync(l, kernels(p, f"{l.s.name}_gate_up", l.E, l.dff, l.d),
                               kernels(p, f"{l.s.name}_down", l.E, l.d, l.dff))
            v.name = f"ours_{p}"
            out.append(v)
        # The official instance must be policy A.
        assert [b[1:4] for b in official.k1.BUCKETS] == [(1, 16, 16), (17, 64, 64), (65, 128, 128)], official.k1.BUCKETS
        STATE["cache"][key] = out
    return STATE["cache"][key]


def static_facts(inst, counts, n_tokens):
    """What the routing costs under this instance's buckets, from the counts alone."""
    R = sum(counts)
    per, items, slots, launches, programs = [], 0, 0, 0, 0
    nb = len(inst.k1.BUCKETS)
    plans = inst.plan(n_tokens)
    for i, (name, lo, hi, bm, bn, _, _) in enumerate(inst.k1.BUCKETS):
        top = (1 << 40) if i == nb - 1 else hi
        ms = [m for m in counts if lo <= m <= top]
        it = sum(-(-m // bm) for m in ms)
        per.append({"bucket": f"{lo}-{hi if i < nb - 1 else 'inf'}", "block_m": bm, "groups": len(ms),
                    "rows": sum(ms), "items": it, "slots": it * bm,
                    "launch_len": 0 if plans[i] is None else plans[i][4]})
        items += it
        slots += it * bm
        if plans[i] is not None:
            launches += 1
            programs += plans[i][4]
    return {"rows": R, "items": items, "row_slots": slots, "utilization": R / slots if slots else 0.0,
            "bucket_launches_per_gemm": launches, "kernel_launches_3_gemms": 3 * launches,
            "worklist_len_per_gemm": programs, "per_bucket": per}


def med(v):
    return bmr.med(v)


_orig = bmr.bench_eager


def bench_eager(impls, x, ref, scale, a):
    official = impls[0]
    assert isinstance(official, bmr.OursNoSync) and official.name == "ours_nosync"
    extra = variants(official)
    l = official.l
    topi, _ = l.router(x)
    counts = torch.bincount(topi.reshape(-1), minlength=l.E).tolist()
    # Correctness before timing: each policy against the official CP output and float64.
    o_a = bmr.run_once(official, x)[0]
    pre = {}
    for v in [official] + extra:
        o = bmr.run_once(v, x)[0]
        pre[v.name] = {"vs_A": (o - o_a).abs().max().item(), "flag": bool(v.flag.item())}
        del o
    del o_a
    res = _orig(list(impls) + extra, x, ref, scale, a)
    n_guard = a.warmup + a.rounds * a.iters
    routing = l.routing if hasattr(l, "routing") else ""
    for pol, v in zip(POLICIES, [official] + extra):
        r = res[v.name]
        st = r["stage_ms"]
        guard_us = med([v.guard_only(x) for _ in range(n_guard)][a.warmup:])
        flag = pre[v.name]["flag"] or bool(v.flag.item())
        f = static_facts(v, counts, x.shape[0])
        dyn = res["B_dynamic"]
        row = {"model": l.s.name, "routing": STATE.get("routing", routing), "N": x.shape[0], "E": l.E, "top_k": l.topk,
               "max_M_p": max(counts), "empty": counts.count(0), "policy": pol,
               "block_ms": "/".join(str(b[3]) for b in v.k1.BUCKETS),
               "total_ms": r["total_ms"], "total_p10_ms": r["total_p10"], "total_p90_ms": r["total_p90"],
               "wall_ms": r["wall_ms"], "samples": r["samples"],
               "s1_router_ms": st[0], "s2_dispatch_guard_ms": st[1], "s3a_gate_ms": st[2], "s3b_up_ms": st[3],
               "s4_act_ms": st[4], "s5_down_ms": st[5], "s6_combine_ms": st[6], "s7_shared_ms": st[7],
               "gemm_ms": st[2] + st[3] + st[5], "guard_only_us": guard_us,
               "dynpad_total_ms": dyn["total_ms"], "dynpad_dispatch_ms": dyn["stage_ms"][1],
               "dynpad_gemm_ms": dyn["stage_ms"][2] + dyn["stage_ms"][3] + dyn["stage_ms"][5],
               "speedup_vs_dynpad": dyn["total_ms"] / r["total_ms"],
               "static_total_ms": res["B_static"]["total_ms"], "loop_total_ms": res["A_nosync"]["total_ms"],
               "max_abs_err_vs_f64": r["max_abs_err"], "rel_err_vs_f64": r["rel_err"], "pass_vs_f64": int(r["pass"]),
               "max_abs_diff_vs_policy_A": pre[v.name]["vs_A"], "guard_flag": int(flag),
               "rows": f["rows"], "items": f["items"], "row_slots": f["row_slots"],
               "utilization": f["utilization"], "kernel_launches_3_gemms": f["kernel_launches_3_gemms"],
               "worklist_len_per_gemm": f["worklist_len_per_gemm"],
               "per_bucket": json.dumps(f["per_bucket"], separators=(",", ":"))}
        STATE["rows"].append(row)
        print(f"   [ablation {l.s.name} N={x.shape[0]:4d}] {pol} {row['block_ms']:13s} total {row['total_ms']:7.3f} "
              f"(p10 {row['total_p10_ms']:.3f} p90 {row['total_p90_ms']:.3f}) dispatch {st[1]:.3f} gemm {row['gemm_ms']:.3f} "
              f"guard {guard_us:.0f}us | slots {f['row_slots']} util {f['utilization']:.3f} launches {f['kernel_launches_3_gemms']} "
              f"| vs Dyn-Pad {row['speedup_vs_dynpad']:.3f}x | f64 {'PASS' if r['pass'] else 'FAIL'} "
              f"dA {row['max_abs_diff_vs_policy_A']:.2e} flag {int(flag)}", flush=True)
    with open(os.path.join(STATE["out"], "ablation.csv"), "w", newline="") as fcsv:
        w = csv.DictWriter(fcsv, fieldnames=list(STATE["rows"][0].keys()))
        w.writeheader()
        w.writerows(STATE["rows"])
    for v in extra:
        res.pop(v.name)
    return res


_set_routing = bmr.Layer.set_routing


def set_routing(self, routing):
    STATE["routing"] = routing
    return _set_routing(self, routing)


def main():
    argv = sys.argv[1:]
    out = argv[argv.index("--out") + 1]
    name = argv[argv.index("--name") + 1] if "--name" in argv else "table6_policyA"
    if "--name" not in argv:
        sys.argv += ["--name", name]
    if "--graph-tokens" not in argv:
        sys.argv += ["--graph-tokens", "0"]            # eager only
    os.makedirs(out, exist_ok=True)
    STATE["out"] = out
    STATE["kdir"] = os.path.join(out, "ablation_generated")
    os.makedirs(STATE["kdir"], exist_ok=True)
    positional = [a for a in argv if a.endswith(".json")]
    STATE["record"] = positional[0] if positional else os.path.join(os.path.dirname(BENCH), "test", "moe_grouped.record.json")
    bmr.bench_eager = bench_eager
    bmr.Layer.set_routing = set_routing
    return bmr.main()


if __name__ == "__main__":
    sys.exit(main())
