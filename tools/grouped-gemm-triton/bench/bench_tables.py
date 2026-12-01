#!/usr/bin/env python3
"""bench_large.json -> markdown tables (B: CP vs B0 vs B2; C: same BLOCK_M = 64).

  python3 bench_tables.py bench_large.json [--metric e2e_unchecked_us]
"""

import argparse
import json

ORDER = ["decode_all_1", "sparse_80pct_empty", "small_1_16", "zipf_s2.0", "zipf_s1.2",
         "skew_3small_1max", "mid_17_64", "edges_16_17_64_65", "mixed_1_128", "all_max"]
LABEL = {"decode_all_1": "全 1 列", "sparse_80pct_empty": "80% 空組", "small_1_16": "U[1,16]",
         "zipf_s2.0": "Zipf 2.0", "zipf_s1.2": "Zipf 1.2", "skew_3small_1max": "偏斜 3小1滿",
         "mid_17_64": "U[17,64]", "edges_16_17_64_65": "邊界 16/17/64/65", "mixed_1_128": "均勻 U[1,128]",
         "all_max": "全滿 128"}


def med(wl, v, m):
    return wl["results"][v][m]["median"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("--metric", default="e2e_unchecked_us")
    a = ap.parse_args()
    d = json.load(open(a.json))
    m = a.metric
    P = print
    P(f"GPU {d['gpu']}, torch {d['torch']}, triton {d['triton']}; {d['rounds']} interleaved rounds x "
      f"{d['iters']} samples per metric; medians. Shapes not covered by the record (performance only).\n")
    for cfg in d["configs"]:
        wls = sorted(cfg["workloads"], key=lambda w: ORDER.index(w["workload"]))
        P(f"## E = {cfg['E']}, N = {cfg['N']}, K = {cfg['K']}, CAP = {cfg['cap']}\n")
        P(f"### B: {m} (us); speedup = baseline / CP\n")
        P("| workload | pad× | CP multi | CP fixed64 | B0_bmm | B0max_bmm | B2 oracle (held out) | "
          "B0_bmm/multi | B0max/multi | B2/multi | B2/fixed64 |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for wl in wls:
            o = wl["B2_oracle_fixed"][m]
            mu, f64 = med(wl, "multi", m), med(wl, "fixed64", m)
            b0, bx, b2 = med(wl, "B0_bmm", m), med(wl, "B0max_bmm", m), o["heldout_median"]
            P(f"| {LABEL[wl['workload']]} | {wl['pad_factor']:.1f} | {mu:.0f} | {f64:.0f} | {b0:.0f} | {bx:.0f} | "
              f"{o['chosen_on_even_rounds']} {b2:.0f} | {b0 / mu:.2f} | {bx / mu:.2f} | {b2 / mu:.2f} | {b2 / f64:.2f} |")
        P(f"\n### C: BLOCK_M = 64 everywhere, {m} and device_us (us)\n")
        P("tile pad× = E*CAP / sum_p ceil(M_p/64)*64: the rows B0 computes over the rows the compact "
          "BLOCK_M=64 kernel computes (its tiles are masked past M_p, and empty groups launch nothing).\n")
        P("| workload | pad× | tile pad× | compact fixed64 e2e | B0_tri64 e2e | B0_same64 e2e | B0_tri64/compact | "
          "compact dev | B0_tri64 dev | B0_tri64 pad / gemm / scatter | dev ratio | "
          "dense GEMM only / compact (tri64, same64) |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for wl in wls:
            c, t, s = med(wl, "fixed64", m), med(wl, "B0_tri64", m), med(wl, "B0_same64", m)
            cd, td = med(wl, "fixed64", "device_us"), med(wl, "B0_tri64", "device_us")
            br = wl["results"]["B0_tri64"]["breakdown_us"]
            bs = wl["results"]["B0_same64"]["breakdown_us"]
            tiles = sum(-(-r // 64) * 64 for r in wl["rows"])
            P(f"| {LABEL[wl['workload']]} | {wl['pad_factor']:.1f} | {cfg['E'] * cfg['cap'] / tiles:.2f} | {c:.0f} | {t:.0f} | {s:.0f} | {t / c:.2f} | "
              f"{cd:.0f} | {td:.0f} | {br['pad']:.0f} / {br['gemm']:.0f} / {br['scatter']:.0f} | {td / cd:.2f} | "
              f"{br['gemm'] / cd:.2f}, {bs['gemm'] / cd:.2f} |")
        P()
    bad = [(c["E"], c["K"], w["workload"], v) for c in d["configs"] for w in c["workloads"]
           for v, r in w["results"].items() if not r["allclose"]]
    P(f"allclose to float64: {'all' if not bad else bad}; max |err| "
      f"{max(r['max_abs_err'] for c in d['configs'] for w in c['workloads'] for r in w['results'].values()):.1e}")


if __name__ == "__main__":
    main()
