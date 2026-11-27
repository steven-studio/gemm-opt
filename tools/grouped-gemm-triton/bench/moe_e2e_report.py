#!/usr/bin/env python3
"""moe_e2e_breakdown.json (bench_moe_e2e.py) -> tables, CSVs, LaTeX and figures.

  python3 moe_e2e_report.py results/moe_e2e_breakdown.json results            # md + csv
  python3 moe_e2e_report.py results/moe_e2e_breakdown.json results --bundle results/mac_sync_bundle
"""

import argparse
import csv
import json
import os
import shutil

STAGES = ("router", "dispatch", "gemm1", "act", "gemm2", "combine")
LABEL = {"ours_nosync": "Ours (CP, no host sync)", "B_static": "B_static (pad to N)",
         "B_dynamic": "B_dynamic (pad to max M_p)", "A_nosync": "A_nosync (64-expert loop)",
         "ours": "Ours (generator dispatcher)", "ours_ng": "Ours (dispatcher, no guards)",
         "A_oracle_host_sync": "A_oracle_host_sync"}
GROUPS = ("Router", "Dispatch+Guard", "GEMM1+Act+GEMM2", "Combine")
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")     # Fixed order; validated (CVD) on white.


def grouped(c, name):
    """[router, dispatch + guard, gemm1 + act + gemm2, combine] in ms, and the guard ms.
    ours_nosync: the deferred guard is computed inside S2. ours: the guards run inside the
    dispatcher (S3, S5); their directly measured time is moved to Dispatch+Guard."""
    s = c["impl"][name]["stage_ms"]
    guard = 0.0
    if name == "ours":
        guard = min(c["guard"]["ours"]["event_us"] / 1e3, s[2] + s[4])
    return [s[0], s[1] + guard, s[2] + s[3] + s[4] - guard, s[5]], guard


def write_all(json_path, outdir):
    d = json.load(open(json_path))
    env, conf, results = d["env"], d["config"], d["results"]
    order, main, syncs = conf["order"], conf["main"], conf["host_syncs"]
    md = []
    P = md.append
    P("# Single-layer MoE end to end: CP padding-free vs padded batched cuBLAS vs expert loops\n")
    P(f"GPU {env['gpu']} ({env['vram_gb']} GB), torch {env['torch']} (CUDA {env['cuda']}), triton {env['triton']}, "
      f"python {env['python']}, fp32 IEEE. E = {conf['E']}, top_k = {conf['top_k']}; configs: " +
      "; ".join(f"{k}: d_model = {v[0]}, d_ff = {v[1]} (gate|up width {2 * v[1]})" for k, v in conf["configs"].items()) +
      f". {conf['rounds']} interleaved rounds x {conf['iters']} iterations, medians; CUDA events at the stage "
      f"boundaries. Zipf s = {conf['zipf_s']}. The kernels' shape is not covered by a record (performance only).\n")
    P("Host syncs (device-to-host readbacks that decide the launches): " +
      ", ".join(f"{n} = {syncs[n]}" for n in order) +
      " (ours/ours_ng: one per grouped-GEMM call; more calls when an expert has more than 128 rows). "
      "Only the implementations with 0 can be captured in a CUDA graph as written.\n")

    # 1. correctness
    P("## 1. Correctness against the float64 reference (same routing)\n")
    P("PASS = allclose(rtol 1e-4, atol 1e-4 * max|ref|). Worst over the implementations of each row: eager = "
      f"{len(order)} implementations; graph = the replayed output of {len(main)} captured graphs.\n")
    P("| config | routing | N | top-k flips vs f64 | eager max abs err | eager rel Frobenius | graph max abs err | "
      "deferred guard flag | verdict |")
    P("|---|---|---|---|---|---|---|---|---|")
    n_runs = n_pass = 0
    worst_abs = worst_rel = 0.0
    flips = 0
    for c in results:
        runs = list(c["impl"].values()) + list(c.get("graph", {}).values())
        n_runs += len(runs)
        n_pass += sum(r["pass"] for r in runs)
        worst_abs = max(worst_abs, max(r["max_abs_err"] for r in runs))
        worst_rel = max(worst_rel, max(r["rel_err"] for r in runs))
        flips += c["topk_flips_vs_f64"]
        g = c.get("graph")
        P(f"| {c['config']} | {c['dist']} | {c['N']} | {c['topk_flips_vs_f64']} | "
          f"{max(r['max_abs_err'] for r in c['impl'].values()):.2e} | {max(r['rel_err'] for r in c['impl'].values()):.2e} | "
          + (f"{max(r['max_abs_err'] for r in g.values()):.2e}" if g else "-") +
          f" | {'raised' if c['nosync_guard_flag'] else 'clear'} | {'PASS' if all(r['pass'] for r in runs) else 'FAIL'} |")
    P(f"\n**{'PASS' if n_pass == n_runs else 'FAIL'}: {n_pass}/{n_runs} runs** (eager and graph replay), largest max abs "
      f"err {worst_abs:.2e}, largest relative Frobenius err {worst_rel:.2e}, {flips} top-k flips.\n")

    # 2. main table
    P("## 2. End-to-end latency, eager (ms, CUDA-event total of the six stages)\n")
    P("Main comparison: the implementations without a host sync, and B_dynamic (1 sync). Reference columns: the "
      "generator's own dispatcher with guards (host syncs) and the host-sync oracle loop. "
      "Speedup = baseline / ours_nosync.\n")
    P("| config | routing | N | max M_p | empty | ours_nosync | B_static | B_dynamic | A_nosync | vs B_static | "
      "vs B_dynamic | vs A_nosync | ref: ours (dispatcher) | ref: A_oracle_host_sync |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in results:
        t = {n: c["impl"][n]["total_ms"] for n in order}
        o = t["ours_nosync"]
        P(f"| {c['config']} | {c['dist']} | {c['N']} | {c['max_rows']} | {c['empty']} | {o:.3f} | {t['B_static']:.3f} | "
          f"{t['B_dynamic']:.3f} | {t['A_nosync']:.3f} | {t['B_static'] / o:.2f}x | {t['B_dynamic'] / o:.2f}x | "
          f"{t['A_nosync'] / o:.2f}x | {t['ours']:.3f} | {t['A_oracle_host_sync']:.3f} |")
    for cname in conf["configs"]:
        rs = [c for c in results if c["config"] == cname]
        if not rs:
            continue
        line = [f"\n**{cname}**: ours_nosync is faster than"]
        for b in ("B_static", "B_dynamic", "A_nosync", "A_oracle_host_sync"):
            r = [c["impl"][b]["total_ms"] / c["impl"]["ours_nosync"]["total_ms"] for c in rs]
            line.append(f"{b} in {sum(v > 1 for v in r)}/{len(r)} (range {min(r):.2f}x to {max(r):.2f}x);")
        P(" ".join(line))
    P("")

    # 3. graph
    gr = [c for c in results if "graph" in c]
    if gr:
        P("## 3. CUDA graph replay (ms per replay of the whole layer)\n")
        P("Each implementation captured once with torch.cuda.graph on a static input buffer and replayed; the "
          "replayed output is checked against float64. B_dynamic is captured with the capacity of this routing "
          "(an oracle: its capacity is data-dependent, so a real deployment needs the readback or one graph per "
          "capacity). eager = the same implementation in section 2.\n")
        P("| config | routing | N | ours_nosync eager | ours_nosync graph | B_static graph | B_dynamic graph (oracle cap) | "
          "A_nosync graph | graph: vs B_static | vs B_dynamic | vs A_nosync | ours graph gain over eager |")
        P("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for c in gr:
            g = {n: c["graph"][n]["total_ms"] for n in main}
            o = g["ours_nosync"]
            e = c["impl"]["ours_nosync"]["total_ms"]
            P(f"| {c['config']} | {c['dist']} | {c['N']} | {e:.3f} | {o:.3f} | {g['B_static']:.3f} | {g['B_dynamic']:.3f} | "
              f"{g['A_nosync']:.3f} | {g['B_static'] / o:.2f}x | {g['B_dynamic'] / o:.2f}x | {g['A_nosync'] / o:.2f}x | "
              f"{e / o:.2f}x |")
        P("")

    # 4. guard
    P("## 4. Run-time guard, measured directly (us; CUDA-event span / host clock, medians)\n")
    P("ours: the generated module's check_disjoint + id-range readback + check_token_ids with the arguments of "
      "both grouped GEMMs (all calls). ours_nosync: the deferred guard (host pointer check + one device flag; "
      "no readback). Share = guard / that implementation's end-to-end total.\n")
    P("| config | routing | N | dispatcher calls | ours guard event us | host us | share of ours % | "
      "ours_nosync guard event us | host us | share of ours_nosync % |")
    P("|---|---|---|---|---|---|---|---|---|---|")
    for c in results:
        a, b = c["guard"]["ours"], c["guard"]["ours_nosync"]
        P(f"| {c['config']} | {c['dist']} | {c['N']} | {2 * c['passes']} | {a['event_us']:.0f} | {a['host_us']:.0f} | "
          f"{a['event_us'] / 10 / c['impl']['ours']['total_ms']:.1f} | {b['event_us']:.0f} | {b['host_us']:.0f} | "
          f"{b['event_us'] / 10 / c['impl']['ours_nosync']['total_ms']:.1f} |")
    P("")

    # 5. stages
    P("## 5. Stage breakdown, eager (ms)\n")
    P("| config | routing | N | impl | S1 router | S2 dispatch | S3 gate&up | S4 SwiGLU | S5 down | S6 combine | total |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in results:
        for n in order:
            r = c["impl"][n]
            P(f"| {c['config']} | {c['dist']} | {c['N']} | {n} | " + " | ".join(f"{v:.3f}" for v in r["stage_ms"]) +
              f" | {r['total_ms']:.3f} |")

    # 6. shares
    P("\n## 6. Grouped shares, eager (% of the sum of the stage medians)\n")
    P("Router = S1. Dispatch+Guard = S2 (B: with the pad; ours_nosync: with the device worklists and the deferred "
      "guard), and for ours (dispatcher) plus the directly measured guard time of section 4, taken out of S3 + S5. "
      "GEMM1+Act+GEMM2 = S3 + S4 + S5. Combine = S6 (B: with the unpad).\n")
    P("| config | routing | N | impl | Router % | Dispatch+Guard % | GEMM1+Act+GEMM2 % | Combine % | "
      "Router ms | Dispatch+Guard ms | GEMM ms | Combine ms |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = []
    for c in results:
        o = c["impl"]["ours_nosync"]["total_ms"]
        for n in order:
            r = c["impl"][n]
            grp, guard = grouped(c, n)
            if n == "ours_nosync":
                guard = c["guard"]["ours_nosync"]["event_us"] / 1e3
            pct = [100 * v / sum(grp) for v in grp]
            if n != "ours_ng":
                P(f"| {c['config']} | {c['dist']} | {c['N']} | {n} | " + " | ".join(f"{v:.1f}" for v in pct) + " | " +
                  " | ".join(f"{v:.3f}" for v in grp) + " |")
            g = c.get("graph", {}).get(n)
            rows.append({
                "config": c["config"], "d_model": c["d_model"], "d_ff": c["d_ff"], "routing": c["dist"],
                "tokens": c["N"], "rows": c["rows"], "max_rows_per_expert": c["max_rows"],
                "empty_experts": c["empty"], "pad_factor_dynamic": round(c["pad_factor"], 3),
                "pad_factor_static": round(c["pad_factor_static"], 3), "impl": n, "host_syncs": syncs[n],
                "total_ms": round(r["total_ms"], 4), "total_p10_ms": round(r["total_p10"], 4),
                "total_p90_ms": round(r["total_p90"], 4), "wall_ms": round(r["wall_ms"], 4),
                **{f"s{i + 1}_{st}_ms": round(v, 4) for i, (st, v) in enumerate(zip(STAGES, r["stage_ms"]))},
                "guard_direct_ms": round(guard, 4),
                "router_pct": round(pct[0], 2), "dispatch_guard_pct": round(pct[1], 2),
                "gemm_act_pct": round(pct[2], 2), "combine_pct": round(pct[3], 2),
                "ours_nosync_speedup_vs_this": round(r["total_ms"] / o, 3),
                "cudagraph_replay_ms": round(g["total_ms"], 4) if g else "",
                "max_abs_err": f"{r['max_abs_err']:.3e}", "rel_err": f"{r['rel_err']:.3e}",
                "pass": "PASS" if r["pass"] else "FAIL"})
    text = "\n".join(md) + "\n"
    base = os.path.join(outdir, "moe_e2e_breakdown")
    with open(base + ".md", "w") as f:
        f.write(text)
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(outdir, "moe_e2e_cudagraph.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "routing", "tokens", "impl", "eager_ms", "graph_replay_ms", "graph_wall_ms",
                    "max_abs_err", "pass", "note"])
        for c in gr:
            for n in main:
                g = c["graph"][n]
                w.writerow([c["config"], c["dist"], c["N"], n, round(c["impl"][n]["total_ms"], 4),
                            round(g["total_ms"], 4), round(g["wall_ms"], 4), f"{g['max_abs_err']:.3e}",
                            "PASS" if g["pass"] else "FAIL",
                            "oracle capacity fixed at capture" if n == "B_dynamic" else ""])
    with open(os.path.join(outdir, "moe_e2e_guard.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "routing", "tokens", "impl", "dispatcher_calls", "guard_event_us", "guard_host_us",
                    "guard_event_p90_us", "e2e_total_ms"])
        for c in results:
            for n in ("ours", "ours_nosync"):
                g = c["guard"][n]
                w.writerow([c["config"], c["dist"], c["N"], n, 2 * c["passes"] if n == "ours" else 0,
                            round(g["event_us"], 1), round(g["host_us"], 1), round(g["event_p90_us"], 1),
                            round(c["impl"][n]["total_ms"], 4)])
    return text


# ----------------------------------------------------------------------------- bundle

def write_tex(d, path):
    results, main = d["results"], d["config"]["main"]
    L = ["% Generated by tools/grouped-gemm-triton/bench/moe_e2e_report.py. Needs \\usepackage{booktabs,multirow}.",
         "% ms = CUDA-event end-to-end latency of one MoE FFN layer (median). Speedup = baseline / Ours."]

    def table(cname, caption, label):
        rs = [c for c in results if c["config"] == cname]
        dm, df = rs[0]["d_model"], rs[0]["d_ff"]
        L.extend([r"\begin{table*}[t]", r"\centering", r"\small",
                  rf"\caption{{{caption} ($E{{=}}64$, top-$k{{=}}6$, $d_\mathrm{{model}}{{=}}{dm}$, "
                  rf"$d_\mathrm{{ff}}{{=}}{df}$, fp32, RTX 2080 SUPER). Latency in ms; speedup is baseline / Ours.}}",
                  rf"\label{{{label}}}", r"\begin{tabular}{llrrrrrrrrr}", r"\toprule",
                  r" & & & & \multicolumn{4}{c}{End-to-end latency (ms)} & \multicolumn{3}{c}{Speedup of Ours over} \\",
                  r"\cmidrule(lr){5-8}\cmidrule(lr){9-11}",
                  r"Routing & $N$ & $\max_p M_p$ & Empty & Ours (CP) & B\textsubscript{static} & "
                  r"B\textsubscript{dynamic} & A\textsubscript{nosync} & B\textsubscript{static} & "
                  r"B\textsubscript{dynamic} & A\textsubscript{nosync} \\", r"\midrule"])
        prev = None
        for c in rs:
            if prev is not None and c["dist"] != prev:
                L.append(r"\midrule")
            first = c["dist"] != prev
            prev = c["dist"]
            t = {n: c["impl"][n]["total_ms"] for n in main}
            o = t["ours_nosync"]

            def sp(v):
                s = f"{v:.2f}$\\times$"
                return rf"\textbf{{{s}}}" if v > 1 else s
            n_rows = sum(1 for x in rs if x["dist"] == c["dist"])
            head = rf"\multirow{{{n_rows}}}{{*}}{{{c['dist'].capitalize()}}}" if first else ""
            L.append(f"{head} & {c['N']} & {c['max_rows']} & {c['empty']} & {o:.2f} & {t['B_static']:.2f} & "
                     f"{t['B_dynamic']:.2f} & {t['A_nosync']:.2f} & {sp(t['B_static'] / o)} & "
                     f"{sp(t['B_dynamic'] / o)} & {sp(t['A_nosync'] / o)} \\\\")
        L.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])

    for cname, cap, lab in (("large", "End-to-end single-layer MoE FFN latency, eager execution", "tab:moe-e2e"),
                            ("small", "End-to-end single-layer MoE FFN latency, eager execution, small configuration",
                             "tab:moe-e2e-small")):
        if any(c["config"] == cname for c in results):
            table(cname, cap, lab)

    gr = [c for c in results if "graph" in c]
    if gr:
        L.extend([r"\begin{table}[t]", r"\centering", r"\small",
                  r"\caption{CUDA-graph replay latency (ms) of the whole layer. B\textsubscript{dynamic} is captured "
                  r"with the capacity of the measured routing (oracle).}", r"\label{tab:moe-e2e-graph}",
                  r"\begin{tabular}{lllrrrr}", r"\toprule",
                  r"Config & Routing & $N$ & Ours (CP) & B\textsubscript{static} & B\textsubscript{dynamic} & "
                  r"A\textsubscript{nosync} \\", r"\midrule"])
        prev = None
        for c in gr:
            if prev is not None and c["config"] != prev:
                L.append(r"\midrule")
            prev = c["config"]
            g = {n: c["graph"][n]["total_ms"] for n in main}
            best = min(g.values())
            cells = [rf"\textbf{{{g[n]:.2f}}}" if g[n] == best else f"{g[n]:.2f}" for n in main]
            L.append(f"{c['config']} & {c['dist']} & {c['N']} & " + " & ".join(cells) + r" \\")
        L.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])

    L.extend([r"\begin{table}[t]", r"\centering", r"\small",
              r"\caption{Stage shares (\%) of the end-to-end latency, large configuration. D+G = dispatch + guard.}",
              r"\label{tab:moe-e2e-breakdown}", r"\begin{tabular}{llrrrrr}", r"\toprule",
              r"Routing & Impl. & $N$ & Router & D+G & GEMMs+Act & Combine \\", r"\midrule"])
    for dist in ("zipf", "uniform"):
        for n, short in (("ours_nosync", "Ours (CP)"), ("B_dynamic", r"B\textsubscript{dynamic}")):
            for c in results:
                if c["config"] == "large" and c["dist"] == dist:
                    grp, _ = grouped(c, n)
                    L.append(f"{dist.capitalize()} & {short} & {c['N']} & " +
                             " & ".join(f"{100 * v / sum(grp):.1f}" for v in grp) + r" \\")
        L.append(r"\midrule" if dist == "zipf" else r"\bottomrule")
    L.extend([r"\end{tabular}", r"\end{table}", ""])
    with open(path, "w") as f:
        f.write("\n".join(L))


def write_figures(d, bundle):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919",
                         "xtick.color": "#5a5a5a", "ytick.color": "#5a5a5a", "axes.linewidth": 0.6})
    results = [c for c in d["results"] if c["config"] == "large"]
    ink = "#191919"

    # Speedup of ours_nosync over each baseline, per token count.
    base = (("B_static", "vs B_static (pad to N)"), ("B_dynamic", "vs B_dynamic (pad to max $M_p$)"),
            ("A_nosync", "vs A_nosync (64-expert loop)"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), sharey=True)
    for ax, dist in zip(axes, ("zipf", "uniform")):
        rs = [c for c in results if c["dist"] == dist]
        w = 0.26
        for i, (b, lab) in enumerate(base):
            v = [c["impl"][b]["total_ms"] / c["impl"]["ours_nosync"]["total_ms"] for c in rs]
            xs = [k + (i - 1) * w for k in range(len(rs))]
            ax.bar(xs, v, w * 0.9, color=COLORS[i + 1], label=lab, edgecolor="white", linewidth=0.8, zorder=3)
            for x, val in zip(xs, v):
                ax.text(x, val * 1.04, f"{val:.1f}", ha="center", va="bottom", fontsize=5.5, color=ink)
        ax.axhline(1.0, color=ink, linewidth=0.8, zorder=4)
        ax.set_yscale("log")
        ax.set_xticks(range(len(rs)))
        ax.set_xticklabels([str(c["N"]) for c in rs])
        ax.set_xlabel("tokens $N$")
        ax.set_title(f"{'Zipf (s = 1.2)' if dist == 'zipf' else 'Uniform'} routing", fontsize=8, color=ink, loc="left")
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.5, zorder=0)
        ax.set_yticks([0.5, 1, 2, 5, 10, 20])
        ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
        ax.minorticks_off()
    axes[0].set_ylabel("speedup of Ours (CP)  [baseline / ours]")
    axes[0].legend(frameon=False, fontsize=6.5, loc="upper left", ncol=1, handlelength=1.2)
    fig.tight_layout()
    fig.savefig(os.path.join(bundle, "fig_moe_e2e_speedup.pdf"))
    plt.close(fig)

    # Stage shares, 100% stacked, per implementation and token count.
    impls = (("ours_nosync", "Ours (CP)"), ("B_dynamic", "B_dynamic"), ("B_static", "B_static"))
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.6), sharex=True, sharey=True)
    for r, dist in enumerate(("zipf", "uniform")):
        rs = [c for c in results if c["dist"] == dist]
        for q, (n, lab) in enumerate(impls):
            ax = axes[r][q]
            left = [0.0] * len(rs)
            for gi, gname in enumerate(GROUPS):
                v = []
                for c in rs:
                    grp, _ = grouped(c, n)
                    v.append(100 * grp[gi] / sum(grp))
                ax.barh(range(len(rs)), v, 0.7, left=left, color=COLORS[gi], edgecolor="white", linewidth=1.0,
                        label=gname if (r == 0 and q == 0) else None)
                for k, (x0, val) in enumerate(zip(left, v)):
                    if val >= 9:
                        ax.text(x0 + val / 2, k, f"{val:.0f}", ha="center", va="center", fontsize=6,
                                color="#0b0b0b" if gi == 3 else "white")
                left = [a + b for a, b in zip(left, v)]
            for k, c in enumerate(rs):
                ax.text(101, k, f"{c['impl'][n]['total_ms']:.1f} ms", va="center", fontsize=6, color=ink)
            ax.set_xlim(0, 100)
            ax.set_yticks(range(len(rs)))
            ax.set_yticklabels([f"N={c['N']}" for c in rs])
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
            if r == 0:
                ax.set_title(lab, fontsize=8, color=ink, loc="left")
            if r == 1:
                ax.set_xlabel("share of end-to-end latency (%)")
        axes[r][0].set_ylabel("Zipf" if dist == "zipf" else "Uniform")
    axes[0][0].invert_yaxis()                 # Shared y: once. N = 1 on top.
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=7,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.subplots_adjust(wspace=0.38)
    fig.savefig(os.path.join(bundle, "fig_moe_e2e_breakdown.pdf"))
    plt.close(fig)


def write_bundle(json_path, outdir, bundle):
    os.makedirs(bundle, exist_ok=True)
    d = json.load(open(json_path))
    write_tex(d, os.path.join(bundle, "table_moe_e2e.tex"))
    write_figures(d, bundle)
    for name in ("moe_e2e_breakdown.csv", "moe_e2e_breakdown.json", "moe_e2e_breakdown.md",
                 "moe_e2e_cudagraph.csv", "moe_e2e_guard.csv"):
        shutil.copy2(os.path.join(outdir, name), os.path.join(bundle, name))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("outdir")
    ap.add_argument("--bundle")
    a = ap.parse_args()
    write_all(a.json, a.outdir)
    if a.bundle:
        write_bundle(a.json, a.outdir, a.bundle)
