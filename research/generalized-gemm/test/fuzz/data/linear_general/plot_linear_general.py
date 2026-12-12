#!/usr/bin/env python3
"""Figures from the measured data in this directory.  Nothing is measured
here: every number is read from ab-pairs-vs-general.json, growth-n4-n6.json
and growth-n8.json.

  python3 plot_linear_general.py        # writes plots/fig1_*, plots/fig2_*
"""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "plots"

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

plt.rcParams.update({
    "font.family": ["Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"],
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
})


def rows(name):
    return json.loads((HERE / name).read_text())["rows"]


def save(fig, stem):
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300)
        print(OUT / f"{stem}.{ext}")
    plt.close(fig)


# ---------------------------------------------------------------- figure 1
def fig1():
    data = rows("ab-pairs-vs-general.json")
    key = lambda r: (r["group"], r["file"], r["function"])
    a = {key(r): r for r in data if r["setting"] == "pairs"}
    b = {key(r): r for r in data if r["setting"] == "general"}
    assert a.keys() == b.keys()
    flips = [k for k in a if a[k]["verdict"] != b[k]["verdict"]]
    same = [k for k in a if k not in flips]
    groups = {}
    for k in a:
        groups[k[0]] = groups.get(k[0], 0) + 1
    worst = max(b[k]["seconds"] - a[k]["seconds"] for k in same)
    more_q = sum(b[k]["queries"] > a[k]["queries"] for k in same)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.2))
    panels = [
        ("queries", "Z3 查詢數 (q)", (0.7, 3000), 1),      # plotted as q + 1
        ("seconds", "執行時間（秒）", (0.006, 400), 0),
    ]
    # label offset in points and alignment, chosen per panel so that no two
    # labels meet and none sits on a mark
    offsets = {
        "queries": {"multi_var_8": (0, 34, "center"),
                    "multi_var_6": (-18, 18, "right"),
                    "multi_var_4": (-18, -2, "right"),
                    "sum3_stall": (0, -34, "center")},
        "seconds": {"multi_var_8": (-10, 26, "left"),
                    "multi_var_6": (14, -20, "left"),
                    "multi_var_4": (34, -34, "center"),
                    "sum3_stall": (0, -54, "center")},
    }
    for ax, (field, label, lim, shift) in zip(axes, panels):
        ax.set_xscale("log"), ax.set_yscale("log")
        ax.plot(lim, lim, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.scatter([a[k][field] + shift for k in same],
                   [b[k][field] + shift for k in same],
                   s=42, facecolors="none", edgecolors=BLUE, linewidths=1.3,
                   zorder=2)
        ax.scatter([a[k][field] + shift for k in flips],
                   [b[k][field] + shift for k in flips],
                   s=90, marker="D", color=ORANGE, edgecolors="white",
                   linewidths=1.2, zorder=3)
        for k in flips:
            x, y = a[k][field], b[k][field]
            unit = "" if field == "queries" else " 秒"
            dx, dy, ha = offsets[field][k[2]]
            ax.annotate(f"{k[2]}\n{x:g} → {y:g}{unit}",
                        (x + shift, y + shift), textcoords="offset points",
                        xytext=(dx, dy), fontsize=9.5, color=INK, ha=ha,
                        va="center", linespacing=1.25,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7,
                                        shrinkA=1, shrinkB=6))
        ax.set_xlim(lim), ax.set_ylim(lim)
        ax.set_aspect("equal")
        axis = label if not shift else f"{label} + 1"
        ax.set_xlabel(f"基準（GG_TERM_LINEAR_MAX_ARITY=2）：{axis}")
        ax.set_ylabel(f"一般化線性等式（預設配額）：{axis}")
        ax.set_title(label, loc="left", fontweight="bold")
        ax.text(0.04, 0.96, "對角線 = 兩種設定相同\n線下 = 一般化後較少",
                transform=ax.transAxes, va="top", fontsize=9.5, color=MUTED)

    handles = [
        Line2D([], [], marker="o", ls="", mfc="none", mec=BLUE, mew=1.3,
               ms=7, label=f"判定不變（{len(same)} 個函式）"),
        Line2D([], [], marker="D", ls="", color=ORANGE, mec="white", ms=9,
               label=f"UNKNOWN → PROVEN_TERMINATING（{len(flips)} 個）"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.035), fontsize=10.5)
    fig.suptitle("全語料 A/B：基準 vs. 一般化線性等式（同一執行檔，i8，各 1 次）",
                 x=0.5, y=1.0, fontsize=13.5, fontweight="bold")
    fig.text(0.5, 0.945,
             f"{len(a)} 個函式 = Probes {groups['probes']} + 回歸 "
             f"{groups['regression']} + 配對 {groups['pairs']} + 壓力探針 "
             f"{groups['stress']}；判定不變者中 q 增加 {more_q} 個，"
             f"時間最多增加 {worst:.2f} 秒；無超時",
             ha="center", fontsize=10.5, color=MUTED)
    fig.subplots_adjust(wspace=0.28, top=0.86)
    save(fig, "fig1_corpus_ab")
    return a, b, flips, same, worst, more_q


# ---------------------------------------------------------------- figure 2
def fig2():
    g8 = rows("growth-n8.json")
    g46 = rows("growth-n4-n6.json")

    def setting(r):
        env = dict(p.split("=") for p in r["env"].split())
        return (int(r["function"].rsplit("_", 1)[1]),
                "GG_TERM_UNCAPPED" in env,
                int(env["GG_TERM_LINEAR_MAX_ARITY"]),
                env["GG_TERM_LINEAR_SIGNS"])

    table = {setting(r): r for r in g8 + g46}

    def pick(n, uncapped, k, signs):
        # at k = 2 the sign setting has no effect and only "all" was measured
        return table[(n, uncapped, k, "all" if k == 2 else signs)]

    series = [
        ("有配額（150）", BLUE, "o", "-", False, "all"),
        ("無上限・全正", AQUA, "s", "--", True, "plus"),
        ("無上限・全符號", ORANGE, "^", "-", True, "all"),
    ]
    fields = [
        ("candidates", "候選數", True),
        ("queries", "Z3 查詢數 (q)", False),
        ("seconds", "執行時間（秒）", False),
    ]
    ks = list(range(2, 9))

    fig, axes = plt.subplots(2, 3, figsize=(14, 9.2))
    for ax, (field, label, log) in zip(axes[0], fields):
        ax.axvspan(7.5, 8.5, color="#f2f2f2", zorder=0)
        for name, color, marker, ls, uncapped, signs in series:
            rs = [pick(8, uncapped, k, signs) for k in ks]
            ys = [r[field] for r in rs]
            ax.plot(ks, ys, color=color, lw=2, ls=ls, zorder=2)
            for k, y, r in zip(ks, ys, rs):
                proven = r["verdict"].startswith("PROVEN")
                ax.plot(k, y, marker=marker, ms=9 if proven else 7,
                        mfc=color if proven else "white", mec=color, mew=1.6,
                        zorder=3)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(500, 400000)
        else:
            ax.set_ylim(0, None)
        ax.set_xticks(ks)
        ax.set_xlim(1.6, 8.5)
        ax.set_xlabel("k 上限（一條等式最多幾個變數）")
        ax.set_title(label + ("（對數軸）" if log else ""), loc="left",
                     fontweight="bold")
    # the turning point, said once per panel where there is room
    axes[0][0].annotate("k = 8：PROVEN", (8.45, 150000), ha="right",
                        va="center", fontsize=9.5)
    axes[0][1].annotate("k = 8：三組都翻為 PROVEN\nq 約 890–1020 → 48–54",
                        (6.9, 450), ha="right", va="center", fontsize=9.5)
    axes[0][2].annotate("k = 8：PROVEN\n4.0／8.9／21.1 秒",
                        (6.9, 22), ha="right", va="center", fontsize=9.5)
    handles = [Line2D([], [], color=c, marker=m, ls=ls, lw=2, ms=7, mfc=c,
                      label=n) for n, c, m, ls, _, _ in series]
    handles += [
        Line2D([], [], marker="o", ls="", mfc="white", mec=MUTED, mew=1.6,
               ms=7, label="空心 = UNKNOWN"),
        Line2D([], [], marker="o", ls="", mfc=MUTED, mec=MUTED, ms=9,
               label="實心 = PROVEN_TERMINATING"),
    ]
    fig.legend(handles=handles, loc="center", ncol=5,
               bbox_to_anchor=(0.5, 0.487), fontsize=10.5)

    ns = [4, 6, 8]
    for ax, (field, label, log) in zip(axes[1], fields):
        ys = [pick(n, True, n, "all")[field] for n in ns]
        ax.plot(ns, ys, color=ORANGE, lw=2, marker="^", ms=9, zorder=3)
        for n, y in zip(ns, ys):
            ax.annotate(f"{y:,}" if field != "seconds" else f"{y:.2f}",
                        (n, y), textcoords="offset points", xytext=(-6, 9),
                        ha="right", fontsize=10)
        if log:
            ax.set_yscale("log")
            ax.set_ylim(500, 200000)
        else:
            ax.set_ylim(0, max(ys) * 1.22)
        ax.set_xticks(ns)
        ax.set_xlim(2.6, 8.7)
        ax.set_xlabel("n（迴圈變數個數，k 上限 = n）")
        ax.set_title(label + ("（對數軸）" if log else ""), loc="left",
                     fontweight="bold")

    fig.text(0.07, 0.925, "(a) multi_var_8：k 上限由 2 到 8，三種設定",
             fontsize=12.5, fontweight="bold")
    fig.text(0.07, 0.435,
             "(b) 跨維度 n = 4、6、8：無上限・全符號・k 上限 = n"
             "（三組皆 PROVEN_TERMINATING）",
             fontsize=12.5, fontweight="bold")
    fig.suptitle("一般化線性等式的成長曲線（i8，各 1 次，逾時上限 180 秒，無超時）",
                 x=0.5, y=0.985, fontsize=13.5, fontweight="bold")
    fig.subplots_adjust(hspace=0.72, wspace=0.26, top=0.88, bottom=0.06)
    save(fig, "fig2_growth_scaling")
    return table


if __name__ == "__main__":
    fig1()
    fig2()
