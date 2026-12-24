#!/usr/bin/env python3
"""Meta-category ranking: official SV-COMP 2026 C.Termination results with gemm-opt put in.
rank_meta.py OFFICIAL_DIR SCORED_TSV OUT_DIR [RULE]
RULE: one line saying which answers SCORED_TSV counts (score.py gives it for each of its three
tables). This script counts the answers of SCORED_TSV as they stand there and asks for no witness
itself; without RULE it says only that.
Score of a meta category (rules.php, "Computation of Scores for Meta Categories"):
(sum over sub-categories of s_i / n_i) * (average number of tasks per sub-category)."""
import bz2, collections, glob, os, re, sys, xml.etree.ElementTree as ET
official, scored, out = sys.argv[1:4]
rule = sys.argv[4] if len(sys.argv) > 4 else "the answers as " + os.path.basename(scored) + " has them (no rule named)"
CATS = ["BitVectors", "MainControlFlow", "MainHeap", "Other"]
def points(expected, answer):
    if answer == "unknown": return 0
    if answer == expected: return 2 if answer == "true" else 1
    return -32 if answer == "true" else -16
tools = collections.defaultdict(lambda: collections.defaultdict(dict)); tasks = {c: {} for c in CATS}
for path in sorted(glob.glob(os.path.join(official, "*.xml.bz2"))):
    cat = re.search(r"C\.termination\.(\w+)\.xml", path).group(1)
    tool = os.path.basename(path).split(".")[0]
    for run in ET.parse(bz2.open(path)).getroot().iter("run"):
        task = os.path.splitext(re.sub(r"^.*/c/", "", run.get("name")))[0]
        col = {c.get("title"): c.get("value") for c in run.iter("column")}
        status = col.get("status", "")
        answer = "true" if status == "true" else "false" if status.startswith("false") else "unknown"
        exp = run.get("expectedVerdict")
        tasks[cat][task] = exp
        tools[tool][cat][task] = (points(exp, answer) if exp in ("true", "false") else 0,
                                  float(col["score"]) if col.get("score") not in (None, "") else 0.0)
n = {c: len(tasks[c]) for c in CATS}
valid = {c: sum(1 for e in tasks[c].values() if e in ("true", "false")) for c in CATS}
ours = collections.defaultdict(dict); skipped = collections.Counter()
for line in open(scored).read().splitlines()[1:]:
    f = line.split("\t"); task = os.path.splitext(f[1])[0]
    for c in CATS:
        if task in tasks[c]:
            assert tasks[c][task] == f[2], task
            ours[c][task] = points(f[2], f[3]); break
    else: skipped[f[1].split("/")[0]] += 1
lines = [f"official 2026 tasks per sub-category (runs in the result files): {n}",
         f"of which with an expected verdict: {valid}",
         f"gemm-opt tasks found in the official task lists: { {c: len(ours[c]) for c in CATS} }",
         f"gemm-opt tasks not in the official 2026 lists (left out): {dict(skipped)}",
         f"gemm-opt: {rule}; tasks it did not run count 0", ""]
def meta(per, cats):
    return sum(per[c] / valid[c] for c in cats) * sum(valid[c] for c in cats) / len(cats)
for title, cats in (("C.Termination (4 sub-categories)", CATS), ("BitVectors + MainControlFlow only", CATS[:2])):
    rows = []
    for tool, t in tools.items():
        v = {c: sum(p for p, _ in t[c].values()) for c in CATS}; s = {c: sum(sc for _, sc in t[c].values()) for c in CATS}
        rows.append((tool, meta(s, cats), meta(v, cats), s, v))
    mine = {c: sum(ours[c].values()) for c in CATS}
    rows.append(("gemm-opt*", meta(mine, cats), meta(mine, cats), mine, mine))
    for key, name in ((1, "official tools by their score column (witness-confirmed); gemm-opt* as said above"),
                      (2, "official tools by verdict only; gemm-opt* as said above")):
        lines.append(f"== {title}: {name} ==")
        lines.append(f"{'rank':>4} {'tool':14} {'meta':>8}   " + " ".join(f"{c:>15}" for c in cats))
        for i, r in enumerate(sorted(rows, key=lambda r: -r[key]), 1):
            per = r[3] if key == 1 else r[4]
            lines.append(f"{i:>4} {r[0]:14} {r[key]:>8.0f}   " + " ".join(f"{per[c]:>15.0f}" for c in cats))
        lines.append("")
open(os.path.join(out, "ranking-meta.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
