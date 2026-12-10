#!/usr/bin/env python3
"""Probes for the termination proposer, round 2: steps computed in the outer body, conserved
sums, many nests in one function: nest_probes_round2.py <width>. See nest_probes_round1.py."""
import sys
W = int(sys.argv[1]) if len(sys.argv) > 1 else 8
T = f"i{W}"
H = f"""  %c0 = arith.constant 0 : {T}
  %c1 = arith.constant 1 : {T}
  %c2 = arith.constant 2 : {T}
  %c3 = arith.constant 3 : {T}
"""
def fn(name, params, body):
    args = ", ".join(f"%{p}: {T}" for p in params)
    return f"func.func @{name}({args}) {{\n{H}{body}}}\n"
def nest(name, params, pre, jupd, jinit="%c0", jcmp="slt, %j, %m", icmp="slt, %i, %n", iinit="%c0", head=""):
    return fn(name, params, f"""{head}  cf.br ^o({iinit} : {T})
^o(%i: {T}):
  %g = arith.cmpi {icmp} : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
{pre}  cf.br ^in({jinit} : {T})
^in(%j: {T}):
  %h = arith.cmpi {jcmp} : {T}
  cf.cond_br %h, ^b, ^l
^b:
{jupd}
  cf.br ^in(%u : {T})
^l:
  %v = arith.addi %i, %c1 : {T}
  cf.br ^o(%v : {T})
^x:
  return
""")
step = f"  %u = arith.addi %j, %s overflow<nsw> : {T}"
out = []
# A. The inner step is a value computed in the outer body (a state no loop carries).
out.append(nest("a1_step_i_plus_1", ["n", "m"], f"  %s = arith.addi %i, %c1 overflow<nsw> : {T}\n", step))
out.append(nest("a2_step_n_minus_i", ["n", "m"], f"  %s = arith.subi %n, %i overflow<nsw> : {T}\n", step))
out.append(nest("a7_step_masked", ["n", "m"], f"  %k = arith.andi %i, %c3 : {T}\n  %s = arith.addi %k, %c1 : {T}\n", step))
out.append(nest("a11_step_down", ["n", "m"], f"  %s = arith.addi %i, %c1 overflow<nsw> : {T}\n", f"  %u = arith.subi %j, %s overflow<nsw> : {T}", jinit="%m", jcmp="sgt, %j, %c0"))
# Contrast: the step computed from parameters only, in the entry block.
out.append(nest("a8_step_entry", ["n", "m", "k"], "", step, head=f"  %kk = arith.andi %k, %c3 : {T}\n  %s = arith.addi %kk, %c1 : {T}\n"))
# Contrast: the same step i + 1, written inline in the inner body.
out.append(nest("a0_step_inline", ["n", "m"], "", f"  %s = arith.addi %i, %c1 overflow<nsw> : {T}\n" + step))
# Contrast: the step handed to the inner loop as a block argument (a loop-carried state).
out.append(fn("a5_step_carried", ["n", "m"], f"""  cf.br ^o(%c0 : {T})
^o(%i: {T}):
  %g = arith.cmpi slt, %i, %n : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  %s0 = arith.addi %i, %c1 overflow<nsw> : {T}
  cf.br ^in(%c0, %s0 : {T}, {T})
^in(%j: {T}, %s: {T}):
  %h = arith.cmpi slt, %j, %m : {T}
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %s overflow<nsw> : {T}
  cf.br ^in(%u, %s : {T}, {T})
^l:
  %v = arith.addi %i, %c1 : {T}
  cf.br ^o(%v : {T})
^x:
  return
"""))
# A3: the step is hi - lo, positive by the outer guard lo < hi.
out.append(fn("a3_step_gap", ["n", "m"], f"""  cf.br ^o(%c0 : {T})
^o(%lo: {T}):
  %g = arith.cmpi slt, %lo, %n : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  %s = arith.subi %n, %lo overflow<nsw> : {T}
  cf.br ^in(%c0 : {T})
^in(%j: {T}):
  %h = arith.cmpi slt, %j, %m : {T}
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %s overflow<nsw> : {T}
  cf.br ^in(%u : {T})
^l:
  %v = arith.addi %lo, %c2 overflow<nsw> : {T}
  cf.br ^o(%v : {T})
^x:
  return
"""))
# A4: conserved sum. x goes down, y up; the inner step is x + y == a + b, which is >= 1.
out.append(fn("a4_step_conserved", ["a", "b", "m"], f"""  %pa = arith.cmpi sgt, %a, %c0 : {T}
  %pb = arith.cmpi sge, %b, %c0 : {T}
  %ok = arith.andi %pa, %pb : i1
  cf.cond_br %ok, ^s, ^x
^s:
  cf.br ^o(%a, %b : {T}, {T})
^o(%x: {T}, %y: {T}):
  %g = arith.cmpi sgt, %x, %c0 : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%c0 : {T})
^in(%j: {T}):
  %h = arith.cmpi slt, %j, %m : {T}
  cf.cond_br %h, ^bb, ^l
^bb:
  %s = arith.addi %x, %y overflow<nsw> : {T}
  %u = arith.addi %j, %s overflow<nsw> : {T}
  cf.br ^in(%u : {T})
^l:
  %x2 = arith.subi %x, %c1 : {T}
  %y2 = arith.addi %y, %c1 overflow<nsw> : {T}
  cf.br ^o(%x2, %y2 : {T}, {T})
^x:
  return
"""))
# A4b: the inner step is y alone; y >= 1 only from the second outer iteration on, so the
# first is guarded: the step is y + 1.
out.append(fn("a4b_step_other_counter", ["n", "m"], f"""  cf.br ^o(%n, %c0 : {T}, {T})
^o(%x: {T}, %y: {T}):
  %g = arith.cmpi sgt, %x, %c0 : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%c0 : {T})
^in(%j: {T}):
  %h = arith.cmpi slt, %j, %m : {T}
  cf.cond_br %h, ^bb, ^l
^bb:
  %s = arith.addi %y, %c1 overflow<nsw> : {T}
  %u = arith.addi %j, %s overflow<nsw> : {T}
  cf.br ^in(%u : {T})
^l:
  %x2 = arith.subi %x, %c1 : {T}
  %y2 = arith.addi %y, %c1 overflow<nsw> : {T}
  cf.br ^o(%x2, %y2 : {T}, {T})
^x:
  return
"""))
# A10: three levels, the innermost step computed in the outermost body.
out.append(fn("a10_step_two_levels", ["n", "m", "p"], f"""  cf.br ^a(%c0 : {T})
^a(%i: {T}):
  %g = arith.cmpi slt, %i, %n : {T}
  cf.cond_br %g, ^ap, ^x
^ap:
  %s = arith.addi %i, %c1 overflow<nsw> : {T}
  cf.br ^bh(%c0 : {T})
^bh(%j: {T}):
  %h = arith.cmpi slt, %j, %m : {T}
  cf.cond_br %h, ^bp, ^al
^bp:
  cf.br ^ch(%c0 : {T})
^ch(%k: {T}):
  %f = arith.cmpi slt, %k, %p : {T}
  cf.cond_br %f, ^cb, ^bl
^cb:
  %u = arith.addi %k, %s overflow<nsw> : {T}
  cf.br ^ch(%u : {T})
^bl:
  %v = arith.addi %j, %c1 : {T}
  cf.br ^bh(%v : {T})
^al:
  %w = arith.addi %i, %c1 : {T}
  cf.br ^a(%w : {T})
^x:
  return
"""))
# C1: the inner step is j - i + 1, positive because j >= i.
out.append(fn("c1_step_distance", ["n", "m"], f"""  cf.br ^o(%c0 : {T})
^o(%i: {T}):
  %g = arith.cmpi slt, %i, %n : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%i : {T})
^in(%j: {T}):
  %h = arith.cmpi slt, %j, %m : {T}
  cf.cond_br %h, ^b, ^l
^b:
  %d = arith.subi %j, %i overflow<nsw> : {T}
  %s = arith.addi %d, %c1 overflow<nsw> : {T}
  %u = arith.addi %j, %s overflow<nsw> : {T}
  cf.br ^in(%u : {T})
^l:
  %v = arith.addi %i, %c1 : {T}
  cf.br ^o(%v : {T})
^x:
  return
"""))
# C2: the inner step is j - 2*i + 1, positive because j >= 2*i (j starts at 2*i).
out.append(fn("c2_step_scaled_distance", ["n", "m"], f"""  cf.br ^o(%c0 : {T})
^o(%i: {T}):
  %g = arith.cmpi slt, %i, %n : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  %i2 = arith.muli %i, %c2 overflow<nsw> : {T}
  cf.br ^in(%i2 : {T})
^in(%j: {T}):
  %h = arith.cmpi slt, %j, %m : {T}
  cf.cond_br %h, ^b, ^l
^b:
  %d = arith.subi %j, %i2 overflow<nsw> : {T}
  %s = arith.addi %d, %c1 overflow<nsw> : {T}
  %u = arith.addi %j, %s overflow<nsw> : {T}
  cf.br ^in(%u : {T})
^l:
  %v = arith.addi %i, %c1 : {T}
  cf.br ^o(%v : {T})
^x:
  return
"""))
# C3: two counters step together in the inner loop (b - a == i kept); the step of a third is b - a + 1.
out.append(fn("c3_step_offset_pair", ["n", "m"], f"""  cf.br ^o(%c0 : {T})
^o(%i: {T}):
  %g = arith.cmpi slt, %i, %n : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%c0, %i, %c0 : {T}, {T}, {T})
^in(%a: {T}, %b: {T}, %j: {T}):
  %h = arith.cmpi slt, %j, %m : {T}
  cf.cond_br %h, ^bb, ^l
^bb:
  %a2 = arith.addi %a, %c1 overflow<nsw> : {T}
  %b2 = arith.addi %b, %c1 overflow<nsw> : {T}
  %d = arith.subi %b, %a overflow<nsw> : {T}
  %s = arith.addi %d, %c1 overflow<nsw> : {T}
  %u = arith.addi %j, %s overflow<nsw> : {T}
  cf.br ^in(%a2, %b2, %u : {T}, {T}, {T})
^l:
  %v = arith.addi %i, %c1 : {T}
  cf.br ^o(%v : {T})
^x:
  return
"""))
# B. Many nests in one function: K copies of a nest whose outer rank needs i <= j at the inner cut.
def chain(name, K, kind):
    body = f"  cf.br ^o0(%c0 : {T})\n"
    for k in range(K):
        nxt = f"^o{k+1}(%c0 : {T})" if k + 1 < K else "^x"
        if kind == "jump":      # i = j + 1 after the inner loop, j from i
            body += f"""^o{k}(%i{k}: {T}):
  %g{k} = arith.cmpi slt, %i{k}, %n : {T}
  cf.cond_br %g{k}, ^p{k}, {nxt}
^p{k}:
  cf.br ^in{k}(%i{k} : {T})
^in{k}(%j{k}: {T}):
  %h{k} = arith.cmpi slt, %j{k}, %m : {T}
  cf.cond_br %h{k}, ^b{k}, ^l{k}
^b{k}:
  %u{k} = arith.addi %j{k}, %c1 : {T}
  cf.br ^in{k}(%u{k} : {T})
^l{k}:
  %v{k} = arith.addi %j{k}, %c1 overflow<nsw> : {T}
  cf.br ^o{k}(%v{k} : {T})
"""
        else:                   # step j - i + 1
            body += f"""^o{k}(%i{k}: {T}):
  %g{k} = arith.cmpi slt, %i{k}, %n : {T}
  cf.cond_br %g{k}, ^p{k}, {nxt}
^p{k}:
  cf.br ^in{k}(%i{k} : {T})
^in{k}(%j{k}: {T}):
  %h{k} = arith.cmpi slt, %j{k}, %m : {T}
  cf.cond_br %h{k}, ^b{k}, ^l{k}
^b{k}:
  %d{k} = arith.subi %j{k}, %i{k} overflow<nsw> : {T}
  %s{k} = arith.addi %d{k}, %c1 overflow<nsw> : {T}
  %u{k} = arith.addi %j{k}, %s{k} overflow<nsw> : {T}
  cf.br ^in{k}(%u{k} : {T})
^l{k}:
  %v{k} = arith.addi %i{k}, %c1 : {T}
  cf.br ^o{k}(%v{k} : {T})
"""
    body += "^x:\n  return\n"
    return fn(name, ["n", "m"], body)
for K in (1, 3, 4, 5, 6):
    out.append(chain(f"b_jump_x{K}", K, "jump"))
for K in (3, 4, 5, 6):
    out.append(chain(f"b_distance_x{K}", K, "distance"))
print("\n".join(out))
