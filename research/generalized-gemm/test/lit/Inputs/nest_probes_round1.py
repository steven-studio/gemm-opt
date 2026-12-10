#!/usr/bin/env python3
"""Probes for the termination proposer, round 1: nested and multi-variable loops (cf), at one
width: nest_probes_round1.py <width>. Not part of a CTest; termination_probe_measure.py
measures them and termination_exhaustive.py takes them as --catalogue
(docs/GENERALIZED_GEMM_G2A.md, "Invariant candidates for nests")."""
import sys
W = int(sys.argv[1]) if len(sys.argv) > 1 else 8
T = f"i{W}"
H = f"""  %c0 = arith.constant 0 : {T}
  %c1 = arith.constant 1 : {T}
  %c2 = arith.constant 2 : {T}
"""
def nest(name, params, jinit, jcmp, jupd, iupd="  %v = arith.addi %i, %c1 : {T}", iinit="%c0", icmp="slt, %i, %n", pre="", extra_h=""):
    args = ", ".join(f"%{p}: {T}" for p in params)
    return f"""func.func @{name}({args}) {{
{H}{extra_h}  cf.br ^o({iinit} : {T})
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
{iupd.replace('{T}', T)}
  cf.br ^o(%v : {T})
^x:
  return
}}
"""
inc = f"  %u = arith.addi %j, %c1 : {T}"
dec = f"  %u = arith.subi %j, %c1 : {T}"
out = []
# P01 inner bound is the outer counter
out.append(nest("p01_tri_up", ["n"], "%c0", "slt, %j, %i", inc))
# P02 downward triangle
out.append(nest("p02_tri_down", ["n"], "%i", "sgt, %j, %c0", dec, iinit="%n", icmp="sgt, %i, %c0", iupd="  %v = arith.subi %i, %c1 : {T}"))
# P10 inner bound n - i, recomputed in the header
out.append(nest("p10_shrinking", ["n"], "%c0", "slt, %j, %d", inc, pre=f"  %d = arith.subi %n, %i : {T}\n"))
# P11 inner step is the outer counter (starts at 1)
out.append(nest("p11_step_outer_nsw", ["n"], "%n", "sgt, %j, %c0", f"  %u = arith.subi %j, %i overflow<nsw> : {T}", iinit="%c1"))
# P13 inner step is i + 1, a value computed before the inner loop
out.append(nest("p13_step_derived_nsw", ["n", "m"], "%c0", "slt, %j, %m", f"  %u = arith.addi %j, %s overflow<nsw> : {T}", pre=f"  %s = arith.addi %i, %c1 overflow<nsw> : {T}\n"))
# P16 bubble: i from n down to 2, j < i - 1
out.append(nest("p16_bubble", ["n"], "%c0", "slt, %j, %d", inc, iinit="%n", icmp="sgt, %i, %c1", iupd="  %v = arith.subi %i, %c1 : {T}", pre=f"  %d = arith.subi %i, %c1 : {T}\n"))
# P20 window [i, i + w)
out.append(nest("p20_window_nsw", ["n", "w"], "%i", "slt, %j, %e", inc, pre=f"  %e = arith.addi %i, %w overflow<nsw> : {T}\n"))
# P26 inner counts down from m to the outer counter
out.append(nest("p26_down_to_outer", ["n", "m"], "%m", "sgt, %j, %i", dec))
# P05 outer counter jumps past the inner counter's last value
out.append(nest("p05_jump_nsw", ["n", "m"], "%i", "slt, %j, %m", inc, iupd="  %v = arith.addi %j, %c1 overflow<nsw> : {T}"))
# P37 outer advances by the inner trip count plus one
out.append(nest("p37_advance_nsw", ["n", "m"], "%c0", "slt, %j, %m", inc, iupd="  %t = arith.addi %i, %j overflow<nsw> : {T}\n  %v = arith.addi %t, %c1 overflow<nsw> : {T}"))
# P40 inner bound 2*i, inner step 2
out.append(nest("p40_scaled_nsw", ["n"], "%c0", "slt, %j, %d", f"  %u = arith.addi %j, %c2 overflow<nsw> : {T}", pre=f"  %d = arith.muli %i, %c2 overflow<nsw> : {T}\n"))

# Two loop-carried variables in the nest.
def two(name, params, body):
    args = ", ".join(f"%{p}: {T}" for p in params)
    return f"func.func @{name}({args}) {{\n{H}{body}}}\n"
# P03 inner counter is not reset
out.append(two("p03_carried_inner", ["n"], f"""  cf.br ^o(%c0, %c0 : {T}, {T})
^o(%i: {T}, %j0: {T}):
  %g = arith.cmpi slt, %i, %n : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%j0 : {T})
^in(%j: {T}):
  %h = arith.cmpi slt, %j, %i : {T}
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %c1 : {T}
  cf.br ^in(%u : {T})
^l:
  %v = arith.addi %i, %c1 : {T}
  cf.br ^o(%v, %j : {T}, {T})
^x:
  return
"""))
# P04 the inner loop also steps the outer counter
out.append(two("p04_inner_steps_outer_nsw", ["n", "m"], f"""  cf.br ^o(%c0 : {T})
^o(%i0: {T}):
  %g = arith.cmpi slt, %i0, %n : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%i0, %c0 : {T}, {T})
^in(%i: {T}, %j: {T}):
  %h = arith.cmpi slt, %j, %m : {T}
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %c1 : {T}
  %w = arith.addi %i, %c1 overflow<nsw> : {T}
  cf.br ^in(%w, %u : {T}, {T})
^l:
  %v = arith.addi %i, %c1 overflow<nsw> : {T}
  cf.br ^o(%v : {T})
^x:
  return
"""))
# P09 the inner loop starts where the previous outer iteration stood
out.append(two("p09_lo_chase", ["n"], f"""  cf.br ^o(%c0, %c0 : {T}, {T})
^o(%i: {T}, %lo: {T}):
  %g = arith.cmpi slt, %i, %n : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%lo : {T})
^in(%j: {T}):
  %h = arith.cmpi slt, %j, %i : {T}
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %c1 : {T}
  cf.br ^in(%u : {T})
^l:
  %v = arith.addi %i, %c1 : {T}
  cf.br ^o(%v, %i : {T}, {T})
^x:
  return
"""))
# P06 j == 2*i holds, and only that makes j grow
out.append(two("p06_double_nsw", ["n"], f"""  cf.br ^h(%c0, %c0 : {T}, {T})
^h(%i: {T}, %j: {T}):
  %g = arith.cmpi slt, %j, %n : {T}
  cf.cond_br %g, ^b, ^x
^b:
  %p = arith.addi %i, %c1 overflow<nsw> : {T}
  %q = arith.muli %p, %c2 overflow<nsw> : {T}
  cf.br ^h(%p, %q : {T}, {T})
^x:
  return
"""))
# P07 j == i + k holds, and only that makes j grow
out.append(two("p07_offset_nsw", ["n", "k"], f"""  cf.br ^h(%c0, %k : {T}, {T})
^h(%i: {T}, %j: {T}):
  %g = arith.cmpi slt, %j, %n : {T}
  cf.cond_br %g, ^b, ^x
^b:
  %p = arith.addi %i, %c1 overflow<nsw> : {T}
  %q = arith.addi %p, %k overflow<nsw> : {T}
  cf.br ^h(%p, %q : {T}, {T})
^x:
  return
"""))
# P07n the same coupling, nested: the inner loop runs to j, the outer one to n on j
out.append(two("p07n_offset_nested_nsw", ["n", "k"], f"""  cf.br ^o(%c0, %k : {T}, {T})
^o(%i: {T}, %j: {T}):
  %g = arith.cmpi slt, %j, %n : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%c0 : {T})
^in(%t: {T}):
  %h = arith.cmpi slt, %t, %j : {T}
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %t, %c1 : {T}
  cf.br ^in(%u : {T})
^l:
  %p = arith.addi %i, %c1 overflow<nsw> : {T}
  %q = arith.addi %p, %k overflow<nsw> : {T}
  cf.br ^o(%p, %q : {T}, {T})
^x:
  return
"""))
# P08 difference j - i == k kept by stepping both; the guard is on j, the step on i's side
out.append(two("p08_sum_nsw", ["n"], f"""  cf.br ^h(%n, %c0 : {T}, {T})
^h(%x: {T}, %y: {T}):
  %g = arith.cmpi slt, %y, %n : {T}
  cf.cond_br %g, ^b, ^e
^b:
  %p = arith.subi %x, %c1 overflow<nsw> : {T}
  %q = arith.subi %n, %p overflow<nsw> : {T}
  cf.br ^h(%p, %q : {T}, {T})
^e:
  return
"""))
# P14 subtractive gcd
out.append(two("p14_gcd", ["a", "b"], f"""  %pa = arith.cmpi sgt, %a, %c0 : {T}
  %pb = arith.cmpi sgt, %b, %c0 : {T}
  %ok = arith.andi %pa, %pb : i1
  cf.cond_br %ok, ^s, ^e
^s:
  cf.br ^h(%a, %b : {T}, {T})
^h(%x: {T}, %y: {T}):
  %g = arith.cmpi ne, %x, %y : {T}
  cf.cond_br %g, ^b, ^e
^b:
  %big = arith.cmpi sgt, %x, %y : {T}
  cf.cond_br %big, ^t, ^f
^t:
  %d = arith.subi %x, %y : {T}
  cf.br ^h(%d, %y : {T}, {T})
^f:
  %r = arith.subi %y, %x : {T}
  cf.br ^h(%x, %r : {T}, {T})
^e:
  return
"""))
# P18 three levels, each bounded by the one outside
out.append(two("p18_tri3", ["n"], f"""  cf.br ^a(%c0 : {T})
^a(%i: {T}):
  %g = arith.cmpi slt, %i, %n : {T}
  cf.cond_br %g, ^ap, ^x
^ap:
  cf.br ^bh(%c0 : {T})
^bh(%j: {T}):
  %h = arith.cmpi slt, %j, %i : {T}
  cf.cond_br %h, ^bp, ^al
^bp:
  cf.br ^ch(%c0 : {T})
^ch(%k: {T}):
  %f = arith.cmpi slt, %k, %j : {T}
  cf.cond_br %f, ^cb, ^bl
^cb:
  %u = arith.addi %k, %c1 : {T}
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
# P22 early exit from the inner loop
out.append(two("p22_break", ["n", "m"], f"""  cf.br ^o(%c0 : {T})
^o(%i: {T}):
  %g = arith.cmpi slt, %i, %n : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%c0 : {T})
^in(%j: {T}):
  %h = arith.cmpi slt, %j, %m : {T}
  cf.cond_br %h, ^b, ^l
^b:
  %hit = arith.cmpi eq, %j, %i : {T}
  cf.cond_br %hit, ^l, ^c
^c:
  %u = arith.addi %j, %c1 : {T}
  cf.br ^in(%u : {T})
^l:
  %v = arith.addi %i, %c1 : {T}
  cf.br ^o(%v : {T})
^x:
  return
"""))
# P34 do-while inner loop, and the outer counter takes its last value
out.append(two("p34_dowhile_nsw", ["n", "m"], f"""  cf.br ^o(%c0 : {T})
^o(%i: {T}):
  %g = arith.cmpi slt, %i, %n : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%i : {T})
^in(%j: {T}):
  %u = arith.addi %j, %c1 overflow<nsw> : {T}
  %h = arith.cmpi slt, %u, %m : {T}
  cf.cond_br %h, ^in(%u : {T}), ^l
^l:
  cf.br ^o(%u : {T})
^x:
  return
"""))
# P38 outer advances by what the inner loop left of m, plus one; m >= 0 at entry
out.append(two("p38_remaining_nsw", ["n", "m"], f"""  %ok = arith.cmpi sge, %m, %c0 : {T}
  cf.cond_br %ok, ^s, ^x
^s:
  cf.br ^o(%c0 : {T})
^o(%i: {T}):
  %g = arith.cmpi slt, %i, %n : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%c0 : {T})
^in(%j: {T}):
  %h = arith.cmpi slt, %j, %i : {T}
  %h2 = arith.cmpi slt, %j, %m : {T}
  %hh = arith.andi %h, %h2 : i1
  cf.cond_br %hh, ^b, ^l
^b:
  %u = arith.addi %j, %c1 : {T}
  cf.br ^in(%u : {T})
^l:
  %r = arith.subi %m, %j overflow<nsw> : {T}
  %t = arith.addi %i, %r overflow<nsw> : {T}
  %v = arith.addi %t, %c1 overflow<nsw> : {T}
  cf.br ^o(%v : {T})
^x:
  return
"""))
# P41 the inner loop's step is a state the outer loop doubles (starts at 1)
out.append(two("p41_step_state_nsw", ["n", "m"], f"""  cf.br ^o(%c0, %c1 : {T}, {T})
^o(%i: {T}, %s: {T}):
  %g = arith.cmpi slt, %i, %n : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%c0 : {T})
^in(%j: {T}):
  %h = arith.cmpi slt, %j, %m : {T}
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %s overflow<nsw> : {T}
  cf.br ^in(%u : {T})
^l:
  %v = arith.addi %i, %c1 : {T}
  %s2 = arith.muli %s, %c2 overflow<nsw> : {T}
  cf.br ^o(%v, %s2 : {T}, {T})
^x:
  return
"""))
# P42 the outer loop's step is the inner loop's trip count, which is at least one
out.append(two("p42_outer_step_from_inner_nsw", ["n", "m"], f"""  %ok = arith.cmpi sgt, %m, %c0 : {T}
  cf.cond_br %ok, ^s, ^x
^s:
  cf.br ^o(%c0 : {T})
^o(%i: {T}):
  %g = arith.cmpi slt, %i, %n : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%c0 : {T})
^in(%j: {T}):
  %h = arith.cmpi slt, %j, %m : {T}
  cf.cond_br %h, ^b, ^l
^b:
  %u = arith.addi %j, %c1 : {T}
  cf.br ^in(%u : {T})
^l:
  %v = arith.addi %i, %j overflow<nsw> : {T}
  cf.br ^o(%v : {T})
^x:
  return
"""))
# P43 two counters approach each other inside an outer loop that widens the gap's start
out.append(two("p43_converge", ["n"], f"""  cf.br ^o(%c0 : {T})
^o(%i: {T}):
  %g = arith.cmpi slt, %i, %n : {T}
  cf.cond_br %g, ^pre, ^x
^pre:
  cf.br ^in(%c0, %i : {T}, {T})
^in(%a: {T}, %b: {T}):
  %h = arith.cmpi slt, %a, %b : {T}
  cf.cond_br %h, ^bb, ^l
^bb:
  %a2 = arith.addi %a, %c1 : {T}
  %b2 = arith.subi %b, %c1 : {T}
  cf.br ^in(%a2, %b2 : {T}, {T})
^l:
  %v = arith.addi %i, %c1 : {T}
  cf.br ^o(%v : {T})
^x:
  return
"""))
# P44 inner loop runs while j*2 < i (a product in the guard)
out.append(nest("p44_half_nsw", ["n"], "%c0", "slt, %d, %i", f"  %u = arith.addi %j, %c1 overflow<nsw> : {T}\n  %d2 = arith.muli %u, %c2 overflow<nsw> : {T}", pre="").replace("^in(%j: "+T+"):", "^in(%j: "+T+"):\n  %d = arith.muli %j, %c2 overflow<nsw> : "+T))
print("\n".join(out))
