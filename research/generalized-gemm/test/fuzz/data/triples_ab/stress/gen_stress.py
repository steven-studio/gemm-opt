#!/usr/bin/env python3
"""Writes multi_var.mlir: one header carrying N = 4, 6, 8 loop-carried i8 variables.
v0 counts up to t = the sum of the budgets' starts; each step takes one from the first
budget that is not 0, and stalls when all are 0.  The invariant that kills the stall is the
sum of all N variables == t, which neither pairs nor triples can state (N >= 4)."""
import os
out = []
for n in (4, 6, 8):
    ty = ", ".join(["i8"] * n)
    L = [f"func.func @multi_var_{n}(%n: i8, %k: i8) {{", "  %c0 = arith.constant 0 : i8", "  %c1 = arith.constant 1 : i8"]
    inits = ["%k" if i % 2 else "%n" for i in range(n - 1)]
    t = inits[0]
    for i, v in enumerate(inits[1:]):
        L.append(f"  %t{i} = arith.addi {t}, {v} : i8"); t = f"%t{i}"
    L.append(f"  cf.br ^h(%c0, {', '.join(inits)} : {ty})")
    vs = [f"%v{i}" for i in range(n)]
    L.append(f"^h({', '.join(v + ': i8' for v in vs)}):")
    L += [f"  %g = arith.cmpi ult, %v0, {t} : i8", "  cf.cond_br %g, ^try1, ^x"]
    for i in range(1, n):
        nxt = f"^try{i+1}" if i + 1 < n else "^stall"
        L += [f"^try{i}:", f"  %p{i} = arith.cmpi ne, %v{i}, %c0 : i8", f"  cf.cond_br %p{i}, ^step{i}, {nxt}",
              f"^step{i}:", f"  %a{i} = arith.addi %v0, %c1 : i8", f"  %d{i} = arith.subi %v{i}, %c1 : i8"]
        args = [f"%a{i}"] + [f"%d{i}" if j == i else vs[j] for j in range(1, n)]
        L.append(f"  cf.br ^h({', '.join(args)} : {ty})")
    L += ["^stall:", f"  cf.br ^h({', '.join(vs)} : {ty})", "^x:", "  return", "}"]
    out += L
open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "multi_var.mlir"), "w").write("\n".join(out) + "\n")
