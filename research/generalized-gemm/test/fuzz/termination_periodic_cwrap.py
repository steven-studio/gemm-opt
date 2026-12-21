#!/usr/bin/env python3
"""T2p (docs/GENERALIZED_GEMM_G2B_P1.md), the piecewise loop of gen_loops.py alone: for
`i = 0; while (i <s n) i += (i even ? a : b)`, wrapping, which n diverge, and how many
states violate strict descent of c^-1 * (T - y(i)) for four choices of the target T.

This is a model in Python of the loop, written from the MLIR text: it is not the project's
importer, evaluator or checker, and what it prints is evidence about the derivation only.
No argument; exhaustive at i8 and i4, well under a second.
"""
import sys
def S(v,W): v&=(1<<W)-1; return v-(1<<W) if v>>(W-1) else v
def step(x,a,b,W): return (x+(a if x%2==0 else b))&((1<<W)-1)   # remsi x,2==0 <=> low bit 0
def run(n,a,b,W,x=0):
    seen=set(); k=0
    while S(x,W)<n:
        if x in seen: return None
        seen.add(x); x=step(x,a,b,W); k+=1
    return k
def inv(c,W): return pow(c,-1,1<<W)
def y(x,d0,d1,W): return (x+(d1 if x&1 else d0))&((1<<W)-1)
def check(a,b,W,target):   # O5 over ALL states x (no invariant), all n; guard x<s n
    M=1<<W
    if (a+b)%2 or a%2==0 or b%2==0: return "n/a"
    out=[]
    for c in {((a+b)//2)%M, ((a+b)//2+M//2)%M}:
        if c%2==0: out.append((c,"even c")); continue
        d0,d1=0,(c-a)%M            # delta(odd)-delta(even)+a = c
        assert (d0-d1+b-c)%M==0
        bad=0
        for nn in range(-M//2,M//2):
            n=nn&(M-1)
            T={"y(n)":y(n,d0,d1,W),"n":n,"0":0,"y(0)":y(0,d0,d1,W)}[target]
            for x in range(M):
                if S(x,W)<nn:
                    R=inv(c,W)*(T-y(x,d0,d1,W))%M
                    x2=step(x,a,b,W)
                    if S(x2,W)<nn:  # 'continues' premise
                        R2=inv(c,W)*(T-y(x2,d0,d1,W))%M
                        if not R2<R: bad+=1
        out.append((c,inv(c,W),d1,bad))
    return out
for W in (8,4):
    M=1<<W
    div=[n for n in range(-M//2,M//2) if run(n,3,7,W) is None]
    print(f"W={W} c_wrap(3,7): diverging n from i=0: {div}; max steps {max(run(n,3,7,W) for n in range(-M//2,M//2))}")
    for t in ("y(n)","n","0","y(0)"):
        print(f"  target {t}: (c, c^-1, delta_odd, O5 violations) = {check(3,7,W,t)}")
# T1 rank n-i at width W+2 under scope n<=N: first N with a violation, and the violating state
W=8
for N in (121,122):
    v=[(x,n) for n in range(-128,N+1) for x in range(256) if S(x,W)<n and S(step(x,3,7,W),W)<n and not (n-S(step(x,3,7,W),W))%1024 < (n-S(x,W))%1024]
    print(f"T1 n-i, scope n<={N}: violations {len(v)}", v[:4])
# other step pairs
for a,b in ((1,3),(3,5),(1,5),(5,7),(3,3),(1,7),(2,6),(3,6)):
    div=[n for n in range(-128,128) if run(n,a,b,8) is None]
    print(f"steps +{a}/+{b}: diverging n count {len(div)}; y(n)-target: {check(a,b,8,'y(n)')}")
