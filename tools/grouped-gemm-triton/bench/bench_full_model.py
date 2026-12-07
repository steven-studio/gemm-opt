#!/usr/bin/env python3
"""Qwen1.5-MoE-A2.7B decoder forward pass with the routed-MoE block of every layer replaced by
Loop / Dyn-Pad / CP (the implementations of bench_moe_real.py, unchanged), fp32 IEEE.

  .venv-moe/bin/python bench_full_model.py [--parts A,B] [--tokens 1,32,128,512]
                       [--stack-layers K] [--warmup 10] [--rounds 5] [--iters 10]

Why two parts (8 GB VRAM). The full model is 28,631,568,384 bytes as stored in bf16
(model.safetensors.index.json total_size); the routed experts alone are
24 x 60 x 3 x 2048 x 1408 = 12.46e9 parameters. It cannot be resident on an 8 GB GPU in any
floating-point format, so:

  Part B  (true end-to-end, truncated depth): embedding + the first K real decoder layers,
          every weight resident on the GPU for the whole measurement, one forward pass per
          sample (eager: one CUDA-event span; graph: the whole K-layer forward captured as one
          CUDA graph). K is the largest that fits; the output is checked against transformers'
          own Qwen2MoeModel (K layers, CPU, fp32).
  Part A  (all 24 layers, per-layer sweep): the layers are loaded one at a time (weights
          resident while that layer is measured; loading is outside every timed region); the
          input of layer l is the real output of layer l-1 (propagated with Loop, the
          PyTorch-native path). Reported total = front (embedding + RoPE table) + sum over the
          24 layers of the per-layer median + final RMSNorm (+ lm_head separately). This is a
          sum of medians of separately measured layers, NOT one end-to-end forward.

Kept in PyTorch for every variant (identical code): embedding (bf16 table on the GPU, gathered
then cast to fp32: exact), RMSNorm, self-attention (q/k/v with bias, RoPE, causal
F.scaled_dot_product_attention), router (Layer.router of bench_moe_real.py) and the shared
expert with its sigmoid gate (Layer.shared). Variants of the MLP block:
  Loop     LoopNoSync               every expert on every token, dense gate matrix
  Dyn-Pad  PaddedCublas(static=0)   capacity max_p M_p read back (eager); under a graph the
                                    capacity of the measured routing, per layer (an oracle)
  CP       OursNoSync               the generated padding-free kernels, no host readback
  base_anr     attention + norms + router (router output discarded), no MLP output
  base_shared  attention + norms + router + shared expert, no routed experts
Causality: the hidden states of the first N tokens do not depend on later tokens, so the
N-token inputs are prefixes of one 512-token WikiText-2 sequence.
"""

import argparse
import csv
import json
import math
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import bench_moe_real as bmr  # noqa: E402
from bench_moe_real import (DEV, WIKITEXT, Layer, LoopNoSync, OursNoSync, PaddedCublas,  # noqa: E402
                            describe, fetch, generate_kernels, read_spec, reference, rms_norm)

REPO = "Qwen/Qwen1.5-MoE-A2.7B"
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
MOE = ("loop", "dynpad", "cp")
VARIANTS = MOE + ("base_anr", "base_shared")
LABEL = {"loop": "Loop", "dynpad": "Dyn-Pad", "cp": "CP (Ours)", "base_anr": "Attn+Norm+Router",
         "base_shared": "Attn+Norm+Router+Shared"}
CHECK_TOL = 1e-3


class Shards:
    """get_tensor over the safetensors shards of the index."""

    def __init__(self, wmap):
        from safetensors import safe_open
        self.wmap, self.open, self.safe_open = wmap, {}, safe_open

    def get_tensor(self, k):
        s = self.wmap[k]
        if s not in self.open:
            self.open[s] = self.safe_open(fetch(REPO, s), framework="pt")
        return self.open[s].get_tensor(k)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class Front:
    """Embedding (bf16 table on the GPU, cast to fp32 after the gather) and the RoPE table."""

    def __init__(self, T, cfg):
        self.emb = T.get_tensor("model.embed_tokens.weight").to(DEV)
        hd = cfg["hidden_size"] // cfg["num_attention_heads"]
        self.inv = (1.0 / (float(cfg["rope_theta"]) ** (torch.arange(0, hd, 2, dtype=torch.int64).float() / hd))).to(DEV)

    def __call__(self, ids):
        h = self.emb[ids].float()
        fr = torch.outer(torch.arange(ids.numel(), device=DEV, dtype=torch.float32), self.inv)
        e = torch.cat((fr, fr), dim=-1)
        return h, e.cos(), e.sin()


class Decoder:
    """One Qwen2MoeDecoderLayer: attention part here, MLP block from bench_moe_real.Layer."""

    def __init__(self, T, cfg, spec, kernels):
        l = spec.layer
        p = f"model.layers.{l}."
        g = lambda k: T.get_tensor(p + k).float().to(DEV)  # noqa: E731
        self.wq, self.bq = g("self_attn.q_proj.weight"), g("self_attn.q_proj.bias")
        self.wk, self.bk = g("self_attn.k_proj.weight"), g("self_attn.k_proj.bias")
        self.wv, self.bv = g("self_attn.v_proj.weight"), g("self_attn.v_proj.bias")
        self.wo = g("self_attn.o_proj.weight")
        self.n_in, self.n_post = g("input_layernorm.weight"), g("post_attention_layernorm.weight")
        self.eps = cfg["rms_norm_eps"]
        self.nh = cfg["num_attention_heads"]
        self.nkv = cfg.get("num_key_value_heads", self.nh)
        self.moe = Layer(spec, T, seed=2026, zipf_s=1.2)
        self.impl = {"loop": LoopNoSync(self.moe), "dynpad": PaddedCublas(self.moe, False),
                     "cp": OursNoSync(self.moe, *kernels)}

    def tensors(self):
        m = self.moe
        return [self.wq, self.bq, self.wk, self.bk, self.wv, self.bv, self.wo, self.n_in, self.n_post,
                m.wg, m.wu, m.wd, m.wr_real, m.sg, m.su, m.sd] + ([m.sgate] if m.sgate is not None else [])

    def attn(self, x, cos, sin):
        S, d = x.shape
        hd = d // self.nh
        q = F.linear(x, self.wq, self.bq).view(S, self.nh, hd).transpose(0, 1)
        k = F.linear(x, self.wk, self.bk).view(S, self.nkv, hd).transpose(0, 1)
        v = F.linear(x, self.wv, self.bv).view(S, self.nkv, hd).transpose(0, 1)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        if self.nkv != self.nh:
            k, v = k.repeat_interleave(self.nh // self.nkv, 0), v.repeat_interleave(self.nh // self.nkv, 0)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return F.linear(o.transpose(0, 1).reshape(S, d), self.wo)

    def mlp(self, variant, m):
        if variant in MOE:
            return self.impl[variant].run(m, lambda: None)
        self.moe.router(m)                         # executed, output discarded
        if variant == "base_anr":
            return None
        return self.moe.shared(m, torch.zeros(m.shape[0], self.moe.d, device=DEV))

    def __call__(self, variant, h, cos, sin, keep=None):
        h = h + self.attn(rms_norm(h, self.n_in, self.eps), cos, sin)
        m = rms_norm(h, self.n_post, self.eps)
        if keep is not None:
            keep.append(m)
        y = self.mlp(variant, m)
        return h if y is None else h + y


# ---------------------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------------------

def stats(v):
    q = statistics.quantiles(v, n=4, method="inclusive")
    return {"median": statistics.median(v), "p25": q[0], "p75": q[2], "samples": len(v)}


def time_eager(fns, a):
    """fns: {name: closure}. Warm-up, then a.rounds interleaved rounds (rotated order) x a.iters."""
    for f in fns.values():
        for _ in range(a.warmup):
            f()
    torch.cuda.synchronize()
    names = list(fns)
    dev, wall = {n: [] for n in names}, {n: [] for n in names}
    for r in range(a.rounds):
        s = r % len(names)
        for n in names[s:] + names[:s]:
            for _ in range(a.iters):
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                t0 = time.perf_counter()
                e0.record()
                fns[n]()
                e1.record()
                e1.synchronize()
                wall[n].append((time.perf_counter() - t0) * 1e3)
                dev[n].append(e0.elapsed_time(e1))
    return {n: {**stats(dev[n]), "wall_median": statistics.median(wall[n])} for n in names}


def time_graph(f, a, before_capture=None, after_capture=None):
    """Capture f once, a.warmup replays, a.rounds * a.iters timed replays. Returns stats and the
    graph's static output (valid after the last replay)."""
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    if before_capture:
        before_capture()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = f()
    if after_capture:
        after_capture()
    for _ in range(a.warmup):
        g.replay()
    torch.cuda.synchronize()
    dev, wall = [], []
    for _ in range(a.rounds * a.iters):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        e0.record()
        g.replay()
        e1.record()
        e1.synchronize()
        wall.append((time.perf_counter() - t0) * 1e3)
        dev.append(e0.elapsed_time(e1))
    return {**stats(dev), "wall_median": statistics.median(wall)}, out, g


class Mem:
    def __init__(self):
        self.min_free = None
        self.total = torch.cuda.mem_get_info()[1]

    def sample(self):
        f = torch.cuda.mem_get_info()[0]
        self.min_free = f if self.min_free is None else min(self.min_free, f)

    def report(self):
        return {"torch_max_allocated_gib": torch.cuda.max_memory_allocated() / 2 ** 30,
                "torch_max_reserved_gib": torch.cuda.max_memory_reserved() / 2 ** 30,
                "device_used_peak_sampled_gib": (self.total - self.min_free) / 2 ** 30,
                "device_total_gib": self.total / 2 ** 30}


def caps_of(dec, m):
    topi, _ = dec.moe.router(m)
    return int(torch.bincount(topi.reshape(-1), minlength=dec.moe.E).max())


def set_caps(decs, caps):
    for d, c in zip(decs, caps):
        d.impl["dynpad"].cap = c


def flags(decs):
    return [bool(d.impl["cp"].flag.item()) for d in decs if d.impl["cp"].flag is not None]


# ---------------------------------------------------------------------------------------
# Part B: K-layer resident stack, one forward pass per sample
# ---------------------------------------------------------------------------------------

def hf_reference(snap, T, wmap, K, ids):
    """transformers Qwen2MoeModel with K layers, CPU fp32: output of layers[K-1]."""
    from transformers import AutoConfig, Qwen2MoeModel
    c = AutoConfig.from_pretrained(snap)
    c.num_hidden_layers = K
    m = Qwen2MoeModel(c).float().eval()
    sd = {"embed_tokens.weight": T.get_tensor("model.embed_tokens.weight").float()}
    for k in wmap:
        if k.startswith("model.layers.") and int(k.split(".")[2]) < K and ".mlp.experts." not in k:
            sd[k[len("model."):]] = T.get_tensor(k).float()
    E = c.num_experts
    for l in range(K):
        get = lambda e, n: T.get_tensor(f"model.layers.{l}.mlp.experts.{e}.{n}.weight").float()  # noqa: E731
        sd[f"layers.{l}.mlp.experts.gate_up_proj"] = torch.stack(
            [torch.cat((get(e, "gate_proj"), get(e, "up_proj")), 0) for e in range(E)])
        sd[f"layers.{l}.mlp.experts.down_proj"] = torch.stack([get(e, "down_proj") for e in range(E)])
    res = m.load_state_dict(sd, strict=False)
    del sd
    cap = {}
    m.layers[K - 1].register_forward_hook(
        lambda mod, a, o: cap.__setitem__("out", (o[0] if isinstance(o, tuple) else o).detach().clone()))
    with torch.no_grad():
        m(input_ids=ids[None])
    info = {"class": type(m.layers[K - 1].mlp).__name__, "missing": list(res.missing_keys),
            "unexpected": list(res.unexpected_keys), "attn_implementation": c._attn_implementation}
    del m
    return cap["out"][0], info


def part_b(a, cfg, wmap, T, snap, kernels, ids_all, log):
    K = a.stack_layers
    t0 = time.time()
    ref, info = hf_reference(snap, T, wmap, K, ids_all)
    log(f"[B] transformers reference ({K} layers, CPU fp32, {info['class']}, attn {info['attn_implementation']}): "
        f"missing {info['missing']} unexpected {info['unexpected']}; {time.time() - t0:.1f} s")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    mem = Mem()
    front = Front(T, cfg)
    decs = [Decoder(T, cfg, read_spec("qwen", REPO, l, cfg, set(wmap)), kernels) for l in range(K)]
    wts = [front.emb, front.inv] + [t for d in decs for t in d.tensors()]
    assert all(t.is_cuda for t in wts)
    wbytes = sum(t.numel() * t.element_size() for t in wts)
    mem.sample()
    log(f"[B] resident on {torch.cuda.get_device_name()}: embedding (bf16) + {K} decoder layers (fp32) = "
        f"{wbytes / 2 ** 30:.3f} GiB in {len(wts)} tensors, all is_cuda; allocated {torch.cuda.memory_allocated() / 2 ** 30:.3f} GiB, "
        f"free {torch.cuda.mem_get_info()[0] / 2 ** 30:.3f} GiB")

    def forward(variant, ids, keep=None):
        h, cos, sin = front(ids)
        for d in decs:
            h = d(variant, h, cos, sin, keep)
        return h

    rows, checks = [], []
    for N in a.tokens:
        ids = ids_all[:N].to(DEV)
        keep = []
        with torch.no_grad():
            out_loop = forward("loop", ids, keep)
        caps = [caps_of(d, m) for d, m in zip(decs, keep)]
        del keep
        r_hf = ref[:N].to(DEV)
        scale = r_hf.abs().max().item()
        outs = {}
        for v in MOE:
            outs[v] = forward(v, ids)
            torch.cuda.synchronize()
        fl = flags(decs)
        c = {"N": N, "caps": caps, "scale": scale, "cp_guard_flags": fl}
        for v in MOE:
            c[f"{v}_vs_hf"] = (outs[v] - r_hf).abs().max().item()
            c[f"{v}_vs_loop"] = (outs[v] - out_loop).abs().max().item()
        del outs
        log(f"[B N={N:4d}] caps {caps}; max|out| {scale:.3e}; vs transformers: " +
            " ".join(f"{LABEL[v]}={c[v + '_vs_hf']:.3e}" for v in MOE) + "; vs Loop: " +
            " ".join(f"{LABEL[v]}={c[v + '_vs_loop']:.3e}" for v in MOE) + f"; CP guard flags {fl}")
        fns = {v: (lambda v=v: forward(v, ids)) for v in VARIANTS}
        with torch.no_grad():
            eg = time_eager(fns, a)
        mem.sample()
        for v in VARIANTS:
            rows.append({"part": "B", "mode": "eager", "N": N, "variant": v, "layers": K, **eg[v]})
        gres = {}
        for v in VARIANTS:
            st, out, g = time_graph(fns[v], a, before_capture=(lambda: set_caps(decs, caps)) if v == "dynpad" else None,
                                    after_capture=(lambda: set_caps(decs, [None] * K)) if v == "dynpad" else None)
            mem.sample()
            if v in MOE:
                c[f"graph_{v}_vs_loop"] = (out - out_loop).abs().max().item()
            if v == "cp":
                c["graph_cp_guard_flags"] = flags(decs)
            gres[v] = st
            rows.append({"part": "B", "mode": "graph", "N": N, "variant": v, "layers": K, **st})
            del out, g
            torch.cuda.empty_cache()
        c["pass"] = (all(c[f"{v}_vs_loop"] < CHECK_TOL for v in MOE) and
                     all(c[f"graph_{v}_vs_loop"] < CHECK_TOL for v in MOE) and
                     not any(fl) and not any(c["graph_cp_guard_flags"]))
        checks.append(c)
        log(f"[B N={N:4d}] eager ms " + " ".join(f"{v}={eg[v]['median']:.3f}" for v in VARIANTS) +
            " | graph ms " + " ".join(f"{v}={gres[v]['median']:.3f}" for v in VARIANTS) +
            f" | graph vs Loop(eager) " + " ".join(f"{v}={c['graph_' + v + '_vs_loop']:.1e}" for v in MOE))
        del out_loop, r_hf
        torch.cuda.empty_cache()
    m = mem.report()
    m["weights_gib"] = wbytes / 2 ** 30
    log(f"[B] VRAM: {json.dumps(m)}")
    del decs, front
    torch.cuda.empty_cache()
    return rows, checks, m


# ---------------------------------------------------------------------------------------
# Part A: all 24 layers, one at a time
# ---------------------------------------------------------------------------------------

def part_a(a, cfg, wmap, T, kernels, ids_all, log):
    L = cfg["num_hidden_layers"]
    layers = range(L) if a.a_layers is None else [int(x) for x in a.a_layers.split(",")]
    torch.cuda.reset_peak_memory_stats()
    mem = Mem()
    nmax = max(a.tokens)
    front = Front(T, cfg)
    ids = ids_all[:nmax].to(DEV)
    with torch.no_grad():
        h, cos_all, sin_all = front(ids)
    rows, checks, per_layer = [], [], []
    # front: embedding + RoPE table
    for N in a.tokens:
        idn = ids[:N].clone()
        f = {"front": (lambda idn=idn: front(idn))}
        rows.append({"part": "A", "mode": "eager", "N": N, "variant": "front", "layer": "", **time_eager(f, a)["front"]})
        st, _, g = time_graph(f["front"], a)
        rows.append({"part": "A", "mode": "graph", "N": N, "variant": "front", "layer": "", **st})
        del g
    for l in layers:
        t0 = time.time()
        dec = Decoder(T, cfg, read_spec("qwen", REPO, l, cfg, set(wmap)), kernels)
        assert all(t.is_cuda for t in dec.tensors())
        mem.sample()
        tload = time.time() - t0
        lrec = {"layer": l, "load_s": tload, "N": {}}
        for N in a.tokens:
            x = h[:N].contiguous()
            cos, sin = cos_all[:N].contiguous(), sin_all[:N].contiguous()
            keep = []
            with torch.no_grad():
                y_loop = dec("loop", x, cos, sin, keep)
            m = keep[0]
            cap = caps_of(dec, m)
            ref, topi, flips, _ = reference(dec.moe, m)
            sc = ref.abs().max().item()
            c = {"layer": l, "N": N, "cap": cap, "flips": flips, "block_scale": sc}
            for v in MOE:
                blk = dec.impl[v].run(m, lambda: None)
                d64 = (blk.double() - ref)
                c[f"{v}_block_vs_f64"] = d64.abs().max().item()
                c[f"{v}_block_pass"] = bool(torch.allclose(blk.double(), ref, rtol=1e-4, atol=1e-4 * sc))
                c[f"{v}_layer_vs_loop"] = (dec(v, x, cos, sin) - y_loop).abs().max().item()
            c["cp_guard_flag"] = bool(dec.impl["cp"].flag.item())
            fns = {v: (lambda v=v: dec(v, x, cos, sin)) for v in VARIANTS}
            with torch.no_grad():
                eg = time_eager(fns, a)
            mem.sample()
            gm = {}
            for v in VARIANTS:
                st, out, g = time_graph(
                    fns[v], a,
                    before_capture=(lambda: setattr(dec.impl["dynpad"], "cap", cap)) if v == "dynpad" else None,
                    after_capture=(lambda: setattr(dec.impl["dynpad"], "cap", None)) if v == "dynpad" else None)
                mem.sample()
                if v in MOE:
                    c[f"graph_{v}_vs_loop"] = (out - y_loop).abs().max().item()
                if v == "cp":
                    c["graph_cp_guard_flag"] = bool(dec.impl["cp"].flag.item())
                gm[v] = st
                del out, g
            c["pass"] = (all(c[f"{v}_block_pass"] for v in MOE) and all(c[f"{v}_layer_vs_loop"] < CHECK_TOL for v in MOE)
                         and all(c[f"graph_{v}_vs_loop"] < CHECK_TOL for v in MOE)
                         and not c["cp_guard_flag"] and not c["graph_cp_guard_flag"])
            checks.append(c)
            for mode, res in (("eager", eg), ("graph", gm)):
                for v in VARIANTS:
                    rows.append({"part": "A", "mode": mode, "N": N, "variant": v, "layer": l, **res[v]})
            lrec["N"][N] = {"cap": cap, "eager": {v: eg[v]["median"] for v in VARIANTS},
                            "graph": {v: gm[v]["median"] for v in VARIANTS}}
            if N == nmax:
                h_next = y_loop
            del x, keep, m, ref, y_loop
            torch.cuda.empty_cache()
        h = h_next
        per_layer.append(lrec)
        e = lrec["N"][nmax]["eager"]
        log(f"[A layer {l:2d}] load {tload:.1f} s, layer time {time.time() - t0:.1f} s; N={nmax} eager ms " +
            " ".join(f"{v}={e[v]:.2f}" for v in VARIANTS) + f"; caps {[lrec['N'][N]['cap'] for N in a.tokens]}; "
            f"checks {'PASS' if all(c['pass'] for c in checks if c['layer'] == l) else 'FAIL'}; "
            f"|h| max {h.abs().max().item():.2f} finite {bool(torch.isfinite(h).all())}", flush=True)
        del dec
        torch.cuda.empty_cache()
    full = list(layers) == list(range(L))
    # final norm, lm_head (fp32) and a perplexity sanity check of the propagated hidden states
    wn = T.get_tensor("model.norm.weight").float().to(DEV)
    lm = T.get_tensor("lm_head.weight").float().to(DEV)
    mem.sample()
    ppl = None
    if full:
        with torch.no_grad():
            logits = F.linear(rms_norm(h, wn, cfg["rms_norm_eps"]), lm)
            nll = F.cross_entropy(logits[:-1].double(), ids[1:])
        ppl = {"tokens": nmax, "nll": nll.item(), "ppl": math.exp(nll.item())}
        log(f"[A] sanity: next-token perplexity of the propagated 24-layer hidden states on the {nmax} WikiText-2 "
            f"tokens = {ppl['ppl']:.3f} (mean NLL {ppl['nll']:.4f})")
        del logits
    for N in a.tokens:
        x = h[:N].contiguous()
        fns = {"final_norm": (lambda x=x: rms_norm(x, wn, cfg["rms_norm_eps"])),
               "lm_head": (lambda x=x: F.linear(rms_norm(x, wn, cfg["rms_norm_eps"]), lm))}
        eg = time_eager(fns, a)
        for v in fns:
            rows.append({"part": "A", "mode": "eager", "N": N, "variant": v, "layer": "", **eg[v]})
            st, _, g = time_graph(fns[v], a)
            rows.append({"part": "A", "mode": "graph", "N": N, "variant": v, "layer": "", **st})
            del g
        mem.sample()
    m = mem.report()
    log(f"[A] VRAM: {json.dumps(m)}")
    del lm, wn, front
    torch.cuda.empty_cache()
    return rows, checks, per_layer, m, ppl, full


# ---------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------

def a_totals(rows, tokens, nlayers):
    """Sum over layers of per-layer medians (and of p25 / p75), plus front + final norm."""
    out = {}
    for mode in ("eager", "graph"):
        for N in tokens:
            sel = [r for r in rows if r["part"] == "A" and r["mode"] == mode and r["N"] == N]
            fixed = {v: next(r for r in sel if r["variant"] == v) for v in ("front", "final_norm", "lm_head")}
            for v in VARIANTS:
                lr = [r for r in sel if r["variant"] == v]
                assert len(lr) == nlayers, (mode, N, v, len(lr))
                t = {k: sum(r[k] for r in lr) + fixed["front"][k] + fixed["final_norm"][k] for k in ("median", "p25", "p75")}
                t["lm_head"] = fixed["lm_head"]["median"] - fixed["final_norm"]["median"]
                out[(mode, N, v)] = t
    return out


def fmt(t):
    return f"{t['median']:.3f} [{t['p25']:.3f}–{t['p75']:.3f}]"


def amdahl_table(get, tokens, P):
    P("| mode | N | routed share of Loop | Loop / CP | ceiling Loop / (Attn+Norm+Router+Shared) | "
      "achieved fraction of the attainable saving | Dyn-Pad / CP | ceiling Dyn-Pad / (…+Shared) |")
    P("|---|---|---|---|---|---|---|---|")
    for mode in ("eager", "graph"):
        for N in tokens:
            lp, dp, cp, bs = (get(mode, N, v)["median"] for v in ("loop", "dynpad", "cp", "base_shared"))
            P(f"| {mode} | {N} | {(lp - bs) / lp:.1%} | {lp / cp:.2f}× | {lp / bs:.2f}× | {(lp - cp) / (lp - bs):.1%} | "
              f"{dp / cp:.2f}× | {dp / bs:.2f}× |")


def time_table(get, tokens, P, extra=None):
    P("| mode | N | " + " | ".join(LABEL[v] for v in VARIANTS) + (f" | {extra[0]}" if extra else "") + " |")
    P("|---|---|" + "---|" * (len(VARIANTS) + (1 if extra else 0)))
    for mode in ("eager", "graph"):
        for N in tokens:
            P(f"| {mode} | {N} | " + " | ".join(fmt(get(mode, N, v)) for v in VARIANTS) +
              (f" | {extra[1](mode, N)}" if extra else "") + " |")


def write_md(path, meta, rows, b, a):
    lines = []
    P = lines.append
    tokens = meta["tokens"]
    P("# Qwen1.5-MoE-A2.7B forward pass: routed MoE block = Loop / Dyn-Pad / CP (fp32)\n")
    P(f"Generated by `{meta['command']}` on {meta['started']} ({meta['elapsed_s']:.0f} s). "
      f"{meta['env']['gpu']} ({meta['env']['vram_gib']:.2f} GiB), torch {meta['env']['torch']} (CUDA {meta['env']['cuda']}), "
      f"triton {meta['env']['triton']}, transformers {meta['env']['transformers']}. fp32 IEEE (allow_tf32 = False).\n")
    P("**Why two parts.** The model is 28,631,568,384 bytes in bf16 (`model.safetensors.index.json` total_size) and "
      "cannot be resident on this 8 GB GPU. **Part B** is a true single forward pass of the first K real decoder "
      "layers with every weight resident. **Part A** covers all 24 layers by loading one layer at a time "
      "(load outside the timed region) and summing per-layer medians: it is not one end-to-end forward pass.\n")
    P(f"Input: the first N ∈ {tokens} tokens of WikiText-2 (raw, test), one 512-token sequence (prefixes, causal). "
      f"Timing: {meta['warmup']} warm-up, {meta['rounds']}×{meta['iters']} = {meta['rounds'] * meta['iters']} timed "
      "samples per cell; CUDA-event span; median [p25–p75]. Eager: the variants interleaved in rotated rounds. "
      "Graph: each variant captured once as a CUDA graph and replayed, one variant after another. "
      "Dyn-Pad under a graph uses the capacity of the measured routing of each layer (an oracle; eager reads it back).\n")
    P("Kept in PyTorch for every variant (identical code): embedding, RMSNorm, self-attention (SDPA, causal), "
      "router, shared expert + gate. Only the routed experts (dispatch, three GEMMs, activation, combine) differ.\n")
    if b:
        rowsb, checksb, memb = b
        K = meta["stack_layers"]
        get = lambda mode, N, v: next(r for r in rowsb if r["mode"] == mode and r["N"] == N and r["variant"] == v)  # noqa: E731
        P(f"## Part B — end-to-end forward of embedding + the first {K} decoder layers (all resident)\n")
        P(f"VRAM: weights {memb['weights_gib']:.3f} GiB resident (embedding bf16, {K} layers fp32, every tensor `is_cuda`); "
          f"torch peak allocated {memb['torch_max_allocated_gib']:.3f} GiB, peak reserved {memb['torch_max_reserved_gib']:.3f} GiB; "
          f"device used (sampled after each measurement, incl. CUDA context and other processes) {memb['device_used_peak_sampled_gib']:.3f} "
          f"of {memb['device_total_gib']:.3f} GiB (sampled between measurements: a lower bound that can miss transient peaks; the torch peaks are the allocator's own maxima). No weight crosses PCIe during any timed region.\n")
        P("### Latency (ms)\n")
        time_table(get, tokens, P)
        P("\n### MoE share and Amdahl bound (from medians)\n")
        amdahl_table(get, tokens, P)
        P("\n### Correctness\n")
        P("| N | Dyn-Pad caps per layer | max abs diff vs transformers Qwen2MoeModel (CPU fp32): Loop / Dyn-Pad / CP | "
          "vs Loop (eager): Dyn-Pad / CP | graph vs Loop: Loop / Dyn-Pad / CP | CP guard flags | pass |")
        P("|---|---|---|---|---|---|---|")
        for c in checksb:
            P(f"| {c['N']} | {c['caps']} | {c['loop_vs_hf']:.2e} / {c['dynpad_vs_hf']:.2e} / {c['cp_vs_hf']:.2e} | "
              f"{c['dynpad_vs_loop']:.2e} / {c['cp_vs_loop']:.2e} | {c['graph_loop_vs_loop']:.2e} / "
              f"{c['graph_dynpad_vs_loop']:.2e} / {c['graph_cp_vs_loop']:.2e} | "
              f"{'set' if any(c['cp_guard_flags'] + c['graph_cp_guard_flags']) else 'clear'} | {c['pass']} |")
        P(f"\nmax|output| per N: {[round(c['scale'], 1) for c in checksb]}.\n")
    if a:
        rowsa, checksa, per_layer, mema, ppl, full, nl = a
        tot = a_totals(rowsa, tokens, nl)
        get = lambda mode, N, v: tot[(mode, N, v)]  # noqa: E731
        P(f"## Part A — all {nl} decoder layers, measured one layer at a time (sum of per-layer medians)\n")
        if not full:
            P(f"**Partial run: layers {[p['layer'] for p in per_layer]} only.**\n")
        P("Total = front (embedding + RoPE table) + Σ_layers median(layer) + final RMSNorm. The bracket is "
          "[Σ p25 – Σ p75] of the parts, a spread indicator, not the IQR of an end-to-end distribution. The lm_head "
          "column is the extra cost of the fp32 lm_head (all N positions) on top of the final norm.\n")
        P(f"VRAM (one layer resident at a time, + embedding bf16 + lm_head fp32 at the end): torch peak allocated "
          f"{mema['torch_max_allocated_gib']:.3f} GiB, peak reserved {mema['torch_max_reserved_gib']:.3f} GiB, device used "
          f"(sampled between measurements, a lower bound) {mema['device_used_peak_sampled_gib']:.3f} GiB.\n")
        P("### Latency (ms)\n")
        time_table(get, tokens, P, extra=("+ lm_head", lambda mode, N: f"{tot[(mode, N, 'loop')]['lm_head']:.3f}"))
        P("\n### MoE share and Amdahl bound (from summed medians)\n")
        amdahl_table(get, tokens, P)
        P("\n### Correctness (per layer)\n")
        npass = sum(c["pass"] for c in checksa)
        worst = lambda k: max(c[k] for c in checksa)  # noqa: E731
        P(f"{npass}/{len(checksa)} (layer, N) cells pass: MoE block of every variant allclose to a float64 per-expert "
          f"reference (rtol 1e-4, atol 1e-4·max|ref|); layer output of Dyn-Pad / CP vs Loop and every graph replay vs "
          f"eager Loop < {CHECK_TOL:g}; CP guard flag clear. Worst block error vs f64: Loop {worst('loop_block_vs_f64'):.2e}, "
          f"Dyn-Pad {worst('dynpad_block_vs_f64'):.2e}, CP {worst('cp_block_vs_f64'):.2e}; worst layer diff vs Loop: "
          f"Dyn-Pad {worst('dynpad_layer_vs_loop'):.2e}, CP {worst('cp_layer_vs_loop'):.2e}; graph CP {worst('graph_cp_vs_loop'):.2e}. "
          f"Top-k flips vs float64 router: {sum(c['flips'] for c in checksa)} in total.\n")
        if ppl:
            P(f"Sanity check of the propagated hidden states: next-token perplexity on the {ppl['tokens']} tokens = "
              f"{ppl['ppl']:.3f} (mean NLL {ppl['nll']:.4f}).\n")
        P("### Per-layer medians at N = %d (ms)\n" % max(tokens))
        P("| layer | " + " | ".join(f"{m} {LABEL[v]}" for m in ("eager", "graph") for v in MOE) + " |")
        P("|---|" + "---|" * 6)
        for p in per_layer:
            r = p["N"][max(tokens)]
            P(f"| {p['layer']} | " + " | ".join(f"{r[m][v]:.3f}" for m in ("eager", "graph") for v in MOE) + " |")
    text = "\n".join(lines) + "\n"
    with open(path, "w") as f:
        f.write(text)
    return text


def write_csv(path, rows, a_tot, nl):
    keys = ["part", "mode", "N", "variant", "layer", "layers", "median", "p25", "p75", "samples", "wall_median"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys + ["note"], extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "note": ""})
        for (mode, N, v), t in (a_tot or {}).items():
            w.writerow({"part": "A_total", "mode": mode, "N": N, "variant": v, "layers": nl, "median": t["median"],
                        "p25": t["p25"], "p75": t["p75"],
                        "note": "front + sum of per-layer medians + final norm; p25/p75 are sums of per-part quantiles"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default=os.path.join(os.path.dirname(HERE), "test", "moe_grouped.record.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--name", default="e2e_full_model")
    ap.add_argument("--parts", default="B,A")
    ap.add_argument("--tokens", default="1,32,128,512")
    ap.add_argument("--stack-layers", type=int, default=2)
    ap.add_argument("--a-layers", default=None, help="comma list (testing); default all")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--iters", type=int, default=10)
    a = ap.parse_args()
    a.tokens = [int(t) for t in a.tokens.split(",")]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import transformers
    import triton
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    t_start = time.time()
    logf = open(os.path.join(a.out, a.name + "_raw.log"), "w")

    def log(s, flush=True):
        print(s, flush=flush)
        logf.write(s + "\n")
        logf.flush()
    command = " ".join([os.path.relpath(sys.executable, os.getcwd())] + sys.argv)
    env = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda,
           "triton": triton.__version__, "transformers": transformers.__version__, "python": sys.version.split()[0],
           "vram_gib": torch.cuda.get_device_properties(0).total_memory / 2 ** 30}
    started = time.strftime("%Y-%m-%d %H:%M:%S %z")
    log(f"# bench_full_model.py started {started}\n# command: {command}\n# env: {json.dumps(env)}")
    log(f"# allow_tf32 = {torch.backends.cuda.matmul.allow_tf32}; warmup {a.warmup}, {a.rounds} rounds x {a.iters} iters")

    cpath = fetch(REPO, "config.json")
    snap = os.path.dirname(cpath)
    cfg = json.load(open(cpath))
    ipath = fetch(REPO, "model.safetensors.index.json")
    idx = json.load(open(ipath))
    wmap = idx["weight_map"]
    log(f"# model {REPO}: {cfg['num_hidden_layers']} layers, total_size {idx['metadata']['total_size']:,d} bytes (bf16), "
        f"snapshot {snap}")
    T = Shards(wmap)

    wpath = fetch(*WIKITEXT, kind="dataset")
    wdesc = describe(wpath)
    text = "\n\n".join(pq.read_table(wpath).column("text").to_pylist())
    nmax = max(a.tokens)
    tpath = fetch(REPO, "tokenizer.json")
    tok = Tokenizer.from_file(tpath)
    tcfg = json.load(open(fetch(REPO, "tokenizer_config.json")))
    ids = tok.encode(text[:16 * nmax]).ids
    if tcfg.get("add_bos_token"):
        b = tcfg["bos_token"]
        ids = [tok.token_to_id(b["content"] if isinstance(b, dict) else b)] + ids
    ids = torch.tensor(ids[:nmax])
    assert ids.numel() == nmax
    log(f"# corpus {wpath} sha256 {wdesc['sha256']}; {nmax} tokens, first 12 {ids[:12].tolist()}")

    kdir = os.path.join(a.out, a.name + "_generated")
    os.makedirs(kdir, exist_ok=True)
    spec0 = read_spec("qwen", REPO, 0, cfg, set(wmap))
    kernels = (generate_kernels(a.record, kdir, "qwen_gate_up_skip", spec0.E, spec0.dff, spec0.d),
               generate_kernels(a.record, kdir, "qwen_down_skip", spec0.E, spec0.d, spec0.dff))

    meta = {"command": command, "started": started, "env": env, "tokens": a.tokens, "warmup": a.warmup,
            "rounds": a.rounds, "iters": a.iters, "stack_layers": a.stack_layers, "wikitext": wdesc}
    rows, b, ares, a_tot, nl = [], None, None, None, 0
    ok = True
    for part in a.parts.split(","):
        if part == "B":
            rb, cb, mb = part_b(a, cfg, wmap, T, snap, kernels, ids, log)
            rows += rb
            b = (rb, cb, mb)
            ok &= all(c["pass"] for c in cb)
        elif part == "A":
            ra, ca, pl, ma, ppl, full = part_a(a, cfg, wmap, T, kernels, ids, log)
            rows += ra
            nl = len(pl)
            ares = (ra, ca, pl, ma, ppl, full, nl)
            a_tot = a_totals(ra, a.tokens, nl)
            ok &= all(c["pass"] for c in ca)
            with open(os.path.join(a.out, a.name + "_checks.json"), "w") as f:
                json.dump({"part_a": ca, "part_b": b[1] if b else None, "per_layer": pl, "ppl": ppl}, f, indent=1)
    meta["elapsed_s"] = time.time() - t_start
    write_csv(os.path.join(a.out, a.name + ".csv"), rows, a_tot, nl)
    md = write_md(os.path.join(a.out, a.name + ".md"), meta, rows, b, ares)
    log("\n" + md)
    log(f"# finished {time.strftime('%Y-%m-%d %H:%M:%S %z')}, elapsed {meta['elapsed_s']:.1f} s; all checks "
        f"{'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
