#!/usr/bin/env python3
"""Single MoE FFN layer of two real open models, real weights, real routing:
CP padding-free grouped GEMMs vs padded batched cuBLAS vs an expert loop.

  .venv-moe/bin/python bench_moe_real.py [RECORD.json] [--out results] [--models qwen,deepseek]
                       [--tokens 1,8,32,128,512] [--graph-tokens 1,8,32]
                       [--rounds 6] [--iters 10] [--warmup 3]

Models (nothing about their shape is written in this file: every dimension is read from
the official config.json, and checked against the shapes of the loaded tensors):
  qwen      Qwen/Qwen1.5-MoE-A2.7B            model.layers.0.mlp
  deepseek  deepseek-ai/deepseek-moe-16b-base  model.layers.1.mlp  (layers.0 is dense:
            first_k_dense_replace = 1)
Weights are the official bfloat16 tensors of the first safetensors shard, cast to fp32
(lossless), allow_tf32 = False.

The layer, as the official code computes it (transformers Qwen2MoeSparseMoeBlock;
modeling_deepseek.py DeepseekMoE / MoEGate):
    p        = softmax(x @ Wr)  over ALL experts;  (g, idx) = top-k of p, NOT renormalised
               (norm_topk_prob = false in both configs)
    routed_t = sum_j g[t, j] * down_e( silu(gate_e(x_t)) * up_e(x_t) ),  e = idx[t, j]
               three matrices per expert: gate_proj, up_proj [d -> d_ff], down_proj [d_ff -> d]
    shared_t = down_s( silu(gate_s(x_t)) * up_s(x_t) )   one dense SwiGLU MLP on every token
               qwen: width shared_expert_intermediate_size, times sigmoid(x_t @ w_gate)
               deepseek: width moe_intermediate_size * n_shared_experts, no gate
    out_t    = routed_t + shared_t

Eight stages, CUDA events at the boundaries:
  S1 router   S2 dispatch (+ guard)   S3a gate_proj   S3b up_proj   S4 SwiGLU act
  S5 down_proj   S6 combine   S7 shared expert (+ gate), the same code in every implementation

Implementations (same as bench_moe_e2e.py, three GEMMs instead of two):
  ours_nosync  CP: the generated kernels, compact rows, fixed-length device worklists, no
               host readback, deferred guard flag.
  B_static     Static-Pad: padded batched cuBLAS (bmm), capacity N.
  B_dynamic    Dyn-Pad: padded batched cuBLAS, capacity max_p M_p (1 readback; under a graph
               the capacity of the measured routing, an oracle).
  A_nosync     Loop (no-sync): every expert on every token, dense gate matrix.

Routing loads:
  wikitext  REAL: the first N tokens of the WikiText-2 (raw, test) text; x = the input of the
            MoE block (post_attention_layernorm output) computed from the real embedding and
            the real preceding blocks; the real router weight.
  zipf / uniform  the load model of bench_moe_e2e.py for comparison: x ~ N(0, 1)
            (seed 1000 + N), a random router (seed 2026) with bias log p_e, p_e ~ rank^-1.2
            (zipf) or 0 (uniform). Expert and shared weights stay the real ones; the gate
            values follow the official formula.

The kernels' shape is set through the generator's API as in bench_moe_e2e.py: no record
exists at this size, so this is performance evidence, not verification.
"""

import argparse
import collections
import csv
import dataclasses
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time

import torch
import torch.nn.functional as F
import triton

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import grouped_gemm_triton as gen  # noqa: E402
from bench_block_m import load  # noqa: E402
from bench_moe_e2e import PARKED, combine_csr_kernel  # noqa: E402  (the same combine kernel)

MODELS = {"qwen": ("Qwen/Qwen1.5-MoE-A2.7B", 0), "deepseek": ("deepseek-ai/deepseek-moe-16b-base", 1)}
WIKITEXT = ("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")
STAGES = ("router", "dispatch", "gate", "up", "act", "down", "combine", "shared")
ROUTINGS = ("wikitext", "zipf", "uniform")
DEV = "cuda"
SYNCS = {"ours_nosync": 0, "B_static": 0, "B_dynamic": 1, "A_nosync": 0}
LABEL = {"ours_nosync": "CP", "B_static": "Static-Pad", "B_dynamic": "Dyn-Pad", "A_nosync": "Loop (no-sync)"}
ORDER = ("ours_nosync", "B_static", "B_dynamic", "A_nosync")
CHECK_TOL = 1e-3


# ---------------------------------------------------------------------------------------
# Files, config, weights
# ---------------------------------------------------------------------------------------

def fetch(repo, name, kind="model"):
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(repo, name, repo_type=kind, local_files_only=True)
    except Exception:
        return hf_hub_download(repo, name, repo_type=kind)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 24)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def describe(path):
    real = os.path.realpath(path)
    return {"path": path, "blob": os.path.basename(real), "bytes": os.path.getsize(real), "sha256": sha256(real)}


@dataclasses.dataclass
class Spec:
    name: str
    repo: str
    layer: int
    E: int
    topk: int
    d: int
    dff: int
    dsh: int
    n_shared: int
    norm_topk: bool
    act: str
    shared_key: str
    shared_gate: bool
    source: dict


def read_spec(name, repo, layer, cfg, keys):
    """Every dimension from the official config.json; which optional tensors exist from
    the safetensors index."""
    pre = f"model.layers.{layer}.mlp."
    src = {}

    def take(field):
        src[field] = cfg[field]
        return cfg[field]
    d, topk, dff = take("hidden_size"), take("num_experts_per_tok"), take("moe_intermediate_size")
    act, norm = take("hidden_act"), take("norm_topk_prob")
    if "num_experts" in cfg:
        E = take("num_experts")
    elif "n_routed_experts" in cfg:
        E = take("n_routed_experts")
    else:
        raise SystemExit(f"{repo}: no num_experts / n_routed_experts in config.json")
    if "shared_expert_intermediate_size" in cfg:
        dsh, n_shared = take("shared_expert_intermediate_size"), 1
    elif "n_shared_experts" in cfg:
        n_shared = take("n_shared_experts")
        dsh = dff * n_shared           # modeling_deepseek.py: one MLP of this width.
    else:
        raise SystemExit(f"{repo}: no shared expert field in config.json")
    if "scoring_func" in cfg and take("scoring_func") != "softmax":
        raise SystemExit(f"{repo}: scoring_func {cfg['scoring_func']!r} is not softmax")
    if act != "silu":
        raise SystemExit(f"{repo}: hidden_act {act!r}, this script implements silu only")
    shared_key = next((s for s in ("shared_expert", "shared_experts") if pre + s + ".gate_proj.weight" in keys), None)
    if shared_key is None or pre + "experts.0.gate_proj.weight" not in keys:
        raise SystemExit(f"{repo}: {pre} is not a MoE block with a shared expert")
    return Spec(name, repo, layer, E, topk, d, dff, dsh, n_shared, bool(norm), act, shared_key,
                pre + "shared_expert_gate.weight" in keys, src)


class Layer:
    """The real MoE block, fp32 on the device, matrices as [in, out] ([E, in, out])."""

    def __init__(self, spec, T, seed, zipf_s):
        s = self.s = spec
        self.E, self.topk, self.d, self.dff = s.E, s.topk, s.d, s.dff
        pre = f"model.layers.{s.layer}.mlp."

        def mat(key, shape):
            w = T.get_tensor(pre + key)
            assert tuple(w.shape) == shape, (key, tuple(w.shape), shape)
            return w.float().t()

        def stack(name, shape):
            return torch.stack([mat(f"experts.{e}.{name}.weight", shape) for e in range(s.E)]).contiguous().to(DEV)
        self.wg = stack("gate_proj", (s.dff, s.d))
        self.wu = stack("up_proj", (s.dff, s.d))
        self.wd = stack("down_proj", (s.d, s.dff))
        self.wr_real = mat("gate.weight", (s.E, s.d)).contiguous().to(DEV)
        self.sg = mat(f"{s.shared_key}.gate_proj.weight", (s.dsh, s.d)).contiguous().to(DEV)
        self.su = mat(f"{s.shared_key}.up_proj.weight", (s.dsh, s.d)).contiguous().to(DEV)
        self.sd = mat(f"{s.shared_key}.down_proj.weight", (s.d, s.dsh)).contiguous().to(DEV)
        self.sgate = mat("shared_expert_gate.weight", (1, s.d)).contiguous().to(DEV) if s.shared_gate else None
        # The synthetic load model of bench_moe_e2e.py (router only).
        g = torch.Generator().manual_seed(seed)
        self.wr_syn = (torch.randn(s.d, s.E, generator=g) / s.d ** 0.5).to(DEV)
        rank = torch.randperm(s.E, generator=g).double() + 1
        p = rank ** -zipf_s
        self.bias_zipf = torch.log(p / p.sum()).float().to(DEV)
        self.bias_uniform = torch.zeros(s.E, device=DEV)
        self.set_routing("wikitext")

    def set_routing(self, routing):
        if routing == "wikitext":
            self.wr, self.bias = self.wr_real, None
        else:
            self.wr, self.bias = self.wr_syn, self.bias_zipf if routing == "zipf" else self.bias_uniform

    def logits(self, x):
        return torch.matmul(x, self.wr) if self.bias is None else torch.addmm(self.bias, x, self.wr)

    def router(self, x):
        """Official: softmax over all experts, top-k of the probabilities, no renormalisation
        unless norm_topk_prob."""
        topv, topi = torch.topk(torch.softmax(self.logits(x), dim=1), self.topk, dim=1)
        if self.s.norm_topk:
            topv = topv / topv.sum(dim=1, keepdim=True)
        return topi, topv

    @staticmethod
    def act(hg, hu):
        return F.silu(hg) * hu

    def shared(self, x, out):
        y = torch.matmul(F.silu(torch.matmul(x, self.sg)) * torch.matmul(x, self.su), self.sd)
        if self.sgate is not None:
            y = torch.sigmoid(torch.matmul(x, self.sgate)) * y
        return out.add_(y)


# ---------------------------------------------------------------------------------------
# Real hidden states: embedding + the blocks before the MoE block (fp32, CPU)
# ---------------------------------------------------------------------------------------

def rms_norm(x, w, eps):
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def attention(h, W, pre, cfg):
    """Causal self-attention with rotary positions, one sequence [S, d] (Llama layout, as
    in Qwen2MoeAttention and DeepseekAttention)."""
    S, d = h.shape
    nh, nkv = cfg["num_attention_heads"], cfg.get("num_key_value_heads", cfg["num_attention_heads"])
    hd = d // nh
    q = F.linear(h, W[pre + "q_proj.weight"], W.get(pre + "q_proj.bias")).view(S, nh, hd).transpose(0, 1)
    k = F.linear(h, W[pre + "k_proj.weight"], W.get(pre + "k_proj.bias")).view(S, nkv, hd).transpose(0, 1)
    v = F.linear(h, W[pre + "v_proj.weight"], W.get(pre + "v_proj.bias")).view(S, nkv, hd).transpose(0, 1)
    inv = 1.0 / (float(cfg["rope_theta"]) ** (torch.arange(0, hd, 2).float() / hd))
    fr = torch.outer(torch.arange(S).float(), inv)
    emb = torch.cat((fr, fr), dim=-1)
    cos, sin = emb.cos(), emb.sin()
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin
    if nkv != nh:
        k, v = k.repeat_interleave(nh // nkv, dim=0), v.repeat_interleave(nh // nkv, dim=0)
    att = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(hd)
    att = att + torch.full((S, S), float("-inf")).triu(1)
    o = torch.matmul(torch.softmax(att, dim=-1), v).transpose(0, 1).reshape(S, d)
    return F.linear(o, W[pre + "o_proj.weight"], W.get(pre + "o_proj.bias"))


def hidden_states(spec, cfg, T, keys, ids):
    """The input of model.layers[spec.layer].mlp for the token sequence `ids`."""
    eps = cfg["rms_norm_eps"]
    W = {}
    for k in keys:
        m = re.match(r"model\.layers\.(\d+)\.(.*)", k)
        if m and (int(m.group(1)) < spec.layer or (int(m.group(1)) == spec.layer and ".mlp." not in k)):
            W[k] = T.get_tensor(k).float()
    with torch.no_grad():
        h = T.get_tensor("model.embed_tokens.weight")[ids].float()
        for l in range(spec.layer + 1):
            p = f"model.layers.{l}."
            x = h + attention(rms_norm(h, W[p + "input_layernorm.weight"], eps), W, p + "self_attn.", cfg)
            m_in = rms_norm(x, W[p + "post_attention_layernorm.weight"], eps)
            if l == spec.layer:
                return m_in.contiguous(), sorted(W)
            if p + "mlp.gate_proj.weight" not in W:
                raise SystemExit(f"{spec.repo}: layer {l} before the target is not a dense MLP")
            h = x + F.linear(F.silu(F.linear(m_in, W[p + "mlp.gate_proj.weight"])) *
                             F.linear(m_in, W[p + "mlp.up_proj.weight"]), W[p + "mlp.down_proj.weight"])


def official_qwen(spec, snapshot, T, keys, ids):
    """Cross-check with the library's own module (transformers Qwen2MoeModel, one layer):
    the input and the output of its Qwen2MoeSparseMoeBlock on the same tokens. This
    transformers stores the experts as gate_up_proj [E, 2 d_ff, d] / down_proj [E, d, d_ff]."""
    from transformers import AutoConfig, Qwen2MoeModel
    c = AutoConfig.from_pretrained(snapshot)
    c.num_hidden_layers = spec.layer + 1
    m = Qwen2MoeModel(c).eval()
    pre = f"model.layers.{spec.layer}.mlp."
    sd = {}
    for k in keys:
        if k == "model.embed_tokens.weight" or (k.startswith("model.layers.") and int(k.split(".")[2]) <= spec.layer
                                                 and ".mlp.experts." not in k):
            sd[k[len("model."):]] = T.get_tensor(k).float()
    get = lambda e, n: T.get_tensor(f"{pre}experts.{e}.{n}.weight").float()   # noqa: E731
    sd[f"layers.{spec.layer}.mlp.experts.gate_up_proj"] = torch.stack(
        [torch.cat((get(e, "gate_proj"), get(e, "up_proj")), dim=0) for e in range(spec.E)])
    sd[f"layers.{spec.layer}.mlp.experts.down_proj"] = torch.stack([get(e, "down_proj") for e in range(spec.E)])
    res = m.load_state_dict(sd, strict=False)
    cap = {}
    blk = m.layers[spec.layer].mlp
    blk.register_forward_pre_hook(lambda mod, a: cap.__setitem__("in", a[0].detach().clone()))
    blk.register_forward_hook(lambda mod, a, o: cap.__setitem__("out", o.detach().clone()))
    with torch.no_grad():
        m(input_ids=ids[None])
    return (cap["in"][0], cap["out"][0], type(blk).__name__, list(res.missing_keys), list(res.unexpected_keys))


def official_deepseek(spec, snapshot, shard, ids, compat, workdir):
    """Cross-check with the repository's own modeling_deepseek.py, unmodified, run by
    deepseek_official_ref.py in a subprocess with the transformers generation the file was
    written for (`compat` first on PYTHONPATH)."""
    import subprocess
    ids_path, out_path = os.path.join(workdir, "official_ids.json"), os.path.join(workdir, "official_ref.pt")
    with open(ids_path, "w") as f:
        json.dump(ids.tolist(), f)
    env = dict(os.environ, PYTHONPATH=compat + os.pathsep + os.environ.get("PYTHONPATH", ""))
    cmd = [sys.executable, os.path.join(HERE, "deepseek_official_ref.py"), snapshot, shard, str(spec.layer), ids_path, out_path]
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"deepseek_official_ref.py exit {r.returncode}: {r.stderr.strip().splitlines()[-1:]}")
        return torch.load(out_path)
    finally:
        for q in (ids_path, out_path):
            if os.path.exists(q):
                os.remove(q)


# ---------------------------------------------------------------------------------------
# Implementations
# ---------------------------------------------------------------------------------------

def generate_kernels(record, kdir, tag, groups, n, k):
    """The generator's module for (groups, n, k), --skip-empty-items."""
    with open(record) as f:
        g0 = gen.read_record(json.load(f))
    g = dataclasses.replace(g0, groups=groups, n=n, k=k, buckets=[])
    g.buckets = gen.make_buckets(g, [16, 64], None)
    mode = (f"\n# SHAPE OVERRIDE (bench_moe_real.py): E = {groups}, N = {n}, K = {k} replace the record's "
            f"E = {g0.groups}, N = {g0.n}, K = {g0.k}.\n# This shape is NOT covered by the record: "
            f"performance only. Everything else is the record's."
            f"\n# --skip-empty-items: an item past its group's rows returns at once.")
    path = os.path.join(kdir, f"kernels_{tag}.py")
    with open(path, "w") as f:
        f.write(gen.generate(g, mode, True))
    return load(path, f"k_{tag}")


def sort_by_expert(topi, E, topk):
    """Rows (t, j) sorted by expert, stable: perm, the token of each sorted row, counts.
    No readback."""
    flat = topi.reshape(-1)
    perm = torch.sort(flat, stable=True).indices
    counts = torch.zeros(E, dtype=torch.int64, device=DEV).index_add_(0, flat, torch.ones_like(flat))
    return flat, perm, torch.div(perm, topk, rounding_mode="floor"), counts


class LoopNoSync:
    """Every expert on every token; the gate is 0 where the expert was not picked."""
    name = "A_nosync"

    def __init__(self, layer):
        self.l = layer

    def run(self, x, mark):
        l = self.l
        topi, g = l.router(x)
        mark()
        gd = torch.zeros(x.shape[0], l.E, device=DEV).scatter_(1, topi, g)
        mark()
        hg = [torch.matmul(x, l.wg[e]) for e in range(l.E)]
        mark()
        hu = [torch.matmul(x, l.wu[e]) for e in range(l.E)]
        mark()
        a = [l.act(p, q) for p, q in zip(hg, hu)]
        mark()
        y = [torch.matmul(v, l.wd[e]) for e, v in enumerate(a)]
        mark()
        out = torch.zeros(x.shape[0], l.d, device=DEV)
        for e, v in enumerate(y):
            out.addcmul_(v, gd[:, e:e + 1])
        mark()
        l.shared(x, out)
        mark()
        return out


class PaddedCublas:
    """B_static (capacity N), B_dynamic (capacity max_p M_p, read back; or `cap` given)."""

    def __init__(self, layer, static):
        self.l, self.static = layer, static
        self.name = "B_static" if static else "B_dynamic"
        self.cap = None      # B_dynamic under a graph: the capacity fixed at capture.

    def run(self, x, mark):
        l = self.l
        topi, g = l.router(x)
        mark()
        flat, perm, tok, counts = sort_by_expert(topi, l.E, l.topk)
        if self.static:
            cap = x.shape[0]
        else:
            cap = self.cap if self.cap is not None else int(counts.max().item())
        R = perm.numel()
        grp = flat[perm]
        start = torch.cumsum(counts, 0) - counts
        dst = grp * cap + (torch.arange(R, device=DEV) - start[grp])
        xp = torch.zeros(l.E * cap, l.d, device=DEV)
        xp.index_copy_(0, dst, x.index_select(0, tok))
        gs = g.reshape(-1)[perm]
        xb = xp.view(l.E, cap, l.d)
        mark()
        hg = torch.bmm(xb, l.wg)
        mark()
        hu = torch.bmm(xb, l.wu)
        mark()
        a = l.act(hg, hu)
        mark()
        y = torch.bmm(a, l.wd)
        mark()
        out = torch.zeros(x.shape[0], l.d, device=DEV).index_add_(
            0, tok, y.view(l.E * cap, l.d).index_select(0, dst) * gs[:, None])
        mark()
        l.shared(x, out)
        mark()
        return out


class OursNoSync:
    """CP: the generated kernels (--skip-empty-items) without any host readback:
    fixed-length worklists built on the device, deferred guard flag."""
    name = "ours_nosync"

    def __init__(self, layer, k_in, k_down):
        self.l, self.k1, self.k2 = layer, k_in, k_down
        assert [b[1:4] for b in k_in.BUCKETS] == [b[1:4] for b in k_down.BUCKETS]
        self.plans = {}
        self.flag = None

    def plan(self, n_tokens):
        """Per bucket: the candidate items (p, first row) and the launch length, from N
        and top_k alone. M_p <= N. The last bucket takes every M_p above its lower bound."""
        if n_tokens not in self.plans:
            E = self.l.E
            R = n_tokens * self.l.topk
            out = []
            for i, (name, lo, hi, bm, _, _, _) in enumerate(self.k1.BUCKETS):
                last = i == len(self.k1.BUCKETS) - 1
                top = n_tokens if last else min(hi, n_tokens)
                if top < lo:
                    out.append(None)
                    continue
                r0 = torch.arange(0, top, bm, device=DEV)
                cp = torch.arange(E, device=DEV).repeat_interleave(r0.numel())
                cr = r0.repeat(E)
                length = min(cp.numel(), R // bm + min(E, R // lo))
                out.append((cp, cr, lo, (1 << 40) if last else hi, length))
            self.plans[n_tokens] = out
        return self.plans[n_tokens]

    def worklists(self, counts, n_tokens):
        lists = []
        for pl in self.plan(n_tokens):
            if pl is None:
                lists.append(None)
                continue
            cp, cr, lo, hi, length = pl
            m = counts[cp]
            alive = (m >= lo) & (m <= hi) & (cr < m)
            order = torch.sort((~alive).to(torch.uint8), stable=True).indices[:length]
            wg = cp[order].to(torch.int32)
            wr = torch.where(alive[order], cr[order], PARKED).to(torch.int32)
            lists.append((wg, wr))
        return lists

    def guard(self, x, hg, hu, a, y, ids, ar, offs, rows):
        """Deferred guard: buffers disjoint (host pointers, no readback), ids rows of X and
        row counts within N as one device flag."""
        l = self.l
        for c, w in ((hg, l.wg), (hu, l.wu)):
            self.k1.check_disjoint(c, (("X", x), ("W", w), ("sorted_token_ids", ids),
                                       ("group_offsets", offs), ("group_rows", rows)))
        self.k2.check_disjoint(y, (("X", a), ("W", l.wd), ("sorted_token_ids", ar),
                                   ("group_offsets", offs), ("group_rows", rows)))
        lo, hi = torch.aminmax(ids)
        return (lo < 0) | (hi >= x.shape[0]) | (rows.max() > x.shape[0]) | (rows.sum() != ids.numel())

    def launch(self, mod, lists, x, w, c, ids, offs, rows):
        for (name, _, _, bm, bn, bk, warps), wl in zip(mod.BUCKETS, lists):
            if wl is None:
                continue
            wg, wr = wl
            mod.KERNELS[name][(wg.numel(), triton.cdiv(mod.N, bn))](
                x, w, c, ids, offs, wg, wr, rows,
                x.stride(0), x.stride(1), w.stride(0), w.stride(1), w.stride(2),
                c.stride(0), c.stride(1),
                N=mod.N, K=mod.K, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=warps)

    def prepare(self, x, topi):
        l = self.l
        _, perm, tok, counts = sort_by_expert(topi, l.E, l.topk)
        R = perm.numel()
        ar = torch.arange(R, device=DEV, dtype=torch.int32)
        ids = tok.to(torch.int32)
        offs = (torch.cumsum(counts, 0) - counts).to(torch.int32)
        rows = counts.to(torch.int32)
        src = torch.empty(R, device=DEV, dtype=torch.int32)
        src[perm] = ar
        lists = self.worklists(counts, x.shape[0])
        hg = torch.zeros(R, l.dff, device=DEV)
        hu = torch.zeros(R, l.dff, device=DEV)
        a = torch.empty(R, l.dff, device=DEV)
        y = torch.zeros(R, l.d, device=DEV)
        return ar, ids, offs, rows, src, lists, hg, hu, a, y

    def run(self, x, mark):
        l = self.l
        topi, g = l.router(x)
        mark()
        ar, ids, offs, rows, src, lists, hg, hu, a, y = self.prepare(x, topi)
        self.flag = self.guard(x, hg, hu, a, y, ids, ar, offs, rows)
        mark()
        self.launch(self.k1, lists, x, l.wg, hg, ids, offs, rows)
        mark()
        self.launch(self.k1, lists, x, l.wu, hu, ids, offs, rows)
        mark()
        a.copy_(l.act(hg, hu))
        mark()
        self.launch(self.k2, lists, a, l.wd, y, ar, offs, rows)
        mark()
        out = torch.empty(x.shape[0], l.d, device=DEV)
        combine_csr_kernel[(x.shape[0], triton.cdiv(l.d, 256))](
            out, y, src, g, out.stride(0), out.stride(1), y.stride(0), y.stride(1),
            N=l.d, TOPK=l.topk, BLOCK_N=256)
        mark()
        l.shared(x, out)
        mark()
        return out

    def guard_only(self, x):
        topi, _ = self.l.router(x)
        ar, ids, offs, rows, src, lists, hg, hu, a, y = self.prepare(x, topi)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        self.guard(x, hg, hu, a, y, ids, ar, offs, rows)
        e.record()
        e.synchronize()
        return s.elapsed_time(e) * 1e3


def reference(layer, x):
    """float64, a literal per-expert loop over the fp32 router's picks, plus the shared
    expert. Also: tokens whose float64 top-k set differs, and the gate values' error."""
    l = layer
    topi, g = l.router(x)
    x64 = x.double()
    logits = x64 @ l.wr.double()
    if l.bias is not None:
        logits = logits + l.bias.double()
    p64 = torch.softmax(logits, dim=1)
    ref_set = torch.topk(p64, l.topk, dim=1).indices.sort(1).values
    flips = int((ref_set != topi.sort(1).values).any(1).sum())
    g64 = p64.gather(1, topi)
    if l.s.norm_topk:
        g64 = g64 / g64.sum(dim=1, keepdim=True)
    out = torch.zeros(x.shape[0], l.d, dtype=torch.float64, device=DEV)
    for e in range(l.E):
        t, j = torch.nonzero(topi == e, as_tuple=True)
        if t.numel():
            a = F.silu(x64[t] @ l.wg[e].double()) * (x64[t] @ l.wu[e].double())
            out.index_add_(0, t, (a @ l.wd[e].double()) * g64[t, j][:, None])
    s = (F.silu(x64 @ l.sg.double()) * (x64 @ l.su.double())) @ l.sd.double()
    if l.sgate is not None:
        s = torch.sigmoid(x64 @ l.sgate.double()) * s
    return out + s, topi, flips, (g.double() - g64).abs().max().item()


# ---------------------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------------------

def run_once(impl, x):
    n = len(STAGES)
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(n + 1)]
    k = [1]

    def mark():
        ev[k[0]].record()
        k[0] += 1
    t0 = time.perf_counter()
    ev[0].record()
    out = impl.run(x, mark)
    ev[n].synchronize()
    wall = (time.perf_counter() - t0) * 1e3
    return out, [a.elapsed_time(b) for a, b in zip(ev, ev[1:])], ev[0].elapsed_time(ev[n]), wall


def med(v):
    return statistics.median(v)


def errors(out, ref, scale):
    d = out.double() - ref
    return {"max_abs_err": d.abs().max().item(), "rel_err": (d.norm() / ref.norm()).item(),
            "pass": bool(torch.allclose(out.double(), ref, rtol=1e-4, atol=1e-4 * scale))}


def bench_eager(impls, x, ref, scale, a):
    res = {}
    for im in impls:
        out = None
        for _ in range(a.warmup):
            out = run_once(im, x)[0]
        res[im.name] = {**errors(out, ref, scale), "stages": [[] for _ in STAGES], "total": [], "wall": []}
        del out
    for rnd in range(a.rounds):
        s = rnd % len(impls)
        for im in impls[s:] + impls[:s]:
            r = res[im.name]
            for _ in range(a.iters):
                _, st, tot, wall = run_once(im, x)
                for lst, v in zip(r["stages"], st):
                    lst.append(v)
                r["total"].append(tot)
                r["wall"].append(wall)
    for r in res.values():
        r["stage_ms"] = [med(v) for v in r.pop("stages")]
        r["samples"] = len(r["total"])
        r["total_p10"], r["total_p90"] = (sorted(r["total"])[int(q * len(r["total"]))] for q in (0.1, 0.9))
        r["total_ms"], r["wall_ms"] = med(r.pop("total")), med(r.pop("wall"))
    return res


def bench_graph(impls, x, ref, scale, cap, a):
    """Capture each implementation once on a static input buffer, replay, check, time."""
    res, graphs = {}, []
    for im in impls:
        if isinstance(im, PaddedCublas) and not im.static:
            im.cap = cap
        xb = x.clone()
        for _ in range(3):                       # Compile and warm outside the capture.
            im.run(xb, lambda: None)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = im.run(xb, lambda: None)
        if isinstance(im, PaddedCublas):
            im.cap = None
        xb.copy_(x)
        out.zero_()
        for _ in range(a.warmup):
            g.replay()
        torch.cuda.synchronize()
        res[im.name] = {**errors(out, ref, scale), "total": [], "wall": []}
        if isinstance(im, OursNoSync):
            res[im.name]["guard_flag"] = bool(im.flag.item())
        graphs.append((im.name, g, out, xb))
    for rnd in range(a.rounds):
        s = rnd % len(graphs)
        for name, g, _, _ in graphs[s:] + graphs[:s]:
            r = res[name]
            for _ in range(a.iters):
                s0, e0 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                t0 = time.perf_counter()
                s0.record()
                g.replay()
                e0.record()
                e0.synchronize()
                r["wall"].append((time.perf_counter() - t0) * 1e3)
                r["total"].append(s0.elapsed_time(e0))
    for r in res.values():
        r["samples"] = len(r["total"])
        r["total_ms"], r["wall_ms"] = med(r.pop("total")), med(r.pop("wall"))
    del graphs
    return res


def bench_shared(layer, x, a):
    """The shared expert (+ gate) alone, CUDA events around it."""
    out = torch.zeros(x.shape[0], layer.d, device=DEV)
    v = []
    for i in range(a.warmup + a.rounds * a.iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        layer.shared(x, out)
        e.record()
        e.synchronize()
        if i >= a.warmup:
            v.append(s.elapsed_time(e))
    return med(v)


# ---------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------

CSV_FIELDS = ["model", "repo", "layer", "E", "top_k", "d_model", "d_ff", "d_ff_shared", "n_shared", "shared_gate",
              "routing", "N", "rows", "max_rows", "empty_experts", "pad_factor_dynamic", "pad_factor_static",
              "mode", "impl", "label", "host_syncs", "samples",
              "s1_router_ms", "s2_dispatch_guard_ms", "s3a_gate_proj_ms", "s3b_up_proj_ms", "s4_act_ms",
              "s5_down_proj_ms", "s6_combine_ms", "s7_shared_ms", "s3_s5_ms", "total_ms", "wall_ms",
              "total_p10_ms", "total_p90_ms", "shared_isolated_ms", "nosync_guard_us",
              "max_abs_err_vs_f64", "rel_err_vs_f64", "pass_vs_f64",
              "cp_vs_loop_max_abs_diff", "cp_vs_loop_pass", "ref_max_abs", "topk_flips_vs_f64",
              "f64_vs_official_max_abs_diff", "guard_flag"]


def rows_of(c):
    s = c["spec"]
    base = {"model": s.name, "repo": s.repo, "layer": s.layer, "E": s.E, "top_k": s.topk, "d_model": s.d,
            "d_ff": s.dff, "d_ff_shared": s.dsh, "n_shared": s.n_shared, "shared_gate": int(s.shared_gate),
            "routing": c["routing"], "N": c["N"], "rows": c["rows"], "max_rows": c["max_rows"],
            "empty_experts": c["empty"], "pad_factor_dynamic": f"{c['pad_dyn']:.4f}",
            "pad_factor_static": f"{c['pad_static']:.4f}", "shared_isolated_ms": f"{c['shared_ms']:.6f}",
            "nosync_guard_us": f"{c['guard_us']:.3f}", "cp_vs_loop_max_abs_diff": f"{c['check_diff']:.6e}",
            "cp_vs_loop_pass": int(c["check_pass"]), "ref_max_abs": f"{c['scale']:.6e}",
            "topk_flips_vs_f64": c["flips"],
            "f64_vs_official_max_abs_diff": "" if c["official_diff"] is None else f"{c['official_diff']:.6e}"}
    out = []
    for mode in ("eager", "graph"):
        for name in ORDER:
            r = c.get(mode, {}).get(name)
            if r is None:
                continue
            row = {**base, "mode": mode, "impl": name, "label": LABEL[name], "host_syncs": SYNCS[name],
                   "samples": r["samples"], "total_ms": f"{r['total_ms']:.6f}", "wall_ms": f"{r['wall_ms']:.6f}",
                   "max_abs_err_vs_f64": f"{r['max_abs_err']:.6e}", "rel_err_vs_f64": f"{r['rel_err']:.6e}",
                   "pass_vs_f64": int(r["pass"])}
            if mode == "eager":
                st = r["stage_ms"]
                for f, v in zip(CSV_FIELDS[22:30], st):
                    row[f] = f"{v:.6f}"
                row["s3_s5_ms"] = f"{sum(st[2:6]):.6f}"
                row["total_p10_ms"], row["total_p90_ms"] = f"{r['total_p10']:.6f}", f"{r['total_p90']:.6f}"
            if name == "ours_nosync":
                row["guard_flag"] = int(c["guard_flag"] if mode == "eager" else r.get("guard_flag", False))
            out.append(row)
    return out


def write_csv(path, results):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, restval="")
        w.writeheader()
        for c in results:
            w.writerows(rows_of(c))


def write_md(path, meta, results):
    L = []
    P = L.append
    e = meta["env"]
    P("# Single MoE FFN layer of two real models (real weights, real routing): CP vs padded cuBLAS vs expert loop\n")
    P(f"GPU {e['gpu']} ({e['vram_gb']} GB), torch {e['torch']} (CUDA {e['cuda']}), triton {e['triton']}, "
      f"transformers {e['transformers']}, safetensors {e['safetensors']}, python {e['python']}, fp32 IEEE "
      f"(allow_tf32 = False). {meta['rounds']} interleaved rounds x {meta['iters']} iterations, medians; CUDA events "
      f"at the stage boundaries. Command: `{meta['command']}`. The kernels' shape is not covered by a record "
      f"(performance only).\n")
    P("Implementations: CP = ours_nosync (0 host syncs), Static-Pad = B_static (0), Dyn-Pad = B_dynamic "
      "(1 readback; under a CUDA graph its capacity is the measured routing's, an oracle), "
      "Loop (no-sync) = A_nosync (0).\n")
    P("## 1. Models: fields read from the official config.json, files loaded\n")
    P("| model | repo | block | E | top-k | d_model | d_ff | shared (width) | shared gate | norm_topk_prob | config fields |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for m in meta["models"]:
        s = m["spec"]
        P(f"| {s.name} | {s.repo} | model.layers.{s.layer}.mlp | {s.E} | {s.topk} | {s.d} | {s.dff} | "
          f"{s.n_shared} ({s.dsh}) | {'sigmoid(x w)' if s.shared_gate else 'none'} | {s.norm_topk} | "
          f"`{json.dumps(s.source)}` |")
    P("\n| model | file | bytes | sha256 |")
    P("|---|---|---|---|")
    for m in meta["models"]:
        for name, d in m["files"].items():
            P(f"| {m['spec'].name} | {name} | {d['bytes']:,d} | `{d['sha256']}` |")
    d = meta["wikitext"]
    P(f"| (corpus) | {WIKITEXT[0]}: {WIKITEXT[1]} | {d['bytes']:,d} | `{d['sha256']}` |")
    P("\nReal hidden states: the first N tokens of the WikiText-2 raw test text, through the real embedding and the "
      "real blocks before the MoE block (fp32, CPU); x = the block's input (post_attention_layernorm output).\n")
    for m in meta["models"]:
        P(f"- **{m['spec'].name}**: {m['trace_note']}")
    P("\n## 2. Correctness\n")
    P("CP vs Loop = max abs difference of the two fp32 outputs before timing (required < 1e-3). f64 = the worst "
      "implementation against the float64 reference with the same routing; PASS = allclose(rtol 1e-4, atol 1e-4 * "
      "max|ref|). official = float64 reference vs the output of the library's own module on the same tokens "
      "(wikitext routing, where that module was run).\n")
    P("| model | routing | N | max abs ref | CP vs Loop | check | eager max abs err vs f64 | eager rel err | graph max abs err | "
      "top-k flips | f64 vs official | guard flag | f64 verdict |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in results:
        ea, gr = c["eager"], c.get("graph", {})
        ok = all(v["pass"] for v in ea.values()) and all(v["pass"] for v in gr.values())
        P(f"| {c['spec'].name} | {c['routing']} | {c['N']} | {c['scale']:.3e} | {c['check_diff']:.2e} | "
          f"{'PASS' if c['check_pass'] else 'FAIL'} | {max(v['max_abs_err'] for v in ea.values()):.2e} | "
          f"{max(v['rel_err'] for v in ea.values()):.2e} | "
          f"{('%.2e' % max(v['max_abs_err'] for v in gr.values())) if gr else '-'} | {c['flips']} | "
          f"{'-' if c['official_diff'] is None else '%.2e' % c['official_diff']} | "
          f"{'SET' if c['guard_flag'] else 'clear'} | {'PASS' if ok else 'FAIL'} |")
    nchk = sum(c["check_pass"] for c in results)
    P(f"\nCP vs Loop check: **{nchk}/{len(results)} PASS** (max abs diff < {CHECK_TOL:g}).\n")
    P("## 3. End-to-end latency, eager (ms, CUDA-event total of the eight stages)\n")
    P("Speedup = baseline / CP.\n")
    P("| model | routing | N | max M_p | empty | CP | Static-Pad | Dyn-Pad | Loop (no-sync) | vs Static-Pad | vs Dyn-Pad | vs Loop |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in results:
        t = {n: c["eager"][n]["total_ms"] for n in ORDER}
        P(f"| {c['spec'].name} | {c['routing']} | {c['N']} | {c['max_rows']} | {c['empty']} | " +
          " | ".join(f"{t[n]:.3f}" for n in ORDER) + " | " +
          " | ".join(f"{t[n] / t['ours_nosync']:.2f}x" for n in ORDER[1:]) + " |")
    P("\n## 4. Stage breakdown, eager (ms, medians)\n")
    P("S2 includes the guard for CP. S3-S5 = gate_proj + up_proj + SwiGLU act + down_proj. S7 = shared expert "
      "(+ sigmoid gate for qwen), the same code in every implementation.\n")
    P("| model | routing | N | impl | S1 router | S2 dispatch+guard | S3a gate | S3b up | S4 act | S5 down | S3-S5 | "
      "S6 combine | S7 shared | total |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for c in results:
        for n in ORDER:
            r = c["eager"][n]
            st = r["stage_ms"]
            P(f"| {c['spec'].name} | {c['routing']} | {c['N']} | {LABEL[n]} | {st[0]:.3f} | {st[1]:.3f} | {st[2]:.3f} | "
              f"{st[3]:.3f} | {st[4]:.3f} | {st[5]:.3f} | {sum(st[2:6]):.3f} | {st[6]:.3f} | {st[7]:.3f} | "
              f"{r['total_ms']:.3f} |")
    P("\n## 5. Shared expert (+ gate) latency\n")
    P("in-layer = stage S7 of CP; isolated = the shared expert alone between two CUDA events; guard = CP's deferred "
      "guard alone.\n")
    P("| model | routing | N | S7 in-layer (ms) | isolated (ms) | share of CP total | CP guard (us) |")
    P("|---|---|---|---|---|---|---|")
    for c in results:
        r = c["eager"]["ours_nosync"]
        P(f"| {c['spec'].name} | {c['routing']} | {c['N']} | {r['stage_ms'][7]:.3f} | {c['shared_ms']:.3f} | "
          f"{100 * r['stage_ms'][7] / r['total_ms']:.1f}% | {c['guard_us']:.1f} |")
    P("\n## 6. CUDA-graph replay (ms, CUDA events around replay)\n")
    P("| model | routing | N | CP | Static-Pad | Dyn-Pad (oracle capacity) | Loop (no-sync) | vs Static-Pad | vs Dyn-Pad | vs Loop | "
      "CP eager / graph |")
    P("|---|---|---|---|---|---|---|---|---|---|---|")
    for c in results:
        if "graph" not in c:
            continue
        t = {n: c["graph"][n]["total_ms"] for n in ORDER}
        P(f"| {c['spec'].name} | {c['routing']} | {c['N']} | " + " | ".join(f"{t[n]:.3f}" for n in ORDER) + " | " +
          " | ".join(f"{t[n] / t['ours_nosync']:.2f}x" for n in ORDER[1:]) +
          f" | {c['eager']['ours_nosync']['total_ms'] / t['ours_nosync']:.2f}x |")
    sweep = os.path.join(os.path.dirname(path), "moe_real_bmm_capacity.md")
    if os.path.exists(sweep):
        with open(sweep) as f:
            P("\n" + f.read().rstrip())
    text = "\n".join(L) + "\n"
    with open(path, "w") as f:
        f.write(text)
    return text


# ---------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("record", nargs="?", default=os.path.join(os.path.dirname(HERE), "test", "moe_grouped.record.json"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "results"))
    ap.add_argument("--name", default="moe_real_qwen_deepseek")
    ap.add_argument("--models", default="qwen,deepseek")
    ap.add_argument("--tokens", default="1,8,32,128,512")
    ap.add_argument("--graph-tokens", default="1,8,32")
    ap.add_argument("--zipf", type=float, default=1.2)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--deepseek-compat", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))),
                                                              ".venv-moe", "compat-transformers-4.36"),
                    help="a transformers 4.36 install (pip --target) to run the official modeling_deepseek.py with")
    a = ap.parse_args()
    t_start = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    import safetensors
    import tokenizers
    import transformers
    from safetensors import safe_open
    import pyarrow.parquet as pq

    kdir = os.path.join(a.out, a.name + "_generated")
    os.makedirs(kdir, exist_ok=True)
    gpu = torch.cuda.get_device_name()
    env = {"gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__,
           "transformers": transformers.__version__, "safetensors": safetensors.__version__,
           "python": sys.version.split()[0], "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)}
    command = " ".join([os.path.relpath(sys.executable, os.getcwd())] + sys.argv)
    print(f"# bench_moe_real.py  started {time.strftime('%Y-%m-%d %H:%M:%S %z')}")
    print(f"# command: {command}")
    print(f"GPU {gpu} ({env['vram_gb']} GB), torch {env['torch']} (CUDA {env['cuda']}), triton {env['triton']}, "
          f"transformers {env['transformers']}, safetensors {env['safetensors']}, python {env['python']} ({sys.executable})")
    print(f"fp32 IEEE: torch.backends.cuda.matmul.allow_tf32 = {torch.backends.cuda.matmul.allow_tf32}")
    print(f"timing: {a.rounds} interleaved rounds x {a.iters} iterations, medians; CUDA events; warmup {a.warmup}")
    tokens = [int(t) for t in a.tokens.split(",")]
    gtokens = [int(t) for t in a.graph_tokens.split(",")]
    n_max = max(tokens)

    wpath = fetch(*WIKITEXT, kind="dataset")
    wdesc = describe(wpath)
    lines = pq.read_table(wpath).column("text").to_pylist()
    text = "\n\n".join(lines)
    print(f"\n== corpus {WIKITEXT[0]} {WIKITEXT[1]}\n   file {wpath}\n   {wdesc['bytes']:,d} bytes, sha256 {wdesc['sha256']}"
          f"\n   {len(lines)} rows, {len(text):,d} characters (rows joined with two newlines)")

    meta = {"env": env, "command": command, "rounds": a.rounds, "iters": a.iters, "wikitext": wdesc, "models": []}
    results = []
    for mname in a.models.split(","):
        repo, layer = MODELS[mname]
        print(f"\n{'=' * 100}\n== model {mname}: {repo}, block model.layers.{layer}.mlp")
        cpath = fetch(repo, "config.json")
        with open(cpath) as f:
            cfg = json.load(f)
        with open(fetch(repo, "model.safetensors.index.json")) as f:
            wmap = json.load(f)["weight_map"]
        pre = f"model.layers.{layer}.mlp."
        need = sorted(k for k in wmap if k == "model.embed_tokens.weight" or
                      (k.startswith("model.layers.") and int(k.split(".")[2]) <= layer))
        shards = sorted({wmap[k] for k in need})
        if len(shards) != 1:
            raise SystemExit(f"{repo}: the needed tensors are in {shards}, expected one shard")
        spath = fetch(repo, shards[0])
        tpath = fetch(repo, "tokenizer.json")
        files = {"config.json": describe(cpath), shards[0]: describe(spath), "tokenizer.json": describe(tpath)}
        for name, dsc in files.items():
            print(f"   file {name}: {dsc['bytes']:,d} bytes, sha256 {dsc['sha256']}"
                  f"{' (= HF blob name)' if dsc['blob'] == dsc['sha256'] else ''}\n        {dsc['path']}")
        spec = read_spec(mname, repo, layer, cfg, set(wmap))
        print(f"   config.json fields read: {json.dumps(spec.source)}")
        print(f"   -> E = {spec.E} routed experts, top-k = {spec.topk}, d_model = {spec.d}, d_ff = {spec.dff}; "
              f"shared: {spec.n_shared} expert(s) as one SwiGLU MLP of width {spec.dsh} ('{spec.shared_key}'), "
              f"shared gate: {'sigmoid(x @ shared_expert_gate)' if spec.shared_gate else 'none'}; "
              f"router: softmax over all {spec.E}, top-{spec.topk}, norm_topk_prob = {spec.norm_topk}")

        T = safe_open(spath, framework="pt")
        have = set(T.keys())
        missing = [k for k in need if k not in have]
        if missing:
            raise SystemExit(f"{shards[0]} lacks {missing[:5]}")
        groups = collections.OrderedDict()
        nbytes = 0
        for k in need:
            sl = T.get_slice(k)
            shape, dtype = tuple(sl.get_shape()), sl.get_dtype()
            nbytes += math.prod(shape) * 2 if dtype == "BF16" else 0
            pat = re.sub(r"experts\.\d+\.", "experts.<e>.", k)
            groups.setdefault((pat, shape, dtype), []).append(k)
        print(f"   tensors read from {shards[0]}: {len(need)} keys ({len(have)} in the shard), {nbytes:,d} bytes as stored")
        for (pat, shape, dtype), ks in groups.items():
            print(f"     {pat:58s} x{len(ks):<3d} {dtype} {list(shape)}")

        # Real tokens and hidden states.
        # The repository's tokenizer.json, run by the tokenizers library; BOS as the
        # repository's tokenizer_config.json asks (add_bos_token), its id checked against config.json.
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tpath)
        with open(fetch(repo, "tokenizer_config.json")) as f:
            tcfg = json.load(f)
        ids_all = tok.encode(text[:16 * n_max]).ids
        bos_note = "no BOS (tokenizer_config.json has no add_bos_token)"
        if tcfg.get("add_bos_token"):
            b = tcfg["bos_token"]
            bos = tok.token_to_id(b["content"] if isinstance(b, dict) else b)
            assert bos is not None and bos == cfg["bos_token_id"], (bos, cfg.get("bos_token_id"))
            ids_all = [bos] + ids_all
            bos_note = f"BOS {bos} prepended (tokenizer_config.json add_bos_token = true, = config.json bos_token_id)"
        ids = torch.tensor(ids_all[:n_max])
        assert ids.numel() == n_max
        t0 = time.time()
        x_real, front_keys = hidden_states(spec, cfg, T, need, ids)
        print(f"   tokens: tokenizer.json via tokenizers {tokenizers.__version__}, {bos_note}; first {n_max} ids of the "
              f"corpus; first 12: {ids[:12].tolist()} = "
              f"{[tok.decode([i], skip_special_tokens=False) for i in ids[:12].tolist()]!r}")
        print(f"   real hidden states: x = input of {pre[:-1]} for {n_max} tokens, shape {list(x_real.shape)}, "
              f"{time.time() - t0:.1f} s on CPU; |x| mean {x_real.abs().mean():.4f}, max {x_real.abs().max():.4f}, "
              f"row norm min {x_real.norm(dim=1).min():.3f} / max {x_real.norm(dim=1).max():.3f}; finite: {bool(torch.isfinite(x_real).all())}")
        official = None
        trace = (f"{n_max} tokens (tokenizer.json, {bos_note}); front end: embedding + "
                 f"{'layers.0 (attention + dense MLP) + ' if layer else ''}layers.{layer} attention + post_attention_layernorm.")
        if cfg.get("model_type") == "qwen2_moe":
            t0 = time.time()
            o_in, o_out, cls, miss, unexp = official_qwen(spec, os.path.dirname(cpath), T, need, ids)
            official = o_out
            din = (o_in - x_real).abs().max().item()
            print(f"   official cross-check (transformers {transformers.__version__} Qwen2MoeModel, {layer + 1} layer(s), "
                  f"block class {cls}): state dict missing {miss}, unexpected {unexp}; {time.time() - t0:.1f} s")
            print(f"     max |x(this script) - input of the official block| = {din:.3e}  (max |x| {o_in.abs().max():.3e})")
            trace += (f" Cross-checked with transformers {transformers.__version__} Qwen2MoeModel ({cls}): "
                      f"max abs difference of the block input {din:.2e}; its block output is the 'official' column.")
        elif os.path.exists(os.path.join(os.path.dirname(cpath), "modeling_deepseek.py")) and os.path.isdir(a.deepseek_compat):
            t0 = time.time()
            mpath = os.path.join(os.path.dirname(cpath), "modeling_deepseek.py")
            mdesc = describe(mpath)
            files["modeling_deepseek.py"] = mdesc
            o = official_deepseek(spec, os.path.dirname(cpath), spath, ids, a.deepseek_compat, kdir)
            official = o["out"]
            din = (o["in"] - x_real).abs().max().item()
            print(f"   official cross-check: the repository's modeling_deepseek.py, UNMODIFIED (trust_remote_code; "
                  f"{mdesc['bytes']:,d} bytes, sha256 {mdesc['sha256']}), run under transformers {o['transformers']} "
                  f"({a.deepseek_compat}); DeepseekModel, {layer + 1} layer(s), block class {o['block']}, attention "
                  f"{o['attention']}; {o['loaded']} tensors loaded, state dict missing {o['missing']}, unexpected "
                  f"{o['unexpected']}; {time.time() - t0:.1f} s")
            print(f"     max |x(this script) - input of the official block| = {din:.3e}  (max |x| {o['in'].abs().max():.3e})")
            trace += (f" Cross-checked with the repository's unmodified modeling_deepseek.py (remote code) under "
                      f"transformers {o['transformers']} ({o['block']}, {o['attention']}): max abs difference of the "
                      f"block input {din:.2e}; its block output is the 'official' column.")
        else:
            print(f"   official cross-check: NOT RUN (no modeling_deepseek.py in the snapshot or no {a.deepseek_compat}).")
            trace += " Official module not run: no 'official' column for this model."
        meta["models"].append({"spec": spec, "files": files, "trace_note": trace})

        t0 = time.time()
        layer_ = Layer(spec, T, seed=2026, zipf_s=a.zipf)
        wbytes = sum(t.numel() * 4 for t in (layer_.wg, layer_.wu, layer_.wd, layer_.wr_real, layer_.sg, layer_.su, layer_.sd))
        print(f"   block weights on {DEV} as fp32: gate_proj {list(layer_.wg.shape)}, up_proj {list(layer_.wu.shape)}, "
              f"down_proj {list(layer_.wd.shape)}, router {list(layer_.wr_real.shape)}, shared {list(layer_.sg.shape)} / "
              f"{list(layer_.sd.shape)}{', shared gate ' + str(list(layer_.sgate.shape)) if layer_.sgate is not None else ''}: "
              f"{wbytes / 2 ** 30:.3f} GiB, {time.time() - t0:.1f} s; cuda allocated {torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB")
        del T
        k_in = generate_kernels(a.record, kdir, f"{mname}_gate_up_skip", spec.E, spec.dff, spec.d)
        k_down = generate_kernels(a.record, kdir, f"{mname}_down_skip", spec.E, spec.d, spec.dff)
        nosync = OursNoSync(layer_, k_in, k_down)
        loop = LoopNoSync(layer_)
        impls = [nosync, PaddedCublas(layer_, True), PaddedCublas(layer_, False), loop]
        print(f"   kernels: gate/up N={k_in.N} K={k_in.K}, down N={k_down.N} K={k_down.K}; buckets "
              f"{[(b[1], b[2], b[3]) for b in k_in.BUCKETS]} (M_p lo, hi, BLOCK_M), scope {k_in.M_SCOPE}")

        for routing in ROUTINGS:
            layer_.set_routing(routing)
            for N in tokens:
                if routing == "wikitext":
                    x = x_real[:N].to(DEV).contiguous()
                else:
                    x = torch.randn(N, spec.d, generator=torch.Generator().manual_seed(1000 + N)).to(DEV)
                ref, topi, flips, gerr = reference(layer_, x)
                counts = torch.bincount(topi.reshape(-1), minlength=spec.E).tolist()
                scale = ref.abs().max().item()
                tag = f"[{mname} {routing:8s} N={N:4d}]"
                # Correctness before any timing: CP vs Loop (no-sync).
                o_cp = run_once(nosync, x)[0]
                o_lp = run_once(loop, x)[0]
                diff = (o_cp - o_lp).abs().max().item()
                okc = diff < CHECK_TOL
                flag = bool(nosync.flag.item())
                odiff = None
                if routing == "wikitext" and official is not None:
                    odiff = (ref.cpu() - official[:N].double()).abs().max().item()
                print(f"{tag} check: CP vs Loop(no-sync) max_abs_diff = {diff:.3e} (< {CHECK_TOL:g}) -> "
                      f"{'PASS' if okc else 'FAIL'} (relative to max|ref| {diff / scale:.2e}) | CP vs f64 {(o_cp.double() - ref).abs().max().item():.3e}, "
                      f"Loop vs f64 {(o_lp.double() - ref).abs().max().item():.3e}, max|ref| {scale:.3e}, "
                      f"top-k flips {flips}, guard flag {'SET' if flag else 'clear'}" +
                      ("" if odiff is None else f", f64 vs official block {odiff:.3e}"), flush=True)
                del o_cp, o_lp
                c = {"spec": spec, "routing": routing, "N": N, "rows": N * spec.topk, "max_rows": max(counts),
                     "empty": counts.count(0), "pad_dyn": spec.E * max(counts) / (N * spec.topk),
                     "pad_static": spec.E / spec.topk, "flips": flips, "gate_err": gerr, "scale": scale,
                     "check_diff": diff, "check_pass": okc, "guard_flag": flag, "official_diff": odiff}
                c["eager"] = bench_eager(impls, x, ref, scale, a)
                c["guard_flag"] = c["guard_flag"] or bool(nosync.flag.item())
                c["shared_ms"] = bench_shared(layer_, x, a)
                g = [nosync.guard_only(x) for _ in range(a.warmup + a.rounds * a.iters)][a.warmup:]
                c["guard_us"] = med(g)
                if N in gtokens:
                    c["graph"] = bench_graph(impls, x, ref, scale, max(counts), a)
                results.append(c)
                t = c["eager"]
                st = t["ours_nosync"]["stage_ms"]
                print(f"{tag} max M_p={max(counts):4d} empty={counts.count(0):2d} | eager ms " +
                      " ".join(f"{LABEL[n].split()[0]}={t[n]['total_ms']:.3f}" for n in ORDER) +
                      (" | graph ms " + " ".join(f"{LABEL[n].split()[0]}={c['graph'][n]['total_ms']:.3f}" for n in ORDER)
                       if "graph" in c else ""))
                print(f"{tag}   CP stages ms: S1 router {st[0]:.3f} | S2 dispatch+guard {st[1]:.3f} | S3a gate {st[2]:.3f} "
                      f"S3b up {st[3]:.3f} S4 act {st[4]:.3f} S5 down {st[5]:.3f} (S3-S5 {sum(st[2:6]):.3f}) | "
                      f"S6 combine {st[6]:.3f} | S7 shared{'+gate' if spec.shared_gate else ''} {st[7]:.3f} "
                      f"(isolated {c['shared_ms']:.3f}) | f64 ok "
                      f"{all(v['pass'] for v in t.values()) and all(v['pass'] for v in c.get('graph', {}).values())}",
                      flush=True)
                write_csv(os.path.join(a.out, a.name + ".csv"), results)
                del x, ref
                torch.cuda.empty_cache()
        del layer_, impls, nosync, loop, k_in, k_down, x_real, official
        torch.cuda.empty_cache()

    write_csv(os.path.join(a.out, a.name + ".csv"), results)
    text = write_md(os.path.join(a.out, a.name + ".md"), meta, results)
    print("\n" + "=" * 100 + "\n" + text)
    nchk = sum(c["check_pass"] for c in results)
    f64 = [v["pass"] for c in results for v in list(c["eager"].values()) + list(c.get("graph", {}).values())]
    flags = sum(c["guard_flag"] for c in results)
    print(f"SUMMARY: CP vs Loop(no-sync) check {nchk}/{len(results)} PASS (max abs diff < {CHECK_TOL:g}); "
          f"float64 reference {sum(f64)}/{len(f64)} runs PASS; guard flags set: {flags}")
    print(f"wrote {os.path.join(a.out, a.name)}.csv, .md; kernels in {kdir}")
    print(f"# finished {time.strftime('%Y-%m-%d %H:%M:%S %z')}, elapsed {time.time() - t_start:.1f} s")
    return 0 if nchk == len(results) and all(f64) and not flags else 1


if __name__ == "__main__":
    sys.exit(main())
