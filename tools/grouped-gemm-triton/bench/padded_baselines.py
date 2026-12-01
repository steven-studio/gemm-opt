"""B0: the affine rewrite of the grouped GEMM, for the benchmarks.

The grouped GEMM's row count M_p and its gather X[ids[offs[p] + i]] are read from memory,
so the nest is not a static control part: an affine compiler (MLIR affine, Pluto, Polly)
needs it rewritten first. The rewrite is the usual one: gather the rows into a buffer
padded to the capacity CAP (zeros past M_p), run the dense batched GEMM
Yp[E, CAP, N] = Xp[E, CAP, K] @ W[E, K, N] (a static, affine nest), and scatter-add the
first M_p rows of each group back into C. Every stage is counted.

Same call signature as the generated `grouped_gemm(x, w, c, ids, offs, rows)`. No host
sync, except `pad_to_max` (pads to max_p M_p instead of CAP, which needs it). The dense
stage is one of:

  bmm      torch.bmm (cuBLAS SGEMM; this GPU has no TF32, so IEEE fp32 like the kernels).
  tri<B>   a dense batched Triton kernel with the generated fixed<B> kernel's tile
           (BLOCK_M/N/K, warps), its program order and its K loop, without the gather and
           the M mask.
  same<B>  the generated fixed<B> kernel itself on the padded buffer (identity ids,
           offsets p*CAP, every M_p = CAP): the code is the compact version's, only the
           work differs.

Assumes the groups' rows are packed: sum_p M_p == len(ids) (the bench inputs are).
"""

import torch
import triton
import triton.language as tl


@triton.jit
def dense_bmm_kernel(a_ptr, b_ptr, c_ptr,
                     stride_ae, stride_am, stride_ak, stride_be, stride_bk, stride_bn,
                     stride_ce, stride_cm, stride_cn,
                     CAP: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """C[p] = A[p] @ B[p], A: [E, CAP, K]. Program (item, pid_n), item = p * CAP/BLOCK_M +
    row block, as the generated dispatcher orders its work items."""
    item = tl.program_id(0)
    pid_n = tl.program_id(1)
    per = CAP // BLOCK_M
    p = item // per
    row0 = (item % per) * BLOCK_M
    offs_m = row0 + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_n = offs_n < N
    a_rows = a_ptr + p.to(tl.int64) * stride_ae + offs_m[:, None].to(tl.int64) * stride_am
    b_grp = b_ptr + p.to(tl.int64) * stride_be
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + offs_k
        a = tl.load(a_rows + kk[None, :] * stride_ak, mask=kk[None, :] < K, other=0.0)
        b = tl.load(b_grp + kk[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                    mask=(kk[:, None] < K) & mask_n[None, :], other=0.0)
        acc += tl.dot(a, b, input_precision="ieee")
    c_ptrs = (c_ptr + p.to(tl.int64) * stride_ce + offs_m[:, None].to(tl.int64) * stride_cm
              + offs_n[None, :] * stride_cn)
    tl.store(c_ptrs, acc, mask=mask_n[None, :])


class Padded:
    """B0. `dense` in {'bmm', 'tri', 'same'}; `tile` = the generated fixed module whose tile
    'tri' copies and whose kernel 'same' runs."""

    def __init__(self, E, N, K, cap, dense, tile=None, pad_to_max=False):
        self.E, self.N, self.K, self.cap, self.dense = E, N, K, cap, dense
        self.pad_to_max = pad_to_max
        self.tile = tile
        if dense in ("tri", "same"):
            (name, _, _, bm, bn, bk, warps), = tile.BUCKETS
            assert cap % bm == 0, "CAP must be a multiple of BLOCK_M"
            self.bm, self.bn, self.bk, self.warps, self.kname = bm, bn, bk, warps, name
        if dense == "same":
            dev = "cuda"
            per = cap // self.bm
            self.same_ids = torch.arange(E * cap, dtype=torch.int32, device=dev)
            self.same_offs = torch.arange(E, dtype=torch.int32, device=dev) * cap
            self.same_rows = torch.full((E,), cap, dtype=torch.int32, device=dev)
            self.same_wg = torch.arange(E, dtype=torch.int32, device=dev).repeat_interleave(per)
            self.same_wr = (torch.arange(per, dtype=torch.int32, device=dev) * self.bm).repeat(E)

    # The three stages, separately callable for the breakdown.
    def pad(self, x, ids, offs, rows):
        E, R = self.E, ids.numel()
        cap = self.cap
        if self.pad_to_max:
            cap = max(1, int(rows.max().item()))
        dev = x.device
        grp = torch.repeat_interleave(torch.arange(E, device=dev), rows.long(), output_size=R)
        start = torch.cumsum(rows.long(), 0) - rows.long()
        local = torch.arange(R, device=dev) - start[grp]
        pos = offs.long()[grp] + local          # rows of C and of ids
        dst = grp * cap + local                 # rows of the padded buffer
        xp = torch.zeros(E * cap, self.K, device=dev, dtype=x.dtype)
        xp.index_copy_(0, dst, x.index_select(0, ids.long()[pos]))
        return xp, cap, pos, dst

    def gemm(self, xp, cap, w):
        E, N, K = self.E, self.N, self.K
        if self.dense == "bmm":
            return torch.bmm(xp.view(E, cap, K), w).view(E * cap, N)
        yp = torch.empty(E * cap, N, device=xp.device, dtype=xp.dtype) if self.dense == "tri" else \
            torch.zeros(E * cap, N, device=xp.device, dtype=xp.dtype)
        grid = (E * (cap // self.bm), triton.cdiv(N, self.bn))
        if self.dense == "tri":
            a, y = xp.view(E, cap, K), yp.view(E, cap, N)
            dense_bmm_kernel[grid](a, w, y, a.stride(0), a.stride(1), a.stride(2),
                                   w.stride(0), w.stride(1), w.stride(2),
                                   y.stride(0), y.stride(1), y.stride(2),
                                   CAP=cap, N=N, K=K, BLOCK_M=self.bm, BLOCK_N=self.bn,
                                   BLOCK_K=self.bk, num_warps=self.warps)
        else:
            self.tile.KERNELS[self.kname][grid](
                xp, w, yp, self.same_ids, self.same_offs, self.same_wg, self.same_wr, self.same_rows,
                xp.stride(0), xp.stride(1), w.stride(0), w.stride(1), w.stride(2),
                yp.stride(0), yp.stride(1),
                N=N, K=K, BLOCK_M=self.bm, BLOCK_N=self.bn, BLOCK_K=self.bk, num_warps=self.warps)
        return yp

    def scatter(self, c, yp, pos, dst):
        c.index_add_(0, pos, yp.index_select(0, dst))

    def grouped_gemm(self, x, w, c, ids, offs, rows, check_inputs=True):
        xp, cap, pos, dst = self.pad(x, ids, offs, rows)
        yp = self.gemm(xp, cap, w)
        self.scatter(c, yp, pos, dst)
        return c
