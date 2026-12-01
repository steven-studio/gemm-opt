#!/usr/bin/env python3
"""Compile the grouped-GEMM kernels of a record once and keep the compiler's output.

    export_artifacts.py RECORD.json OUTDIR [--function F] [--nest N]
                        [--thresholds 16,64 | --fixed-block-m B]

This is the offline step of the triton target, and it is outside the pipeline: gemm-opt and
the host shim (lib/Backend) run no Python. It generates the kernels with
grouped_gemm_triton.py, launches each bucket once so that Triton compiles it, and copies
NAME.ptx, NAME.json and NAME.ttir of each kernel from Triton's cache into OUTDIR. Those are
the files `gemm-opt --target=triton --triton-artifacts=OUTDIR` reads.

The kernels are compiled for the buffers of this script: contiguous X [T, K], W [E, K, N]
and C [R, N], so the strides that are 1 here are constants in the kernels, and the pointers
are aligned as torch allocates them. The manifest records what each kernel was compiled
for, and the host shim refuses a run that differs. Needs CUDA, torch and triton.
"""
import argparse
import glob
import importlib.util
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("record")
    ap.add_argument("outdir")
    ap.add_argument("--function")
    ap.add_argument("--nest", type=int)
    ap.add_argument("--thresholds", default="16,64")
    ap.add_argument("--fixed-block-m", type=int)
    args = ap.parse_args()

    cache = tempfile.mkdtemp(prefix="triton-export-")
    os.environ["TRITON_CACHE_DIR"] = cache  # Before triton is imported.
    sys.path.insert(0, HERE)
    import grouped_gemm_triton as gen
    import torch

    with open(args.record) as f:
        g = gen.read_record(json.load(f), args.function, args.nest)
    g.buckets = gen.make_buckets(g, [int(t) for t in args.thresholds.split(",") if t], args.fixed_block_m)
    # Triton reads a kernel's source from its file, so the generated module is one.
    source = os.path.join(cache, "generated_kernels.py")
    with open(source, "w") as f:
        f.write(gen.generate(g))
    spec = importlib.util.spec_from_file_location("generated_kernels", source)
    generated = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generated)

    dev = "cuda"
    tokens = 8
    x = torch.randn(tokens, g.k, device=dev)
    w = torch.randn(g.groups, g.k, g.n, device=dev)
    # One launch per bucket: group 0 has the bucket's largest row count, the others none.
    for b in g.buckets:
        rows = torch.zeros(g.groups, dtype=torch.int32, device=dev)
        rows[0] = b.hi
        offsets = torch.zeros(g.groups, dtype=torch.int32, device=dev)
        ids = torch.zeros(b.hi, dtype=torch.int32, device=dev)
        c = torch.zeros(b.hi, g.n, device=dev)
        generated.grouped_gemm(x, w, c, ids, offsets, rows)
    torch.cuda.synchronize()

    os.makedirs(args.outdir, exist_ok=True)
    for b in g.buckets:
        name = f"grouped_gemm_{b.name}"
        for ext in ("ptx", "json", "ttir"):
            found = glob.glob(os.path.join(cache, "*", f"{name}.{ext}"))
            if len(found) != 1:
                print(f"{name}.{ext}: {len(found)} files in Triton's cache, expected 1", file=sys.stderr)
                return 1
            shutil.copy(found[0], os.path.join(args.outdir, f"{name}.{ext}"))
        print(f"{name}: ptx, json, ttir")
    shutil.rmtree(cache)
    return 0


if __name__ == "__main__":
    sys.exit(main())
