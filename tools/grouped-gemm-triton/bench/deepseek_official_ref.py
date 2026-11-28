#!/usr/bin/env python3
"""Run the UNMODIFIED official modeling_deepseek.py of deepseek-ai/deepseek-moe-16b-base
(repository code, i.e. trust_remote_code) on a token sequence and save the input and the
output of its MoE block. Helper of bench_moe_real.py, run as a subprocess with a
transformers of the file's own generation on PYTHONPATH (config.json: transformers 4.36.0;
the file does not import under transformers 5).

  PYTHONPATH=.venv-moe/compat-transformers-4.36 python deepseek_official_ref.py \
      SNAPSHOT_DIR SHARD.safetensors LAYER IDS.json OUT.pt

The two repository files are imported as a package straight from the snapshot directory,
so that the file's own `if is_flash_attn_2_available()` guard decides about flash_attn
(transformers' loader refuses the file up front when flash_attn is not installed).
Weights: the real tensors of the shard, fp32, CPU. Attention: the file's default (eager).
"""
import importlib.util
import json
import sys

import torch
import transformers
from safetensors import safe_open


def main():
    snap, shard, layer, ids_path, out_path = sys.argv[1:6]
    layer = int(layer)
    spec = importlib.util.spec_from_file_location("deepseek_official", snap + "/configuration_deepseek.py",
                                                  submodule_search_locations=[snap])
    pkg = importlib.util.module_from_spec(spec)      # A package whose path is the snapshot.
    sys.modules["deepseek_official"] = pkg
    cfg_mod = importlib.import_module("deepseek_official.configuration_deepseek")
    mod = importlib.import_module("deepseek_official.modeling_deepseek")
    cfg = cfg_mod.DeepseekConfig.from_json_file(snap + "/config.json")
    cfg.num_hidden_layers = layer + 1
    model = mod.DeepseekModel(cfg).eval()
    T = safe_open(shard, framework="pt")
    sd = {}
    for k in T.keys():
        if k == "model.embed_tokens.weight" or (k.startswith("model.layers.") and int(k.split(".")[2]) <= layer):
            sd[k[len("model."):]] = T.get_tensor(k).float()
    res = model.load_state_dict(sd, strict=False)
    blk = model.layers[layer].mlp
    cap = {}
    blk.register_forward_pre_hook(lambda m, a: cap.__setitem__("in", a[0].detach().clone()))
    blk.register_forward_hook(lambda m, a, o: cap.__setitem__("out", o.detach().clone()))
    with open(ids_path) as f:
        ids = torch.tensor(json.load(f))
    with torch.no_grad():
        model(input_ids=ids[None])
    torch.save({"in": cap["in"][0], "out": cap["out"][0], "block": type(blk).__name__,
                "attention": type(model.layers[layer].self_attn).__name__,
                "missing": list(res.missing_keys), "unexpected": list(res.unexpected_keys),
                "loaded": len(sd), "transformers": transformers.__version__, "file": mod.__file__}, out_path)


if __name__ == "__main__":
    main()
