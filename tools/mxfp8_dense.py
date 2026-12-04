"""A modelopt checkpoint with its dense projections as MXFP8: attention (GDN, QSA, the indexer) and the shared expert.

mxfp8_dense.py SRC_DIR DST_DIR

SRC is RadixArk/Qwen4-35B-A3B-NVFP4 (routed experts NVFP4, everything else BF16). Each targeted BF16 weight [n, k]
becomes `weight` as E4M3 codes and `weight_scale` as one UE8M0 byte a 32 inputs (2^(byte - 127)), the layout
TensorFold's CUDA loader reads (zig/src/families/flashnext/cuda_projection_load.zig): the scale is the smallest power
of two that keeps the group's largest magnitude within E4M3's 448, codes round to nearest even. Routed experts, the
n-gram table, norms, gates, hyper-connections, the head, the embedding and the MTP layer are copied as stored.
`quantized_layers` (config.json and hf_quant_config.json) gains an MXFP8 g32 row a converted projection.
"""

import json
import re
import shutil
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

E4M3_MAX = 448.0
TARGET = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.("
    r"linear_attn\.(in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)"
    r"|self_attn\.(q_proj|k_proj|v_proj|o_proj|indexer\.index_qk_proj)"
    r"|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))\.weight$"
)


def mxfp8(w: torch.Tensor):
    n, k = w.shape
    assert k % 64 == 0, f"k {k} not a multiple of 64"
    x = w.float().view(n, k // 32, 32)
    amax = x.abs().amax(-1, keepdim=True)
    e = torch.where(amax > 0, torch.ceil(torch.log2(amax / E4M3_MAX)), torch.full_like(amax, -127.0))
    e = e.clamp(-127, 127)
    codes = (x / torch.exp2(e)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).view(n, k)
    scales = (e + 127).to(torch.uint8).view(n, k // 32)
    return codes.contiguous(), scales.contiguous()


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.suffix != ".safetensors" and f.name not in ("config.json", "hf_quant_config.json"):
            shutil.copy2(f, dst / f.name)
        elif f.is_dir() and not f.name.startswith("."):
            shutil.copytree(f, dst / f.name, dirs_exist_ok=True)
    index = json.loads((src / "model.safetensors.index.json").read_text())
    converted, err_max = [], 0.0
    for shard in sorted(src.glob("*.safetensors")):
        out = {}
        with safe_open(shard, framework="pt") as f:
            for name in f.keys():
                t = f.get_tensor(name)
                if TARGET.match(name) and t.dtype == torch.bfloat16:
                    codes, scales = mxfp8(t)
                    back = codes.float().view(t.shape[0], -1, 32) * torch.exp2(scales.float() - 127).unsqueeze(-1)
                    ref = t.float().view_as(back)
                    err_max = max(err_max, ((back - ref).abs().amax() / ref.abs().amax().clamp_min(1e-30)).item())
                    out[name] = codes
                    out[name[: -len("weight")] + "weight_scale"] = scales
                    index["weight_map"][name[: -len("weight")] + "weight_scale"] = shard.name
                    converted.append(name[: -len(".weight")])
                else:
                    out[name] = t
        save_file(out, dst / shard.name, metadata={"format": "pt"})
        print(f"{shard.name}: {len(out)} tensors", flush=True)
    (dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    for cfg_name in ("config.json", "hf_quant_config.json"):
        p = src / cfg_name
        if not p.exists():
            continue
        cfg = json.loads(p.read_text())
        q = cfg.get("quantization_config", cfg.get("quantization", cfg))
        layers = q.setdefault("quantized_layers", {})
        for name in converted:
            layers[name] = {"quant_algo": "MXFP8", "group_size": 32}
        (dst / cfg_name).write_text(json.dumps(cfg, indent=2))
    print(f"converted {len(converted)} projections; largest group error / group max {err_max:.4f}")


if __name__ == "__main__":
    main()
