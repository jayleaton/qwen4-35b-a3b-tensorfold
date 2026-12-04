"""Bytes a decode step reads from a checkpoint, by part, from its safetensors headers alone.

decode_bytes.py MODEL_DIR [STREAMS ...]

Routed experts: top-k of the experts a layer per token (weights, block scales and global scales as stored); with S
streams, the expected distinct experts a layer, E(1 - (1 - k/E)^S). Everything else a step reads once: attention (GDN
and QSA projections, norms, conv), hyper-connections (every *hyper_connection* tensor), the head (lm_head), the
shared expert, the router (mlp.gate) and the PLE layer's dense part; the n-gram rows (16 a token) and the embedding row
are per stream. The MTP layer is left out: it is the drafter's cost, not the target's. State: the GDN recurrent
state is read and written each step (fp32), per stream.
"""

import json
import struct
import sys
from collections import defaultdict
from pathlib import Path

DT = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1, "I8": 1, "I64": 8, "F4": 0.5}


def headers(model: Path):
    for f in sorted(model.glob("*.safetensors")):
        with f.open("rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            for k, v in json.loads(h.read(n)).items():
                if k != "__metadata__":
                    yield k, v["dtype"], v["shape"], v["data_offsets"][1] - v["data_offsets"][0]


def part(name: str) -> str:
    if name.startswith("mtp.") or "visual" in name:
        return "skip"
    if ".mlp.experts." in name:
        return "routed"
    if "hyper_connection" in name:
        return "hyper-conn"
    if name.startswith("lm_head"):
        return "head"
    if "embed_tokens" in name:
        return "embed"
    if "shared_expert" in name:
        return "shared"
    if name.endswith("mlp.gate.weight"):
        return "router"
    if ".ple." in name:
        return "ngram" if "ngram_embedding.shard" in name else "ple"
    if "linear_attn" in name or "self_attn" in name or "layernorm" in name or name.endswith("norm.weight"):
        return "attn"
    return "other"


def main():
    model = Path(sys.argv[1])
    streams = [int(s) for s in sys.argv[2:]] or [1, 16]
    cfg = json.loads((model / "config.json").read_text())
    text = cfg.get("text_config", cfg)
    experts, top_k = text["num_experts"], text["num_experts_per_tok"]
    total, rows = defaultdict(int), {}
    for name, dtype, shape, nbytes in headers(model):
        total[part(name)] += nbytes
        if part(name) in ("embed", "ngram"):
            rows[part(name)] = nbytes // shape[0]  # one row's bytes
    # GDN state: linear layers x value heads x key dim x value dim x fp32, read and written
    linear = sum(1 for t in text.get("layer_types", []) if t == "linear_attention")
    state = 2 * linear * text["linear_num_value_heads"] * text["linear_key_head_dim"] * text["linear_value_head_dim"] * 4
    ngram_row = rows.get("ngram", 0)
    per_stream = {"embed row": rows.get("embed", 0), "n-gram rows (16)": 16 * ngram_row, "GDN state r/w": state}
    once = {k: total[k] for k in ("attn", "hyper-conn", "head", "shared", "router", "ple", "other")}
    report = {"routed_total_gb": total["routed"] / 1e9, "experts": experts, "top_k": top_k, "steps": {}}
    for s in streams:
        distinct = experts * (1 - (1 - top_k / experts) ** s)
        routed = total["routed"] * distinct / experts
        step = {"routed": routed, **once, **{k: v * s for k, v in per_stream.items()}}
        report["steps"][s] = {
            "distinct_experts_a_layer": distinct,
            "gb": {k: round(v / 1e9, 4) for k, v in step.items()},
            "total_gb": sum(step.values()) / 1e9,
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
