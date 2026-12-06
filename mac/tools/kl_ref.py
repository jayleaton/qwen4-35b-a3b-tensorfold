"""The HF BF16 reference that kl.py scores a served build against (kl.py --make-ref).

transformers' Qwen4-35B-A3B on the CPU, from the public Qwen/Qwen4-35B-A3B BF16 release, memory-mapped in place: the
fused expert stacks and the sharded n-gram table are read from the safetensors files and applied as transformers
applies them, so no tensor is copied into RAM. The text is the wikitext-2 (raw) test split, pinned by revision and
sha256, joined as released and tokenized in one pass with the checkpoint's tokenizer, cut into ROWS windows of TOKENS
tokens spread evenly over it. Each window is one teacher-forced forward; the output holds, per position, the 128 best
log-probabilities and their ids, and the probability mass outside them.
"""

import hashlib
import json
import math
import struct
import time
import urllib.request
from pathlib import Path

WIKITEXT = {
    "url": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/"
    "wikitext-2-raw-v1/test-00000-of-00001.parquet",
    "size": 732610,
    "sha256": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
}
TOP = 128


def wikitext(cache: Path) -> Path:
    path = cache / "wikitext-2-raw-v1-test.parquet"
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(WIKITEXT["url"], timeout=120) as r:
            path.with_suffix(".part").write_bytes(r.read())
        path.with_suffix(".part").rename(path)
    data = path.read_bytes()
    if len(data) != WIKITEXT["size"] or hashlib.sha256(data).hexdigest() != WIKITEXT["sha256"]:
        raise SystemExit(f"{path} is not the pinned wikitext-2 test split: delete it and run again")
    return path


def windows(checkpoint: Path, parquet: Path, rows: int, tokens: int):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    text = "".join(pq.read_table(parquet).column("text").to_pylist())
    tok = next((p for p in (checkpoint / "tokenizer.json", checkpoint / "tokenizer-compat" / "tokenizer.json")
                if p.exists()), None)
    if tok is None:
        raise SystemExit(f"{checkpoint}: no tokenizer.json or tokenizer-compat/tokenizer.json")
    ids = Tokenizer.from_file(str(tok)).encode(text, add_special_tokens=False).ids
    step = (len(ids) - tokens) // max(rows - 1, 1)
    return [ids[i * step : i * step + tokens] for i in range(rows)]


def model(root: Path):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from accelerate import init_empty_weights
    from torch import nn
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    import warnings

    warnings.filterwarnings("ignore", message="The given NumPy array is not writable")  # read-only maps, never written
    entries, maps = {}, {}
    for f in sorted(root.glob("*.safetensors")):
        with f.open("rb") as h:
            n = struct.unpack("<Q", h.read(8))[0]
            for k, v in json.loads(h.read(n)).items():
                if k != "__metadata__":
                    entries[k] = (f, 8 + n, v)

    def tensor(name):
        f, base, v = entries[name]
        if f not in maps:
            maps[f] = np.memmap(f, dtype=np.uint8, mode="r")
        a, b = v["data_offsets"]
        code = {"BF16": np.int16, "F32": np.float32, "I64": np.int64}[v["dtype"]]
        t = torch.from_numpy(maps[f][base + a : base + b].view(code).reshape(v["shape"]))
        return t.view(torch.bfloat16) if v["dtype"] == "BF16" else t

    class Experts(nn.Module):
        def __init__(self, stem, n, act):
            super().__init__()
            self.gate_up, self.down = tensor(stem + ".gate_up_proj"), tensor(stem + ".down_proj")
            self.n, self.act = n, act

        def forward(self, hidden_states, top_k_index, top_k_weights):
            out = torch.zeros_like(hidden_states)
            mask = F.one_hot(top_k_index, num_classes=self.n + 1).permute(2, 1, 0)
            for e in torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()[:, 0].tolist():
                if e == self.n:
                    continue
                pos, tok = torch.where(mask[e])
                x = hidden_states[tok]
                gate, up = F.linear(x, self.gate_up[e].to(x.dtype)).chunk(2, dim=-1)
                y = F.linear(self.act(gate) * up, self.down[e].to(x.dtype)) * top_k_weights[tok, pos, None]
                out.index_add_(0, tok, y.to(out.dtype))
            return out

    class ShardedRows(nn.Module):
        def __init__(self, shards):
            super().__init__()
            self.shards = shards
            self.starts = torch.tensor([0] + [int(t.shape[0]) for t in shards]).cumsum(0)

        @property
        def weight(self):
            return self.shards[0]

        def forward(self, ids):
            flat = ids.reshape(-1)
            which = torch.searchsorted(self.starts, flat, right=True) - 1
            rows = torch.stack([self.shards[w][i - self.starts[w]] for w, i in zip(which.tolist(), flat.tolist())])
            return rows.reshape(*ids.shape, -1)

    cfg = Qwen4MoeTextConfig(**json.loads((root / "config.json").read_text())["text_config"])
    cfg._attn_implementation = "eager"
    with init_empty_weights(include_buffers=False):
        m = M.Qwen4MoeForCausalLM(cfg)
    act = M.ACT2FN[cfg.hidden_act]
    for i, layer in enumerate(m.model.layers):
        layer.mlp.experts = Experts(f"model.language_model.layers.{i}.mlp.experts", cfg.num_experts, act)
    for name, _ in list(m.named_modules()):
        if name.endswith("ple_embedding.ngram_embedding"):
            stem = "model.language_model." + name[len("model.") :]
            shards = [tensor(f"{stem}.shard_{k}.weight") for k in range(cfg.split_ngram_parts)]
            m.get_submodule(name.rsplit(".", 1)[0]).ngram_embedding = ShardedRows(shards)
    for name, p in list(m.named_parameters()):
        key = "model.language_model." + name[len("model.") :] if name.startswith("model.") else name
        t = tensor(key)
        if tuple(t.shape) != tuple(p.shape):
            raise SystemExit(f"{name}: checkpoint {tuple(t.shape)}, model {tuple(p.shape)}")
        owner, leaf = m.get_submodule(name.rsplit(".", 1)[0]), name.rsplit(".", 1)[1]
        owner._parameters[leaf] = nn.Parameter(t if "embed_tokens" in name else t.clone(), requires_grad=False)
    return m.eval()


def save(path: Path, tensors):
    """A safetensors file from {name: (dtype, shape, bytes)}."""
    header, offset = {}, 0
    for name, (dtype, shape, data) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        for _, _, data in tensors.values():
            f.write(data)


def make(checkpoint: Path, out: Path, rows: int, tokens: int, threads: int):
    import torch

    torch.set_num_threads(threads)
    wins = windows(checkpoint, wikitext(out.parent / ".kl-cache"), rows, tokens)
    t0 = time.time()
    m = model(checkpoint)
    print(f"model mapped in {time.time() - t0:.0f} s", flush=True)
    ids, top_lp, top_ix, resid = [], [], [], []
    for b, w in enumerate(wins):
        t0 = time.time()
        with torch.no_grad():
            lp = torch.log_softmax(m(input_ids=torch.tensor([w]), use_cache=False).logits[0].float(), dim=-1)
        v, i = torch.topk(lp, TOP, dim=-1)
        ids.append(torch.tensor(w, dtype=torch.int32))
        top_lp.append(v)
        top_ix.append(i.to(torch.int32))
        resid.append((1.0 - v.exp().sum(-1)).clamp_min(0.0))
        print(f"window {b}: {tokens} tokens in {time.time() - t0:.0f} s", flush=True)
    save(out, {
        "ids": ("I32", [rows, tokens], torch.stack(ids).numpy().tobytes()),
        "top_lp": ("F32", [rows, tokens, TOP], torch.stack(top_lp).numpy().tobytes()),
        "top_ix": ("I32", [rows, tokens, TOP], torch.stack(top_ix).numpy().tobytes()),
        "residual": ("F32", [rows, tokens], torch.stack(resid).numpy().tobytes()),
    })
    print(f"wrote {out}: {rows} x {tokens} positions, top {TOP} ({math.ceil(out.stat().st_size / 2**20)} MiB)")
