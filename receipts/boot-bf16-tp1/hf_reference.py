"""HF transformers BF16 greedy reference for a qwen4_moe checkpoint; the n-gram table is read from the shards by mmap."""

import argparse
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


def tensor_spans(model_dir: Path, names: set[str]) -> dict[str, tuple[Path, int, list[int], str]]:
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for f in sorted({idx[n] for n in names}):
        p = model_dir / f
        with open(p, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k in names:
                a, _ = v["data_offsets"]
                out[k] = (p, 8 + n + a, v["shape"], v["dtype"])
    return out


class MappedRows(nn.Module):
    """Rows of the concatenated n-gram table, gathered from read-only maps of each shard."""

    def __init__(self, spans: list[tuple[Path, int, list[int], str]]):
        super().__init__()
        self.maps, starts = [], [0]
        for p, off, shape, dt in spans:
            assert dt == "BF16", dt
            self.maps.append(np.memmap(p, dtype=np.uint16, mode="r", offset=off, shape=tuple(shape)))
            starts.append(starts[-1] + shape[0])
        self.starts = np.array(starts, dtype=np.int64)
        self.dim = spans[0][2][1]
        self.weight = torch.empty(0)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1).cpu().numpy()
        shard = np.searchsorted(self.starts, flat, side="right") - 1
        rows = np.empty((flat.size, self.dim), dtype=np.uint16)
        for s in np.unique(shard):
            m = shard == s
            rows[m] = self.maps[s][flat[m] - self.starts[s]]
        t = torch.from_numpy(rows.view(np.int16)).view(torch.bfloat16)
        return t.reshape(*ids.shape, self.dim)


def probe(model, prompts: list[dict], ref: Path) -> int:
    """The reference's own numeric spread: each prompt + its greedy tokens as one prefill, under two GEMM reductions,
    against the generate (KV-cache) logits; per prompt the max logit difference and the steps whose argmax flips."""
    report = []
    for reduced in (True, False):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduced
        for p in prompts:
            d = torch.load(ref / f"{p['id']}.pt")
            ids, toks, want = d["prompt_ids"], d["tokens"], d["logits"].float()
            x = torch.tensor([ids + toks], device="cuda")
            with torch.inference_mode():
                lg = model(x).logits[0, len(ids) - 1 : len(ids) - 1 + len(toks)].float().cpu()
            flips = []
            for k in range(len(toks)):
                got = int(lg[k].argmax())
                if got != toks[k]:
                    top2 = want[k].topk(2).values
                    flips.append({"step": k, "ref_margin": round(float(top2[0] - top2[1]), 4),
                                  "gap": round(float(want[k].max() - want[k][got]), 4)})
            row = {"reduced_bf16": reduced, "id": p["id"], "max_abs": round(float((lg - want).abs().max()), 4),
                   "mean_abs": round(float((lg - want).abs().mean()), 4), "flips": flips}
            report.append(row)
            print(json.dumps(row), flush=True)
    (ref / "probe.json").write_text(json.dumps(report, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("prompts", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--probe", action="store_true", help="out is an existing reference: replay it as one prefill a variant")
    a = ap.parse_args()

    import transformers
    from transformers import AutoTokenizer
    from transformers.models.qwen4_moe import modeling_qwen4_moe as mq

    idx = json.loads((a.model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    ng = sorted((k for k in idx if ".ngram_embedding.shard_" in k), key=lambda k: int(k.split("shard_")[1].split(".")[0]))
    spans = tensor_spans(a.model_dir, set(ng))
    rows = MappedRows([spans[k] for k in ng])

    orig_init = mq.Qwen4MoeTextNGramEmbedding.__init__

    def init(self, config, embedding_dim, layer_idx, ple_layer_index=0):
        orig_init(self, config, embedding_dim, layer_idx, ple_layer_index)
        n_rows = self.ngram_embedding.num_embeddings
        assert n_rows == int(rows.starts[-1]) and self.ngram_embedding.embedding_dim == rows.dim, (n_rows, rows.starts[-1])
        self.ngram_embedding = rows

    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from safetensors import safe_open
    from transformers import AutoConfig

    mq.Qwen4MoeTextNGramEmbedding.__init__ = init
    t0 = time.time()
    cfg = AutoConfig.from_pretrained(a.model_dir)
    with init_empty_weights(include_buffers=False):
        model = mq.Qwen4MoeForConditionalGeneration._from_config(cfg, dtype=torch.bfloat16)
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    by_file: dict[str, list[str]] = {}
    for k, f in idx.items():
        if not k.startswith("mtp.") and ".ngram_embedding.shard_" not in k:
            by_file.setdefault(f, []).append(k)
    for f, keys in sorted(by_file.items()):
        with safe_open(a.model_dir / f, framework="pt", device="cpu") as fh:
            for k in keys:
                t = fh.get_tensor(k)
                if k in params:
                    assert tuple(t.shape) == tuple(params[k].shape) and t.dtype == torch.bfloat16, (k, t.shape, t.dtype)
                    set_module_tensor_to_device(model, k, "cuda", value=t)
                else:
                    assert k in buffers and torch.equal(t.to(buffers[k].dtype), buffers[k]), k
    left = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    assert not left, left[:5]
    for name, b in list(model.named_buffers()):
        mod = model.get_submodule(name.rsplit(".", 1)[0])
        mod._buffers[name.rsplit(".", 1)[1]] = b.to("cuda")
    model.eval()
    load_s = time.time() - t0
    tok = AutoTokenizer.from_pretrained(a.model_dir / "tokenizer-compat")
    prompts = json.loads(a.prompts.read_text())
    if a.probe:
        return probe(model, prompts, a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    meta = {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "dtype": "bfloat16",
        "new_tokens": a.new,
        "load_s": round(load_s, 1),
        "prompts": [],
    }
    for p in prompts:
        if p.get("chat"):
            ids = tok.apply_chat_template(p["messages"], add_generation_prompt=True, tokenize=True, **p.get("template_kwargs", {}))
            if isinstance(ids, dict) or hasattr(ids, "input_ids"):
                ids = ids["input_ids"]
        else:
            ids = tok(p["text"], add_special_tokens=False)["input_ids"]
        x = torch.tensor([ids], device="cuda")
        t1 = time.time()
        with torch.inference_mode():
            g = model.generate(
                x, max_new_tokens=a.new, do_sample=False, output_logits=True, return_dict_in_generate=True,
                eos_token_id=None if p.get("no_stop") else model.generation_config.eos_token_id,
            )
        dt = time.time() - t1
        new = g.sequences[0, len(ids):].tolist()
        logits = torch.stack([s[0] for s in g.logits]).to(torch.bfloat16).cpu()
        torch.save({"prompt_ids": ids, "tokens": new, "logits": logits}, a.out / f"{p['id']}.pt")
        lf = logits.float()
        top2 = lf.topk(2, dim=-1).values
        margins = (top2[:, 0] - top2[:, 1]).tolist()
        sha = hashlib.sha256(json.dumps(new).encode()).hexdigest()
        rec = {
            "id": p["id"], "prompt_len": len(ids), "tokens": new, "token_sha256": sha,
            "text": tok.decode(new), "min_margin": round(min(margins), 4),
            "min_margin_step": int(np.argmin(margins)), "seconds": round(dt, 1),
        }
        meta["prompts"].append(rec)
        print(json.dumps({k: rec[k] for k in ("id", "prompt_len", "min_margin", "seconds")}), repr(rec["text"][:160]), flush=True)
    (a.out / "reference.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
