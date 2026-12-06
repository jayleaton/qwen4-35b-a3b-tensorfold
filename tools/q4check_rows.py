"""q4check's scoring for TensorFold: a flashnext-rows dump against q4check's HF BF16 teacher logits (the same rows).

  q4check_rows.py ids  --ids EVAL.safetensors --rows R --len L --out DIR     # DIR/q4-NN.json, for flashnext-rows
  q4check_rows.py score --ref REF.pt --dump ROWS [--json OUT]                # KL(ref || dump), top-1, max |dlogit|

The rows are q4check's own (rows_of: the first R rows of at least L tokens, cut at L), so the KL and top-1 match what
q4check.py reports for an EXL3 model against the same teacher.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


def rows_of(path, rows, length):
    with safe_open(path, framework="pt") as f:
        ids, lengths = f.get_tensor("input_ids"), f.get_tensor("lengths")
    out = [r[:length].long() for r, n in zip(ids, lengths.tolist()) if n >= length][:rows]
    assert len(out) == rows, f"only {len(out)} rows of {length} tokens in {path}"
    return out


def ids(a):
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for i, r in enumerate(rows_of(a.ids, a.rows, a.len)):
        (Path(a.out) / f"q4-{i:02d}.json").write_text(json.dumps(r.tolist()))


def score(a):
    ref = torch.load(a.ref, mmap=True, weights_only=False)["logits"]  # [R, L, V] fp16
    rows, length, vocab = ref.shape
    dump = np.memmap(a.dump, dtype=np.uint16, mode="r").reshape(rows, length, -1)
    kl_sum, agree, n, maxd = 0.0, 0, 0, 0.0
    for i in range(rows):
        rf = ref[i].float()
        lg = torch.from_numpy((dump[i].astype(np.uint32) << 16).view(np.float32))[:, :vocab]
        lp_r, lp_m = torch.log_softmax(rf, -1), torch.log_softmax(lg, -1)
        kl_sum += (lp_r.exp() * (lp_r - lp_m)).sum(-1).sum().item()
        agree += (rf.argmax(-1) == lg.argmax(-1)).sum().item()
        n += length
        maxd = max(maxd, (rf - lg).abs().max().item())
    res = {"ref": a.ref, "dump": a.dump, "tokens": n, "kl": kl_sum / n, "top1": agree / n, "max_abs_dlogit": maxd}
    print(json.dumps(res))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("ids", "score"))
    p.add_argument("--ids")
    p.add_argument("--rows", type=int, default=8)
    p.add_argument("--len", type=int, default=2048)
    p.add_argument("--out")
    p.add_argument("--ref")
    p.add_argument("--dump")
    p.add_argument("--json")
    a = p.parse_args()
    (ids if a.mode == "ids" else score)(a)


if __name__ == "__main__":
    main()
