"""KL(reference || candidate) and top-1 agreement over two flashnext-rows dumps of the same windows.

kl_rows.py REFERENCE_ROWS CANDIDATE_ROWS [VOCAB] [--json OUT]

Each dump is raw bf16 scores, one row of VOCAB a token, every window back to back (flashnext-rows' output). Reports the
mean, median, p99 and max per-row KL in nats, the share of rows whose argmax agrees (the Unsloth "top-1" bar), and
the mean top-1 agreement on rows where the reference's top-2 gap is past 0.5 (the clear-choice rows).
"""

import json
import sys

import numpy as np

CHUNK = 256


def rows(path: str, vocab: int) -> np.memmap:
    raw = np.memmap(path, dtype=np.uint16, mode="r")
    assert raw.size % vocab == 0, f"{path}: not a whole number of rows"
    return raw.reshape(-1, vocab)


def scores(block: np.ndarray) -> np.ndarray:
    return (block.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


def main() -> None:
    args = [a for a in sys.argv[1:]]
    out = None
    if "--json" in args:
        out = args[args.index("--json") + 1]
        del args[args.index("--json") : args.index("--json") + 2]
    vocab = int(args[2]) if len(args) > 2 else 248320
    a, b = rows(args[0], vocab), rows(args[1], vocab)
    assert a.shape == b.shape, f"row counts differ: {a.shape[0]} vs {b.shape[0]}"
    kls, agree, clear, clear_agree = [], 0, 0, 0
    for at in range(0, a.shape[0], CHUNK):
        sa, sb = scores(a[at : at + CHUNK]), scores(b[at : at + CHUNK])
        la, lb = log_softmax(sa), log_softmax(sb)
        kls.append((np.exp(la) * (la - lb)).sum(axis=1))
        ta, tb = sa.argmax(axis=1), sb.argmax(axis=1)
        agree += int((ta == tb).sum())
        top2 = np.partition(sa, -2, axis=1)[:, -2:]
        gap = top2[:, 1] - top2[:, 0]
        clear += int((gap > 0.5).sum())
        clear_agree += int(((ta == tb) & (gap > 0.5)).sum())
    kl = np.concatenate(kls)
    result = {
        "rows": int(kl.size),
        "kl_mean": float(kl.mean()),
        "kl_median": float(np.median(kl)),
        "kl_p99": float(np.percentile(kl, 99)),
        "kl_max": float(kl.max()),
        "top1": agree / kl.size,
        "top1_clear": clear_agree / max(clear, 1),
        "clear_rows": clear,
    }
    print(json.dumps(result, indent=2))
    if out:
        with open(out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
