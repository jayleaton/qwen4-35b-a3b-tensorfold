#!/usr/bin/env python3
"""Teacher-forced KL(HF BF16 || served) and top-1 agreement of a served build against the HF BF16 reference.

Build the reference (once, on the CPU; needs torch, transformers with Qwen4, accelerate, numpy, pyarrow, tokenizers):
  kl.py --make-ref HF_CHECKPOINT_DIR REF.safetensors [--rows 8] [--tokens 2048] [--threads N]
Score a server started with TF_QWEN4_LOGITS=DUMP.bin and --prompt-cache-gib 0 (standard library only):
  kl.py BASE_URL MODEL REF.safetensors DUMP.bin [--rows N]
Each reference window goes to the server as a prompt of token ids with max_tokens 1; the server writes every row's
whole logits to DUMP.bin, and each position's KL is taken over the reference's 128 best tokens plus one bucket for
the rest of its mass.
"""
import argparse
import array
import json
import math
import mmap
import os
import struct
import sys
import time
import urllib.request
from pathlib import Path

VOCAB = 248320
ROW = 4 * (1 + VOCAB)


def load_ref(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        blob = f.read()

    def tensor(name, code):
        a, b = hdr[name]["data_offsets"]
        arr = array.array(code)
        arr.frombytes(blob[a:b])
        return arr, hdr[name]["shape"]

    return {k: tensor(k, c) for k, c in (("ids", "i"), ("top_lp", "f"), ("top_ix", "i"), ("residual", "f"))}


def ask(base, model, toks):
    body = {"model": model, "prompt": toks, "max_tokens": 1, "temperature": 0}
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        r.read()


def score(base, model, ref_path, dump, only):
    ref = load_ref(ref_path)
    ids, (B, T) = ref["ids"]
    top_lp, (_, _, K) = ref["top_lp"]
    top_ix, _ = ref["top_ix"]
    resid, _ = ref["residual"]
    kls, agree, deltas = [], 0, []
    for b in range(min(B, only)):
        if os.path.exists(dump):
            os.remove(dump)
        toks = list(ids[b * T:(b + 1) * T])
        t0 = time.time()
        ask(base, model, toks)
        size = os.path.getsize(dump)
        if size != T * ROW:
            sys.exit(f"row {b}: dump has {size / ROW:.2f} rows, want {T}")
        with open(dump, "rb") as d:
            mm = mmap.mmap(d.fileno(), 0, access=mmap.ACCESS_READ)
            rkl, ragree = 0.0, 0
            for t in range(T):
                o = t * ROW
                lse = struct.unpack_from("<f", mm, o)[0]
                row = array.array("f")
                row.frombytes(mm[o + 4:o + ROW])
                base_i = (b * T + t) * K
                kl, ptop = 0.0, 0.0
                for k in range(K):
                    lr = top_lp[base_i + k]
                    lo = row[top_ix[base_i + k]] - lse
                    kl += math.exp(lr) * (lr - lo)
                    ptop += math.exp(lo)
                    deltas.append(abs(lo - lr))
                res = resid[b * T + t]
                if res > 0:
                    kl += res * (math.log(res) - math.log(max(1.0 - ptop, 1e-30)))
                kls.append(kl)
                rkl += kl
                ragree += row[top_ix[base_i]] >= max(row)
            mm.close()
        agree += ragree
        os.remove(dump)
        print(f"row {b}: KL {rkl / T:.5f} top1 {100 * ragree / T:.2f}% ({time.time() - t0:.0f} s)", flush=True)
    N = len(kls)
    deltas.sort()
    print(f"ALL n={N} KL {sum(kls) / N:.5f} top1 {100 * agree / N:.2f}% |dlogprob top{K}| "
          f"med {deltas[len(deltas) // 2]:.4f} max {deltas[-1]:.3f}")


def main():
    if "--make-ref" in sys.argv:
        ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        ap.add_argument("--make-ref", nargs=2, metavar=("HF_CHECKPOINT_DIR", "REF"), required=True)
        ap.add_argument("--rows", type=int, default=8)
        ap.add_argument("--tokens", type=int, default=2048)
        ap.add_argument("--threads", type=int, default=os.cpu_count())
        a = ap.parse_args()
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import kl_ref

        kl_ref.make(Path(a.make_ref[0]), Path(a.make_ref[1]), a.rows, a.tokens, a.threads)
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base_url")
    ap.add_argument("model")
    ap.add_argument("ref")
    ap.add_argument("dump")
    ap.add_argument("--rows", type=int, default=8)
    a = ap.parse_args()
    score(a.base_url, a.model, a.ref, a.dump, a.rows)


if __name__ == "__main__":
    main()
