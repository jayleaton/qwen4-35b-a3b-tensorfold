"""Greedy tokens from a running server against the HF reference: same prompt ids, first divergence and its margin."""

import argparse
import json
import sys
import urllib.request
from pathlib import Path


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("ref", type=Path)
    ap.add_argument("--model", default="model")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import torch

    meta = json.loads((a.ref / "reference.json").read_text())
    rows, exact = [], 0
    for p in meta["prompts"]:
        d = torch.load(a.ref / f"{p['id']}.pt")
        want = d["tokens"]
        body = {"model": a.model, "prompt": d["prompt_ids"], "max_tokens": len(want), "temperature": 0, "return_token_ids": True}
        r = post(a.url.rstrip("/") + "/v1/completions", body)
        tf = r.get("tensorfold", {}) or r["choices"][0].get("tensorfold", {})
        got = tf.get("token_ids")
        if got is None:
            raise SystemExit(f"no token_ids in reply: {json.dumps(r)[:400]}")
        n = min(len(got), len(want))
        div = next((i for i in range(n) if got[i] != want[i]), None)
        if div is None and len(got) != len(want):
            div = n
        margin = None
        if div is not None and div < len(want):
            top2 = d["logits"][div].float().topk(2).values
            margin = round(float(top2[0] - top2[1]), 4)
        ok = div is None
        exact += ok
        row = {"id": p["id"], "exact": ok, "first_divergence": div, "ref_margin_there": margin, "got": len(got), "want": len(want)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    summary = {"exact": exact, "of": len(rows), "rows": rows}
    if a.out:
        a.out.write_text(json.dumps(summary, indent=1))
    print(f"exact {exact}/{len(rows)}")
    return 0 if exact == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
