"""Teacher-forced greedy agreement: at each step, the server's next token after prompt + reference[:k], with the margin."""

import argparse
import json
import urllib.request
from pathlib import Path

import torch


def next_token(url: str, ids: list[int]) -> int:
    body = {"model": "q4", "prompt": ids, "max_tokens": 1, "temperature": 0, "return_token_ids": True}
    req = urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=300).read())
    got = r.get("tensorfold", {}).get("token_ids") or r["choices"][0].get("tensorfold", {}).get("token_ids") or []
    return got[0] if got else -1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("ref", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    meta = json.loads((a.ref / "reference.json").read_text())
    report = []
    for p in meta["prompts"]:
        d = torch.load(a.ref / f"{p['id']}.pt")
        miss = []
        for k, want in enumerate(d["tokens"]):
            got = next_token(a.url, d["prompt_ids"] + d["tokens"][:k])
            if got != want:
                lg = d["logits"][k].float()
                top2 = lg.topk(2).values
                rank = int((lg > lg[got]).sum()) if got >= 0 else -1
                miss.append({"step": k, "margin": round(float(top2[0] - top2[1]), 4), "got_rank": rank,
                             "got_gap": round(float(top2[0] - lg[got]), 4) if got >= 0 else None})
        row = {"id": p["id"], "steps": len(d["tokens"]), "misses": miss}
        report.append(row)
        print(json.dumps(row), flush=True)
    if a.out:
        a.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
