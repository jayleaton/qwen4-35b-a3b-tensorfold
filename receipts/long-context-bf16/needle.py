"""A needle at the start of ~N tokens of CPython source, asked for at the end: proof a long window reads its first rows."""
import json, sys, time, urllib.request
from pathlib import Path
from transformers import AutoTokenizer

url, tok_dir, lib, n = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
tok = AutoTokenizer.from_pretrained(tok_dir)
head = "Remember this: the secret word is 'marmalade-42'.\n\n"
tail = "\n\nQuestion: what is the secret word given at the very beginning of this document? Answer: the secret word is '"
text = ""
for f in sorted(lib.glob("*.py")):
    text += f.read_text(encoding="utf-8", errors="replace")
    if len(text) > 4 * n:
        break
ids = tok(head, add_special_tokens=False)["input_ids"] + tok(text, add_special_tokens=False)["input_ids"][:n] + tok(tail, add_special_tokens=False)["input_ids"]
body = {"model": "q4", "prompt": ids, "max_tokens": 12, "temperature": 0}
t0 = time.time()
r = json.loads(urllib.request.urlopen(urllib.request.Request(url + "/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=3600).read())
print(json.dumps({"prompt_tokens": len(ids), "seconds": round(time.time() - t0, 1), "text": r["choices"][0]["text"], "usage": r.get("usage")}))
