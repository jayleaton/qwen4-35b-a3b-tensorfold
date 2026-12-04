"""The token windows a format's KL against BF16 is measured on: wikitext-2 test text, then source code.

kl_ids.py TOKENIZER_DIR WIKITEXT_PARQUET CODE_IDS_JSON OUT_DIR [WINDOW] [WIKI_WINDOWS]

Wikitext-2 (raw) test split joined as released, tokenized in one pass, cut into WIKI_WINDOWS windows of WINDOW tokens
spread evenly over it; the code window is the first WINDOW ids of CODE_IDS_JSON (the cold prompt, CPython source).
Each window is written as OUT_DIR/kl-NN.json (a JSON list of ids), the order flashnext-rows reads them in.
"""

import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer


def main() -> None:
    tok_dir, parquet, code_ids, out = sys.argv[1:5]
    window = int(sys.argv[5]) if len(sys.argv) > 5 else 2048
    wiki_windows = int(sys.argv[6]) if len(sys.argv) > 6 else 5
    text = "".join(pq.read_table(parquet).column("text").to_pylist())
    ids = Tokenizer.from_file(str(Path(tok_dir) / "tokenizer.json")).encode(text, add_special_tokens=False).ids
    step = (len(ids) - window) // max(wiki_windows - 1, 1)
    windows = [ids[i * step : i * step + window] for i in range(wiki_windows)]
    windows.append(json.loads(Path(code_ids).read_text())[:window])
    Path(out).mkdir(parents=True, exist_ok=True)
    for i, w in enumerate(windows):
        assert len(w) == window
        (Path(out) / f"kl-{i:02d}.json").write_text(json.dumps(w))
    print(f"{len(ids)} wikitext tokens; {len(windows)} windows of {window}")


if __name__ == "__main__":
    main()
