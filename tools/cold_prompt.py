"""A cold-prefill prompt as token ids: CPython's Lib/*.py, sorted by name and joined with nothing between them, through the
checkpoint's tokenizer in one pass, cut at SIZE. 8K and 32K are the Mac recipe's files (the same scheme on another
CPython); 128K is this script's on CPython 3.12.

    python -I tools/cold_prompt.py TOKENIZER_DIR STDLIB_DIR SIZE OUT.json
"""

import json
import sys
from pathlib import Path


def main() -> int:
    tok_dir, lib, size, out = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tok_dir)
    text = ""
    for f in sorted(lib.glob("*.py")):
        text += f.read_text(encoding="utf-8", errors="replace")
        if len(text) > 6 * size:  # code runs under 4 characters a token here, so this holds SIZE with room
            break
    ids = tok(text, add_special_tokens=False)["input_ids"][:size]
    if len(ids) != size:
        raise SystemExit(f"only {len(ids)} tokens in {lib}")
    out.write_text(json.dumps(ids))
    print(f"{out.name}: {size} ids")
    return 0


if __name__ == "__main__":
    sys.exit(main())
