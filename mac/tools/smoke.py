"""A served build answers a text, a PNG and a JPEG request (python3 -I tools/smoke.py BASE_URL MODEL).

Each image is a solid red square written at run time: the PNG with the standard library, the JPEG converted from it
with macOS's `sips`, so no test file is shipped. Every request must return HTTP 200 with a reply, and both image
replies must name the colour. A server started without --vision, or whose libturbojpeg is not the pinned release,
fails the JPEG case. Exits 0 when every case passes.
"""

import base64
import json
import struct
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import zlib
from pathlib import Path


def png(side: int, rgb: tuple) -> bytes:
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    raw = b"".join(b"\x00" + bytes(rgb) * side for _ in range(side))
    head = struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def jpeg(png_bytes: bytes) -> bytes:
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "in.png", Path(d) / "out.jpg"
        src.write_bytes(png_bytes)
        subprocess.run(["sips", "-s", "format", "jpeg", str(src), "--out", str(dst)], check=True, capture_output=True)
        return dst.read_bytes()


def ask(base: str, model: str, content) -> tuple:
    body = {"model": model, "max_tokens": 48, "temperature": 0, "messages": [{"role": "user", "content": content}],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return r.status, json.load(r)["choices"][0]["message"].get("content") or ""
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:300]


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: smoke.py BASE_URL MODEL", file=sys.stderr)
        return 2
    base, model = sys.argv[1], sys.argv[2]
    red = png(64, (220, 20, 20))
    question = "What single colour fills this image? Answer with one word."
    cases = [("text", "Reply with the single word: ready", "ready")]
    for name, mime, data in (("png", "image/png", red), ("jpeg", "image/jpeg", jpeg(red))):
        url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
        cases.append((name, [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": question}], "red"))
    failed = 0
    for name, content, want in cases:
        status, reply = ask(base, model, content)
        ok = status == 200 and want in reply.lower()
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: HTTP {status}: {reply.strip()[:120]!r}")
    print("smoke: all pass" if not failed else f"smoke: {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
