#!/usr/bin/env python3
"""Check a directory against one part of pins.json, every file by size and then sha256.

usage: verify_pins.py PINS PART DIR [--sizes]
PART is checkpoint or drafter. --sizes checks sizes only. Exits 1 and names each file that differs.
"""
import hashlib
import json
import os
import sys


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    args = [a for a in sys.argv[1:] if a != "--sizes"]
    if len(args) != 3:
        sys.exit(__doc__)
    pins, part, root = args
    sizes_only = "--sizes" in sys.argv
    files = json.load(open(pins))[part]["files"]
    bad = []
    for name, (size, digest) in sorted(files.items()):
        path = os.path.join(root, name)
        if not os.path.isfile(path):
            bad.append(f"{name}: missing")
        elif os.path.getsize(path) != size:
            bad.append(f"{name}: {os.path.getsize(path)} bytes, pinned {size}")
        elif not sizes_only and sha256(path) != digest:
            bad.append(f"{name}: sha256 differs from the pin")
    for line in bad:
        print(f"verify_pins.py: {root}/{line}", file=sys.stderr)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
