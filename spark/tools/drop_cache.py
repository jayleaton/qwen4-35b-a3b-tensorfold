#!/usr/bin/env python3
"""Drop your own large files from the page cache before serving on a GB10 (no root: POSIX_FADV_DONTNEED).

On unified memory the engine bounds its budget by cuMemGetInfo's free bytes, which count cached file pages as
used. A warm cache (other checkpoints, builds) can leave a high-concurrency window short by a few GiB; dropping it
frees unified memory room. The engine already drops its own checkpoint's pages after loading.
Usage: python3 -I drop_cache.py [DIR ...]   (default: the current directory)
"""
import os
import sys


def drop(roots, least=64 << 20):
    dropped = 0
    for root in roots:
        for d, _, files in os.walk(root, followlinks=False):
            for n in files:
                p = os.path.join(d, n)
                try:
                    if os.path.islink(p) or os.path.getsize(p) < least:
                        continue
                    fd = os.open(p, os.O_RDONLY)
                except OSError:
                    continue
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    dropped += os.path.getsize(p)
                finally:
                    os.close(fd)
    return dropped


if __name__ == "__main__":
    print("advised %.1f GiB" % (drop(sys.argv[1:] or ["."]) / (1 << 30)))
