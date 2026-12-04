# BF16 at a ~450K window

Series through 0005 (the window is the shape's `max_position_embeddings`, 1,048,576), BF16 checkpoint, one GB10, run
under the shared GPU lock.

- `ctx450k.txt`: `serve --context 460800 --parallel 16` refused by the CUDA budget: 182.68 GiB for 16 streams against
  34.95 GiB left after the weights, so **3 streams** fit at 460,800 (about 11.4 GiB a stream, draft KV included).
- `needle.py`, `needle.txt`, `needle-serve.txt`: a needle at the start of 440,041 tokens of CPython 3.12 source, asked
  for at the end, served at `--context 460800`. Greedy reply `marmalade-42` (correct), prefill plus reply in 216.5 s
  (about 2,030 tok/s cold).
- `needle-mem.txt`: `free -g` while the needle ran (GiB): 75 used, 46 available.
