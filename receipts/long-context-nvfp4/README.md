# NVFP4 at a 460,800-token window

`RadixArk/Qwen4-35B-A3B-NVFP4` at `7d83fac3`, series 0001-0007, one GB10, under the shared GPU lock, with
`tools/streams.sh` (the same steps run by hand on the host; MemAvailable left to settle before each boot).

- `try16.txt`: `serve --context 460800 --parallel 16` refused: 182.68 GiB for 16 streams, 78.35 GiB left after the
  25.34 GiB model and the 12.2 GiB reserve, so **6 streams** fit (11.42 GiB each, BF16 draft KV included). BF16 fits 3
  (`receipts/long-context-bf16/`).
- `serve.txt`, `result.txt`: the 6-stream server came up; `free -g` before (4 used, 116 available) and with it up
  (32 used, 89 available; the window's pages are reserved and touched as used).
