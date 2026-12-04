# The GB10's roofs for Qwen4 35B-A3B

`roof.json`: `tools/roof.py` under the shared GPU lock (torch 2.14.1+cu130, CUDA 13.0, idle at the start per
`smi-before.txt`): DRAM read 236.3 GB/s (a 4 GiB bf16 sum), copy 227.7 GB/s (read plus write); dense 8192^3 GEMMs
BF16 92.6, FP8 186.8, NVFP4 326.5 TFLOP/s.

`decode-bytes-{nvfp4,bf16}.json`: `tools/decode_bytes.py` over each checkpoint's safetensors headers, the bytes one
decode step reads by part (routed experts at top-8 of 256, or the expected distinct experts for S different streams;
everything else once; the GDN state read and written per stream; the MTP layer left out).

The roofs are one target pass a token (no drafting): DRAM bytes / 236.3 GB/s for decode, FLOPs / dense peak for
prefill. Measured numbers draft with MTP (2.21 tokens a round at x1), so they can pass a decode roof; "a pass" is the
measured rate over the tokens a round, against the same roof.
