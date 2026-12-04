# Qwen4 35B-A3B on one DGX Spark

TensorFold serving `Qwen/Qwen4-35B-A3B` on one DGX Spark (GB10, 128 GB unified memory): the BF16 checkpoint as
released, exact against Hugging Face transformers, through Flash Next's CUDA family built for the A3B shape. Work in
progress: lossy formats (NVFP4, FP8), the MTP and DFlash2 drafters and the n-gram store come next, each as a recipe
option with its own receipts.

## Results

Generated strictly from verified receipts (`recipe results receipts/gate-bf16/receipt.json receipts/bench-bf16 --write README.md`; `--check` verifies):

<!-- recipe:results:start -->
### Benchmarks

| Machine / SKU | Power | Topology | TP/PP | Target | decode.code.x1 | decode.chat.x1 | decode.code.x4 | decode.chat.x4 | decode.code.x16 | decode.chat.x16 | cold.8192 | cold.32768 | cold.131072 | % of roof | Verdict | Receipt |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| 1x NVIDIA GB10 | - | single | TP=1 PP=1 | `default` | 46.5 (+0.0%) | 47.3 (+0.0%) | 157.0 (+0.0%) | 160.4 (+0.0%) | 394.8 (+0.0%) | 403.2 (+0.0%) | 2632.2 (+0.0%) | 2599.2 (+0.0%) | - | - | no difference | [default.json](receipts/bench-bf16/default.json) |
| 1x NVIDIA GB10 | - | single | TP=1 PP=1 | `long` | 46.5 (+0.0%) | - | - | - | - | - | - | - | 2446.5 (+0.0%) | - | no difference | [long.json](receipts/bench-bf16/long.json) |

### Gates and soak

| Machine / SKU | Power | Topology | TP/PP | Target | Kind | Verdict | Summary | Receipt |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| 1x NVIDIA GB10 | - | single | TP=1 PP=1 | `default` | gate | PASS | 8/8 passed | [receipt.json](receipts/gate-bf16/receipt.json) |
<!-- recipe:results:end -->

## NVFP4 (a lossy option, not shipped)

`RadixArk/Qwen4-35B-A3B-NVFP4` at `7d83fac3` (routed experts NVFP4 g16, the n-gram table FP8, the rest BF16) loads
through the same build; serve it by naming its directory. Measured against the BF16 checkpoint, same series:

| | NVFP4 | BF16 |
| --- | ---: | ---: |
| top-1 agreement with BF16 (12,288 rows) / KL mean | 92.1% / 0.050 | - |
| MMLU-200 / tool chains / grounded (fabricated) | 0.770 / 8/8 / 17/17 (0) | 0.755 / 8/8 / 17/17 (0) |
| decode tok/s code x1 / x4 / x16 (MTP on) | 64.4 / 210.7 / 499.2 | 46.5 / 157.0 / 394.8 |
| decode tok/s chat x1 / x4 / x16 | 55.6 / 183.3 / 450.8 | 47.3 / 160.4 / 403.2 |
| MTP tokens a round (x1, code and chat) | 2.21 | - |
| cold prefill tok/s 8K / 32K | 3,460 / 3,370 | 2,632 / 2,599 |
| model on the device / streams at a 460,800 window | 25.3 GiB / 6 | 68.4 GiB / 3 |

Receipts: `receipts/kl-nvfp4/`, `receipts/gate-nvfp4/` (every gate but the token hashes, which are BF16's),
`receipts/bench-nvfp4/` (4 samples, one token stream each cell; "tokens differ" is against BF16's hashes),
`receipts/long-context-nvfp4/`.

## Run it

```sh
recipe prepare --recipe . ENGINE_DIR                  # TensorFold at [engine.cuda] rev + patches/cuda, -Dflashnext-shape=a3b
recipe serve default ENGINE_DIR MODEL_DIR             # 16 streams at a 65,536-token window
recipe serve long ENGINE_DIR MODEL_DIR                # 4 streams at a 262,144-token window
recipe gate --tree ENGINE_DIR
recipe bench default default ENGINE_DIR MODEL_DIR --no-control
```

## The patch series

| Patch | What | Upstream candidate |
| --- | --- | --- |
| 0001 | bf16 experts take SwiGLU pairs (`cuda.experts.Bf16Experts`) | yes: shared CUDA code, relu^2 bits unchanged |
| 0002 | `-Dflashnext-shape` selects the checkpoint shape a CUDA build serves (Flash or A3B) at compile time | yes: generic, the default build's kernels and kept identity are main's |
| 0003 | Flash Next serves a BF16 checkpoint as released (experts as stored, BF16 n-gram rows) | yes |
| 0004 | the server reads the tokenizer from `tokenizer-compat/` when the root has none (Qwen4 releases) | yes: generic |
| 0005 | the served window is the shape's `max_position_embeddings` (1,048,576 for A3B) | yes: with 0002 |
| 0006 | `TF_FLASHNEXT_PLE_IO=direct`: n-gram rows read past the page cache through a block cache (`core.block_cache`) | after its measurements |
| 0007 | `flashnext-rows`: a checkpoint's teacher-forced rows as raw bf16 scores, for KL between formats | yes: a tool |

None is proposed upstream from here; the maintainer decides.

## Receipts

- `receipts/boot-bf16-tp1/`: the HF BF16 reference, the server's greedy and teacher-forced agreement with it, and
  the reference's own one-prefill replay (its noise floor), with the scripts that made them.
- `receipts/gate-bf16/`, `receipts/bench-bf16/`: `recipe gate` and `recipe bench` on the BF16 profiles.
- `receipts/kl-nvfp4/`, `receipts/gate-nvfp4/`, `receipts/bench-nvfp4/`, `receipts/long-context-nvfp4/`: NVFP4,
  above.
- `receipts/long-context-bf16/`: 3 BF16 streams at a 460,800-token window, and a needle found at 440,041 tokens.
- `tools/kl_ids.py`, `tools/kl_rows.py`: the KL windows (wikitext-2 test and code) and KL / top-1 between two
  `flashnext-rows` dumps.
- `docs/ngram-store.md`: the n-gram table off the accelerator, for every backend.

Cold prompts: `prompts/ids-8192.json` and `ids-32768.json` are the Mac recipe's (CPython stdlib source), so the
platforms compare; `ids-131072.json` is `tools/cold_prompt.py` on CPython 3.12.
