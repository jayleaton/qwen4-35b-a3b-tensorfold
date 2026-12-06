# Qwen4 35B-A3B on one DGX Spark

TensorFold serving `Qwen/Qwen4-35B-A3B` on one DGX Spark (GB10, 128 GB unified memory): the BF16 checkpoint as
released, exact against Hugging Face transformers, through Flash Next's CUDA family built for the A3B shape. The
default profile turns on every exact speed switch (greedy hashes equal with each on and off) and serves the MTP head
the checkpoint carries; a DFlash2 drafter is an option at one stream; NVFP4 and MXFP8 hyper-connections are lossy
options, each with its receipts.

## Release build (series 0001-0033)

One GB10, BF16 as released, the default profile (16 streams at 65,536, the exact switches on), speed runs from
`receipts/release-bf16/` (tok/s; x1 one request at a time, x4 and x16 aggregate). Every row's greedy replies equal
`--no-drafts`; the gate's 12 token hashes are the ones in `gates/hashes.json`. A pass's roof at x1 is 34.9 tok/s
(BF16 reads 6.77 GB a token at 236 GB/s, `receipts/roof/`).

| Machine / SKU | Target | code x1 | code2 x1 | chat x1 | chat2 x1 | x4 | x16 | % of roof (x1 code, chat) | Receipt |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1x NVIDIA GB10 | `default` (MTP) | 57.9 | 60.9 | 46.4 | 43.4 | 93.9 | 284.5 | 166%, 133% (MTP accepts several a pass) | [README](receipts/release-bf16/README.md) |
| 1x NVIDIA GB10 | `default --no-drafts` | 30.3 | 31.3 | 29.9 | 29.9 | - | 199.0 | 87%, 86% | [README](receipts/release-bf16/README.md) |
| 1x NVIDIA GB10 | `default --parallel 1 --drafter` | 57.3 | 83.7 | 46.9 | 42.4 | - | - | 164%, 134% | [README](receipts/release-bf16/README.md) |

The NVFP4 and MXFP8 numbers below and the receipts-generated tables were measured on the series 0001-0007 build.

## Results

The series 0001-0007 build, before 0008's router change. Generated strictly from verified receipts
(`recipe results receipts/gate-bf16/receipt.json receipts/bench-bf16 --write README.md`; `--check` verifies):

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
| q4check teacher (HF BF16, 16,384 rows): KL / top-1 | 0.0259 / 95.42% | 0.0128 / 96.87% (the teacher's floor) |
| wikitext-2 + code against TensorFold BF16 (12,288 rows): KL / top-1 | 0.050 / 92.1% | - |
| MMLU-200 / tool chains / grounded (fabricated) | 0.770 / 8/8 / 17/17 (0) | 0.755 / 8/8 / 17/17 (0) |
| decode tok/s code x1 / x4 / x16 (MTP on) | 64.4 / 210.7 / 499.2 | 46.5 / 157.0 / 394.8 |
| decode tok/s chat x1 / x4 / x16 | 55.6 / 183.3 / 450.8 | 47.3 / 160.4 / 403.2 |
| MTP tokens a round (x1, code and chat) | 2.21 | - |
| cold prefill tok/s 8K / 32K | 3,460 / 3,370 | 2,632 / 2,599 |
| model on the device / streams at a 460,800 window | 25.3 GiB / 6 | 68.4 GiB / 3 |

Receipts: `receipts/q4check/`, `receipts/kl-nvfp4/`, `receipts/gate-nvfp4/` (every gate but the token hashes, which are BF16's),
`receipts/bench-nvfp4/` (4 samples, one token stream each cell; "tokens differ" is against BF16's hashes),
`receipts/long-context-nvfp4/`.

### NVFP4 experts with MXFP8 dense (a speed option, not shipped)

`tools/mxfp8_dense.py` rewrites the NVFP4 checkpoint's attention (GDN, QSA, indexer) and shared expert as MXFP8 (E4M3
codes, one UE8M0 scale a 32 inputs; TensorFold's native MXFP8 matmul): 320 projections, 23.96 GiB on the device.

| | NVFP4 + MXFP8 dense | NVFP4 |
| --- | ---: | ---: |
| q4check teacher: KL / top-1 | 0.0301 / 95.26% | 0.0259 / 95.42% |
| decode tok/s code x1 / x4 / x16 (MTP on) | 82.5 / 258.3 / 587.8 | 64.4 / 210.7 / 499.2 |
| decode tok/s chat x1 / x4 / x16 | 69.3 / 220.0 / 514.4 | 55.6 / 183.3 / 450.8 |
| MTP tokens a round (x1) | 2.03 (102 rounds, 153/207 accepted) | 2.21 |
| cold prefill 8K | 3,278 | 3,460 |

Receipts: `receipts/q4check/q4check-mxfp8d.json`, `receipts/bench-mxfp8d/default.json` (4 clean samples).

## Roofs (GB10)

Measured ceilings (`receipts/roof/`): DRAM read 236 GB/s; dense BF16 92.6, FP8 186.8, NVFP4 326.5 TFLOP/s. Bytes a
decode step reads, NVFP4 x1: routed 0.57 GB, attention (GDN, QSA, indexer) 2.59, hyper-connections 0.69, head 1.02,
shared expert 0.25, router and PLE 0.08, GDN state 0.13 = 5.33 GB (BF16 6.77). Only the routed experts are NVFP4.

| Case (NVFP4) | Bytes or FLOPs a step | Roof, one target pass a token | Measured (MTP on) | Measured / roof |
| --- | --- | ---: | ---: | ---: |
| decode x1 | 5.33 GB | 44.4 tok/s | 64.4 code, 55.6 chat | 145%, 125%; a pass at 66%, 57% of DRAM (2.21 tokens a round) |
| decode x16, 16 different streams | 13.9 GB (~102 distinct experts a layer) | 273 tok/s | - | - |
| decode x16, the bench cell (16 copies of one prompt: the same experts) | 7.2 GB (state x16) | 525 tok/s | 499 code, 451 chat | 95%, 86% |
| cold prefill | 2.0 GFLOP experts at the NVFP4 peak + 3.6 GFLOP dense at the BF16 peak, + ~0.4 attention and GDN | ~20,000 tok/s | 3,460 (8K), 3,370 (32K) | 17% |

BF16 for scale: decode x1 roof 34.9 tok/s (measured 46.5 / 47.3 with MTP), prefill roof ~15,000 tok/s (2,632 at 8K,
17%). What decode can still win at x1 is the BF16 dense part (attention and head, 3.6 of the 5.33 GB); prefill's gap is
kernel time, not the roof.

## Run it

```sh
recipe prepare --recipe . ENGINE_DIR                  # TensorFold at [engine.cuda] rev + patches/cuda, -Dflashnext-shape=a3b
recipe serve default ENGINE_DIR MODEL_DIR             # 16 streams at a 65,536-token window, the exact switches on
recipe serve long ENGINE_DIR MODEL_DIR                # 4 streams at a 262,144-token window
recipe gate --quick --tree ENGINE_DIR                 # greedy and sampled token hashes against gates/hashes.json
recipe bench default default ENGINE_DIR MODEL_DIR --no-control
```

One stream with the DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-DFlash2` `cb9d9b21`, BF16) beside the MTP head: run
the default profile's serve line with `--parallel 1 --drafter DRAFTER_DIR`; each round goes to whichever drafter
expects more tokens a millisecond from that stream's recent acceptance. Above one stream
`--drafter` keeps the MTP head alone.

## Speed switches

| Switch | Default | What | Exact | No-drafts x1 code, alone (8K window) |
| --- | --- | --- | --- | ---: |
| (none) | | | | 25.5 tok/s |
| `TF_FLASHNEXT_DECODE_GRAPH=1` | on | one-GPU decode rounds replay as a CUDA graph | yes | 27.1 |
| `TF_FLASHNEXT_PDL=1` | on | decode glue and native GEMVs as dependent launches | yes | 26.7 |
| `TF_FLASHNEXT_HEAD_SCREEN=1` | on | output head: a 2-bit screen picks candidates, rescored exactly | yes | 28.4 |
| `TF_QMMF_FOLD=1` | on | MXFP8 decode clusters as 2 blocks of 4 K slices (MXFP8 projections only) | yes | 25.8 |
| `TF_FLASHNEXT_KV_TIER=device` | on | attention caches whole on the device (the default profile fits) | yes | - |
| `TF_FLASHNEXT_HC_WEIGHTS=mxfp8` | off, arm `hc-mxfp8` | hyper-connection weights as MXFP8 at load | no: KL 0.0084, top-1 98.2% against BF16 | - |

`TF_FLASHNEXT_KV_TIER=auto` (the engine's default) spills attention caches to NVMe when the streams outgrow memory.
Forced `nvme` is exact at x1 and x16 with ample host memory, but one run under host memory pressure gave a different
greedy reply, not yet reproduced or explained, so the recipe pins `device`.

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
| 0008 | route on bf16-rounded expert logits, as the checkpoint's linear yields (changes greedy replies; new hashes) | yes |
| 0009-0011 | `TF_FLASHNEXT_KV_TIER`: attention caches in device rings over a host or NVMe tier; `auto` spills only when the streams overflow; the n-gram table stays resident unless the streams need its RAM | after its measurements |
| 0012-0023 | DFlash2: taps, `--drafter`, depth priced by the target's timed verify windows, CUDA-graph hold and absorb passes, shared-round pricing (`plain_guard`) | after review; 0022 touches shared lane code |
| 0024-0028 | the per-round choice between the MTP head and DFlash2 (`drafted_pair.zig`), at one stream | after review |
| 0029 | docs: the DFlash2 receipt (taps, depth, shared rounds, the per-round choice) | with 0012-0028 |
| 0030 | `TF_FLASHNEXT_PDL`: decode glue and native GEMVs as dependent launches | yes |
| 0031 | `TF_FLASHNEXT_HC_WEIGHTS=mxfp8`: hyper-connection weights as MXFP8 at load | as an option |
| 0032 | `TF_FLASHNEXT_HEAD_SCREEN`: a 2-bit screened output head with an exact rescore | yes |
| 0033 | `TF_QMMF_FOLD`: MXFP8 decode clusters as 2 blocks of 4 K slices | yes |

None is proposed upstream from here; the maintainer decides. Patch 0022 changes shared lane code another family's
drafter uses; that family's check runs before it goes upstream.

## Credits and licenses

- Model: `Qwen/Qwen4-35B-A3B` (Apache-2.0), weights rev in `recipe.toml`. NVFP4: `RadixArk/Qwen4-35B-A3B-NVFP4`
  `7d83fac3` (Apache-2.0).
- DFlash2 drafter: `RadixArk/Qwen4-35B-A3B-DFlash2` `cb9d9b21`; its card states no license, and this recipe does
  not ship its weights.
- Engine: TensorFold, upstream `c05d9ff3b` plus `patches/cuda`.
- Ideas adapted with credit in the patched files: the per-round drafter choice and the pruned draft head after
  qwengine (Apache-2.0); DFlash2's tap rule was compared against Basalt's (MIT); rad's (MIT) screened head and
  on-GPU selection were weighed in the DFlash2 receipt and not built.

## Receipts

- `receipts/boot-bf16-tp1/`: the HF BF16 reference, the server's greedy and teacher-forced agreement with it, and
  the reference's own one-prefill replay (its noise floor), with the scripts that made them.
- `receipts/gate-bf16/`, `receipts/bench-bf16/`: `recipe gate` and `recipe bench` on the BF16 profiles.
- `receipts/kl-nvfp4/`, `receipts/gate-nvfp4/`, `receipts/bench-nvfp4/`, `receipts/long-context-nvfp4/`: NVFP4,
  above.
- `receipts/roof/`: the GB10's measured ceilings and each checkpoint's bytes a decode step.
- `receipts/long-context-bf16/`: 3 BF16 streams at a 460,800-token window, and a needle found at 440,041 tokens.
- `tools/kl_ids.py`, `tools/kl_rows.py`: the KL windows (wikitext-2 test and code) and KL / top-1 between two
  `flashnext-rows` dumps.
- `docs/ngram-store.md`: the n-gram table off the accelerator, for every backend.

Cold prompts: `prompts/ids-8192.json` and `ids-32768.json` are the Mac recipe's (CPython stdlib source), so the
platforms compare; `ids-131072.json` is `tools/cold_prompt.py` on CPython 3.12.
