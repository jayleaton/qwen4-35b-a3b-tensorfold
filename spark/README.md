# Qwen4 35B-A3B (EXL3) on NVIDIA DGX Spark (GB10)

TensorFold serving [jayleaton/Qwen4-35B-A3B-EXL3](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3) (EXL3,
4.08 bits per weight, v2 calibration) on one NVIDIA DGX Spark (GB10, `sm_121a`, 48 SMs, 128 GB unified memory) through
Flash Next's CUDA backend: native `sm_121a` MXFP8 prefill and hyper-connection kernels, bit-exact EXL3 decode and MoE,
certified-lossless 4-bit LM-head screen, Option B speculative decoding (DFlash2 drafter paired with the checkpoint's
own MTP head), resident PLE n-gram table with pre-warming and `io_uring`, and tiered KV spilling to NVMe for 400K+
contexts.

The engine is public upstream [TensorFold](https://github.com/ashhart/TensorFold) at a pinned commit (`c05d9ff3b8`)
plus the twelve milestone patches in `patches/cuda` (Waves 1–8, patched tree `442d1aec93e5`).

This is the NVIDIA DGX Spark folder of the Qwen4-35B-A3B TensorFold recipes (one folder per hardware).
[`recipe.toml`](recipe.toml) holds the whole recipe in one file (pins, build, serve, verify, hardware), for a person or
an agent to follow without the scripts.

## Recipe card

| | |
| --- | --- |
| Model | Qwen4-35B-A3B, EXL3 4.08 bpw (v2), `jayleaton/Qwen4-35B-A3B-EXL3` @ `e1bc8c635a79` (Apache-2.0) |
| Engine | [TensorFold](https://github.com/ashhart/TensorFold) `c05d9ff3b8` (upstream main, 2026-12-04) + `patches/cuda` 0001–0012 (Wave 8, tree `442d1aec93e5`) |
| Default serve | Option B: `--drafter DFLASH2_DIR --drafter-bits 0` alongside the checkpoint's MTP head (64K context, `--parallel 16`) |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` @ `cb9d9b218715`, used by Option B. **Unlicensed: its repository declares no licence** ([Licences](#licences)) |
| Without the drafter | Drop `--drafter ...` to serve with the checkpoint's own MTP head (Apache-2.0, no extra download) |
| Long context | `--context 524288 --parallel 8` with `TF_FLASHNEXT_KV_TIER=auto` (spills KV caches to NVMe past device capacity) |
| Measured on | NVIDIA DGX Spark (`GB10`, `sm_121a`, 48 SMs, 128 GB unified memory, CUDA 13.0, Ubuntu 24.04 aarch64) |
| Silicon floor | `235.8 GB/s` raw DRAM read bandwidth; `148–176 TFLOPS` MXFP8 |
| Gates | 16,384-row teacher-forced KL vs HF BF16: **0.021866** (`hs0`) / **0.021930** (`hs1`, `0/16,384` argmax misses, `0.0` max top-1 diff); **24/24 exact SHA-256** (`n-hs1 == d-hs1` and Wave 8 == Wave 7); `0 B` spills across all hot kernels; `13/13` Zig host test suites PASS; `0` CUDA errors |

## Measured benchmarks (Wave 8)

Every Wave 8 number below was measured on one NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB unified memory) serving
`jayleaton/Qwen4-35B-A3B-EXL3` (4.08 bpw v2) at patched tree `442d1aec93e5` (`patches/cuda` 0001–0012). Cold prefill,
plain `x1` decode, and Option B decode were run in paired ABBA order with page cache dropped between server slots;
every drafted greedy reply matches `--no-drafts` byte-for-byte.

| Metric | Wave 8 (shipped) | Silicon floor / Notes |
| --- | ---: | --- |
| Cold prefill — 8K real text (paired ABBA) | **7,305.7 tok/s** (peak **7,308.7**) | `76.0%` of raw GB10 silicon floor (`235.8 GB/s` DRAM, `148–176 TFLOPS` MXFP8) |
| Cold prefill — 32K real text (paired ABBA) | **7,570.1 tok/s** (peak **7,587.0**) | `81.3%` of raw GB10 silicon floor |
| Decode — plain (`--no-drafts`), 1 stream (paired ABBA) | **71.81 tok/s** (peak **72.4**) | `8/8` slot wins; `74.8%` of `235.8 GB/s` DRAM floor; DF2 calibrated 1r window `13.72 ms` |
| Decode — Option B DFlash2, 1 stream, `code` / `code2` | **227.5** (peak **229.6**) / **224.0 tok/s** | Paired ABBA, greedy, identical SHA-256 to plain |
| Decode — Option B DFlash2, 1 stream, `chat` / `chat2` | **113.0** (peak **117.4**) / **97.0 tok/s** | Paired ABBA, greedy, identical SHA-256 to plain |
| Decode — Option B batched copies, `x4` / `x16` (aggregate) | **220.2** / **579.5 tok/s** | `--context 65536 --parallel 16`, 4-prompt copies |
| Decode — Option B distinct prompts, `N=1 / 8 / 16 / 32` (aggregate) | **137.6 / 328.3 / 469.2 / 624.9 tok/s** | `--context 65536 --parallel 32`, every request distinct |
| `sparkDash` `c=32` aggregate — `code` / `structured` / `json` / `prose` | **1,644.2 / 1,528.0 / 1,035.6 / 761.2 tok/s** | `--context 65536 --parallel 32`, Option B (Wave 7 ref: `1,655.7 / 1,529.7 / 1,031.7 / 763.1`) |
| Quality — 16,384-row teacher-forced KL vs HF BF16 (`hs0` / `hs1`) | **0.021866 / 0.021930** | `0/16,384` argmax misses, `0.0` max top-1 diff (`TF_FLASHNEXT_HEAD_SCREEN=1` lossless) |
| Parity, spills & tests | **PASS** | `24/24` exact SHA-256 (`n-hs1 == d-hs1` and Wave 8 == Wave 7), `0 B` spills, `13/13` Zig suites, `0` CUDA errors |

### Memory footprint

- GPU weight shards (`model-0000{1,2,3}-of-00003.safetensors`): **20.29 GiB** resident.
- N-gram embedding table (`ngram_embedding.safetensors`): **38.15 GiB** kept resident in unified memory and pre-warmed
  at load (`~1.06 s` sequential read).
- At `--context 65536 --parallel 16`, each stream uses ~1.51 GiB of KV state alongside a ~29.4 GiB prompt cache inside
  the 128 GB unified memory pool.

## Build and run

Every command below runs from this folder (`spark/`); the scripts also work when called from anywhere else.

Needs an NVIDIA DGX Spark (Linux `aarch64`, Ubuntu 24.04), CUDA Toolkit 13.0+ (`nvcc` targeting `sm_121a`), Zig
`0.17.0`, `git`, `jq`, `curl`, and `python3`, plus about 64 GB of free disk for the checkpoint and drafter.

```sh
./fetch.sh ~/models --with-drafter   # checkpoint + DFlash2 drafter at pinned revisions, verified by sha256 (~63 GB)
./setup.sh ~/src/tensorfold          # clone TensorFold at pin, git am patches/cuda, verify tree, build for spark
```

**Read the drafter's licence note first** ([Licences](#licences)): `--with-drafter` downloads weights whose repository
declares no licence. Omit `--with-drafter` and drop `--drafter ...` from the serve command to use the Apache-2.0 MTP
head only.

Serve with Option B (DFlash2 + MTP, 64K context, 16 streams):

```sh
TF_FLASHNEXT_DECODE_GRAPH=1 \
TF_FLASHNEXT_PDL=1 \
TF_FLASHNEXT_HEAD_SCREEN=1 \
TF_QMMF_FOLD=1 \
TF_FLASHNEXT_HC_WEIGHTS=mxfp8 \
TF_FLASHNEXT_DFLASH_SUBSET=0 \
TF_FLASHNEXT_DFLASH_CHAIN=0 \
~/src/tensorfold/zig-out/native/bin/tensorfold-native serve ~/models/Qwen4-35B-A3B-EXL3 \
  --name qwen4-35b-a3b --host 127.0.0.1 --port 8080 \
  --context 65536 --parallel 16 \
  --drafter ~/models/Qwen4-35B-A3B-Dflash2 --drafter-bits 0 \
  --no-update-check
```

- **Without the drafter (MTP only):** omit `--drafter ~/models/Qwen4-35B-A3B-Dflash2 --drafter-bits 0`.
- **Plain decode (no speculative drafts):** replace `--drafter ... --drafter-bits 0` with `--no-drafts`.
- **32 concurrent streams:** pass `--context 65536 --parallel 32`.
- **400K+ context (KV tiering to NVMe):** pass `--context 524288 --parallel 8` (keeps `TF_FLASHNEXT_KV_TIER=auto`).
- **Warm page cache on unified memory:** on GB10, `cuMemGetInfo` counts cached file pages as used. If a warm page cache
  from other checkpoints or builds leaves the server short of free memory, run
  `python3 -I tools/drop_cache.py ~/models` before launching.
- **Structured outputs / required tool calls (`xgrammar`):**
  ```sh
  git clone --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar ~/src/xgrammar
  XGRAMMAR=~/src/xgrammar ./setup.sh ~/src/tensorfold
  ```

## Speed switches

| Switch | Value | What | Exactness |
| --- | --- | --- | --- |
| `TF_FLASHNEXT_DECODE_GRAPH` | `1` | Replays single-GPU decode rounds as CUDA graphs | Bit-exact |
| `TF_FLASHNEXT_PDL` | `1` | Launches decode glue and native GEMVs as programmatic dependent launches | Bit-exact |
| `TF_FLASHNEXT_HEAD_SCREEN` | `1` | Certified 4-bit shadow LM-head screen with exact BF16 2-stage rescore (`0/16,384` argmax misses) | Certified lossless |
| `TF_QMMF_FOLD` | `1` | Folded MXFP8 decode clusters (2 blocks of 4 K slices) | Bit-exact |
| `TF_FLASHNEXT_HC_WEIGHTS` | `mxfp8` | Loads hyper-connection weights in native `sm_121a` MXFP8 (inside measured KL `0.021930`) | Measured in KL gate |
| `TF_FLASHNEXT_DFLASH_SUBSET` | `0` | Keeps DFlash2 on the fixed 64K NVFP4 shortlist instead of the growing subset head | Drafter-only (exact) |
| `TF_FLASHNEXT_DFLASH_CHAIN` | `0` | Disables adaptive 2-step drafter chaining for faster lone-stream decode | Drafter-only (exact) |

## Files

| File | What |
| --- | --- |
| `recipe.toml` | The whole recipe in one file: pins, build, serve, switches, verify, hardware |
| `pins.json` | Machine-readable pins with every model and drafter file's size and SHA-256 |
| `fetch.sh MODELS_DIR [--with-drafter]` | Resumable download and SHA-256 verification against `pins.json` (`HF_TOKEN` honoured) |
| `setup.sh ENGINE_DIR` | Clones/resets TensorFold at `c05d9ff3b8`, applies `patches/cuda`, checks `patched_tree`, builds |
| `patches/cuda/` | 12 milestone `git format-patch` commits reproducing Wave 8 (`442d1aec93e5`) |
| `tools/verify_pins.py` | Size and SHA-256 verifier for checkpoint and drafter directories |
| `tools/drop_cache.py` | Unprivileged `POSIX_FADV_DONTNEED` page-cache helper for GB10 unified memory |

## The patch series

Each patch applies cleanly with `git am --committer-date-is-author-date` onto `ashhart/TensorFold` `c05d9ff3b8` with
0 rejects/fuzz and reproduces exact tree hash `442d1aec93e59151bba8e5d08a1e4486a5181a31`.

| Patch | Milestone | What |
| --- | --- | --- |
| `0001` | Foundation | Flash Next CUDA A3B shape (`-Dflashnext-shape=a3b`), BF16 routing, tiered KV to 400K+/NVMe, resident/direct/`io_uring` PLE n-gram streaming, DFlash2 + MTP Option B pairing, CUDA decode graphs, PDL, MXFP8 HC/prefill3/prefill4, chunk-invariant WY GDN scan, ReplaySSM verify, and multi-stream scaling to 32 streams |
| `0002` | EXL3 bring-up | EXL3 CUDA support on GB10 (`dense3`, `x3seg`, `lin2`, `pfdense`, `mul1` 4-bit prompt MoE, fused shared expert, F16 dense/HC/router/PLE, standalone n-gram shards, MTP/DFlash2 64K shortlist) |
| `0003` | Prefill attn + Head screen + VL3 | 4-row `union4` sparse QSA prompt attention, coalesced MXFP8/MoE epilogues, mathematically certified-lossless 4-bit shadow LM-head screen ported to EXL3 `lm_head`, and VL3 Model C learned verify-width predictor |
| `0004` | EXL3 MoE & routing | Fused `ld_epi` EXL3 decode MoE (zero global Z), `topkPlanR8` routing fusion, deterministic `s64` fixed-point prefill MoE down, and `pfdense_k10` 5-bit MTP projections |
| `0005` | Wave 1 | Native `sm_121a` MXFP8 EXL3 MoE & hybrid cuBLASLt dense prefill, MXFP8 TensorCore HC prefill, single-CTA SK=4 fused decode MoE, batched multi-lane prompt prefill, and 128-row certified head screen |
| `0006` | Wave 2 | Bit-exact 33–64 row EXL3 dense decode kernels (`lanes4`/`lanes4c`), 256-thread Gate \|\| Up fused MoE, 3-stage `tf_affine4_screen128`, halved SMEM EXL3 dequant, and unbranched full-tile MMA fast path |
| `0007` | Wave 3 | Prefill and concurrency kernel optimizations across EXL3 dispatch, `union4` attention, GDN WY scan, and DFlash2 draft frame fusions |
| `0008` | Wave 4 | Persistent all-K=512 SMEM MXFP8 EXL3 MoE down (`red.global.add.noftz.f16x2`), fused shared SwiGLU+FWHT128+MXFP8, zero-spill HC writeback/down (`0 B` spills), and log2 `ex2.approx` `union4` attention |
| `0009` | Wave 5 | Fused 2/3/4-way FWHT128 MXFP8 pre-quantization inside HC up+mix, fused HC writeback+down+act, single-read fused router+top-k (`BM=128`), and XOR-swizzled 0-spill EXL3 dequant |
| `0010` | Wave 6 | FP16 `m16n8k16` MMA GDN WY K2 (improving 16,384-row KL from `0.022331` to `0.021866`), overlapped `cp.async` EXL3 MoE down/up, and vectorized `union4` bitmask loads |
| `0011` | Wave 7 | `L2::evict_first` streaming hints for EXL3 dense & MXFP8 HC decode, 48-SM GB10 `decodePlan`, co-resident 128-thr HC up+mix (`M<=16`), 1-warp weight-first PDL router, and streaming `float4` GDN + 512-CTA ReplaySSM |
| `0012` | Wave 8 | Bit-exact 2-warp 136-CTA fused HC down+act (`fn_hcn_mxfp8_down_act_2w_sk8`, −80 launches/step), 128-CTA HC up+mix with XSM elision (`fn_hcn_mxfp8_up_mix_dec16_k4_n16`), and split-block MoE router (`eb2_k256` / `eb4_k128`, 0 barriers, `0 B` spills) |

## Credits

- [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0): upstream CUDA Flash Next engine, server,
  and runtime these patches build on.
- [turboderp/exllamav3](https://github.com/turboderp-org/exllamav3) (MIT): EXL3 format, `mul1` trellis codebook, and
  quantizer used for `jayleaton/Qwen4-35B-A3B-EXL3`.
- [Qwen](https://huggingface.co/Qwen): Qwen4-35B-A3B (Apache-2.0), including its MTP head and vision tower.
- [RadixArk](https://huggingface.co/RadixArk): DFlash2 drafter for Qwen4-35B-A3B.
- bonellisystems / Basalt and Alssndr0: prior art for multi-row `union4` sparse QSA prompt attention, SMEM-staged 16B
  coalesced epilogues, and contiguous sorted MoE activations (reimplemented in patch `0003`).
- ZReich, sojufx, and SGLang: prior art for exact head rerank and ReplaySSM deferred GDN verify state commits.

## Licences

- **This repository** (scripts, tools, docs): MIT, see [LICENSE](../LICENSE).
- **Engine patches** (`patches/cuda/`): changes to TensorFold, under TensorFold's licence terms (Apache-2.0).
- **Checkpoint:** Apache-2.0, as stated by `jayleaton/Qwen4-35B-A3B-EXL3` (`LICENSE`, pinned in `pins.json`).
- **Drafter:** `RadixArk/Qwen4-35B-A3B-Dflash2` is **unlicensed**: its repository declares no licence at the pinned
  revision. `fetch.sh` downloads it only with `--with-drafter`; omit `--drafter` to serve with the checkpoint's own
  Apache-2.0 MTP head.
