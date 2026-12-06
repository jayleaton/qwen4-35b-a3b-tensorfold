<p align="center">
  <a href="https://x.com/jayleaton"><img src="https://img.shields.io/badge/Follow-%40jayleaton-000000?logo=x&logoColor=white" alt="Follow @jayleaton"></a>
  <a href="https://buymeacoffee.com/jayleaton"><img src="https://img.shields.io/badge/Buy_Me_a_Coffee-Support-FFDD00?logo=buymeacoffee&logoColor=black" alt="Buy Me a Coffee: Support"></a>
</p>

Follow me on X for more updates: https://x.com/jayleaton
Support my work here: https://buymeacoffee.com/jayleaton

# Qwen4-35B-A3B on TensorFold

Reproducible, self-contained recipes for serving [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) with
[TensorFold](https://github.com/ashhart/TensorFold), organized one folder per hardware target. Each folder pins the
exact upstream TensorFold commit, engine patches, model weights (by SHA-256), build/serve scripts, and measured gates.

## Published Recipes

| Hardware | Folder | Quant | Default Serve | Headline Speed | Quality (KL vs HF BF16) | Status |
| --- | --- | --- | --- | --- | --- | --- |
| **AMD Radeon AI PRO R9700 (32 GB)** | [`r9700/`](r9700/) | EXL3 4.36 bpw (`v3`) | DFlash2 (`128K` ctx, vision, xgrammar) | **284.9** code / **380.9** edit / **587.5** x16 / **11.52K** 8K PF | `0.0206` / `95.91%` top-1 | **Ready** |
| **Apple Silicon (Metal, M5 Ultra 96 GiB)** | [`mac/`](mac/) | EXL3 4.08 bpw | MTP-3 (`32K` ctx, vision) | **185.9** MTP code / **109.3** plain (`188.5` via LocalRouter + DFlash2) | `0.0213` / `95.78%` top-1 | **Ready** |
| **NVIDIA DGX Spark (GB10)** | `spark/` | Mixed FP8/NVFP4 | — | — | — | In progress |

---

## AMD Radeon AI PRO R9700 (32 GB) — [`r9700/`](r9700/)

Measured on one stock Radeon AI PRO R9700 (`0 mV` offset, `300 W` board power, ROCm/HIP 7.17, Linux x86_64) serving
[`jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3`](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3) with
DFlash2 speculative decoding by default (`--mtp-drafts 3` available with no extra download).

### Measured Stats (`r9700/`)

| Metric | `v3` (4.36 bpw, shipped) | `4.08 bpw` (reference) |
| --- | ---: | ---: |
| Decode — code, 1 stream, DFlash2 (default) | **284.9 tok/s** | 305.4 tok/s |
| Decode — edit, 1 stream, DFlash2 (default) | **380.9 tok/s** | 368.5 tok/s |
| Decode — code / edit, 1 stream, `--mtp-drafts 3` | 208.8 / 319.1 tok/s | 221.4 / 348.8 tok/s |
| Decode — plain (no drafts), 1 stream | 138.1 tok/s | 165.5 tok/s |
| Decode — 16 concurrent streams (`x16`, total) | **587.5 tok/s** | 601.3 tok/s |
| Prefill — 8K / 32K-token prompt | **11.52K / 10.79K tok/s** | 11.54K / 10.80K tok/s |
| Quality — KL / top-1 vs HF BF16 | **0.0206 / 95.91%** | 0.0231 / 95.78% |
| Parity & soak | Drafts == plain, x1 == x16, **806/806** soak (`0` errors), **3/3** OpenCode tasks (`25/25` tool calls, `175.6 tok/s` median), `0` GPU faults | — |

### Quick Start (`r9700/`)

```bash
cd r9700
./fetch.sh ~/models            # checkpoint + DFlash2 drafter, SHA-256 verified (~64 GB); pass --no-drafter for MTP-3 only
./setup.sh ~/src/tensorfold    # clones TensorFold pin, applies patches/hip, builds engine + libtfgrammar

~/src/tensorfold/zig-out/native-hip/bin/tensorfold-native serve \
  ~/models/Qwen4-35B-A3B-EXL3-4.36bpw-v3 \
  --name qwen4-35b-a3b --context 131072 --parallel 1 \
  --policy exl3_int8=on,hc_i8=on,head_screen=on \
  --vision --prompt-cache-gib 4 --drafter drafter --drafter-bits 4
```

See [`r9700/README.md`](r9700/README.md) for the full recipe card, MTP-3 serve command, gates, known limits, and
drafter licence notes.

---

## Apple Silicon (Metal) — [`mac/`](mac/)

Measured on an Apple M5 Ultra (96 GiB unified memory) serving
[`jayleaton/Qwen4-35B-A3B-EXL3`](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3) (4.08 bpw) standalone or through
[LocalRouter](https://github.com/jayleaton/localrouter), with `--mtp-drafts 3` by default (optional DFlash2 drafter).

### Measured Stats (`mac/`)

| Metric | Result |
| --- | ---: |
| Engine bench — MTP-3 (default), code, 1 stream | **185.9 tok/s** (`179.8` on recipe check) |
| Engine bench — plain decode, 1 stream | 109.3 tok/s |
| LocalRouter end-to-end — code with `--drafter` | **188.5 tok/s** |
| LocalRouter TTFT — 3.1K / 9.5K / 31.6K prompts | 1.46 / 3.80 / 12.7 s |
| Peak memory (`phys_footprint`, 31.6K prompt + image + 4 GiB cache) | 29.48 GiB (`31.00 GiB` booked) |
| Quality & parity | KL `0.02130` / `95.78%` top-1 (wikitext-2 public: `0.05332` / `90.55%`); `18/18` MTP == plain |

### Quick Start (`mac/`)

```bash
cd mac
./fetch.sh ~/models            # checkpoint at pinned revision, SHA-256 verified (~62 GB); pass --with-drafter for DFlash2
./setup.sh ~/src/tensorfold    # clones TensorFold pin, applies patches/metal, builds engine

~/src/tensorfold/zig-out/native-metal/bin/tensorfold-native serve \
  ~/models/Qwen4-35B-A3B-EXL3 \
  --name qwen4-35b-a3b --context 32768 --parallel 1 \
  --prompt-cache-gib 4 --vision --mtp-drafts 3
```

See [`mac/README.md`](mac/README.md) for the full recipe card, LocalRouter setup, xgrammar option, and gates.

---

## Licence

The scripts, tools and docs in this repository are MIT ([LICENSE](LICENSE)). Engine patches carry TensorFold's licence
terms (Apache-2.0), and model weights carry their own licences; each folder's README lists them.
