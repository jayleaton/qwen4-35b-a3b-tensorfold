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
| **AMD Radeon AI PRO R9700 (32 GB)** | [`r9700/`](r9700/) | EXL3 4.36 bpw (`v3`) | DFlash2 (`128K` ctx, vision, xgrammar); `400K` on NVMe KV | **404.4** code / **614.5** edit / **623** x16 distinct / **12.97K** 8K PF | `0.0191` / `96.20%` top-1 | **Ready** |
| **Apple Silicon (Metal, M5 Ultra 96 GiB)** | [`mac/`](mac/) | EXL3 4.08 bpw | Auto: DFlash2 + MTP-4 (`32K` ctx, vision); `400K` on NVMe KV (experimental) | **277.5** auto code / **176.4** auto chat / **214.4** MTP-3 code / **10,833** 8K PF | `0.02435` / `95.57%` top-1 | **Ready** |
| **NVIDIA DGX Spark (GB10)** | `spark/` | Mixed FP8/NVFP4 | — | — | — | In progress |

---

## AMD Radeon AI PRO R9700 (32 GB) — [`r9700/`](r9700/)

Measured on one stock Radeon AI PRO R9700 (`0 mV` offset, `300 W` board power, ROCm/HIP 7.17, Linux x86_64) serving
[`jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3`](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3) with
DFlash2 speculative decoding by default (`--mtp-drafts 3` available with no extra download).

### Measured Stats (`r9700/`)

Release rc3m (`patches/hip` 0001-0018), stock card; rc3h is the previous release. One-stream drafted and plain rows
are rc3m's median of 3 runs (min-max in brackets); the rest, and the rc3h column, come from one bench batch that ran
both side by side (rc3h's 400K row is from its own release).

| Metric | rc3h | rc3m (shipped) |
| --- | ---: | ---: |
| Decode — code, 1 stream, DFlash2 (default) | 338.0 tok/s | **404.4 tok/s** (402.5-405.1) |
| Decode — edit, 1 stream, DFlash2 (default) | 523.6 tok/s | **614.5 tok/s** (612.2-615.2) |
| Decode — code / edit, 1 stream, `--mtp-drafts 3` | 221.9 / 400.9 tok/s | **227.6 / 459.5 tok/s** (226.0-227.8 / 457.0-460.3) |
| Decode — plain (no drafts), 1 stream | 144.2 tok/s | **146.2 tok/s** (144.6-146.3) |
| Decode — 16 concurrent streams, same / distinct prompts (total, plain) | 874 / 550 tok/s | **1,008 / 623 tok/s** |
| Prefill — 8K / 32K-token prompt | 11.10K / 10.40K tok/s | **12.97K / 12.71K tok/s** |
| Long context — 400K-token prompt, KV on NVMe (`recipe serve long`) | 5,433 prefill / 189.8 decode | **6,396 tok/s** prefill, **253.6 tok/s** decode |
| Quality — KL / top-1 vs HF BF16 | 0.0206 / 95.91% | **0.0191 / 96.20%** |
| Parity | | Drafts == plain, x1 == x16, run-to-run and chunk identical, `0` GPU faults |

Recipe kit gates on rc3m: 7 pass, 1 skip (`long_context`), and `cache_parity` fails without a `--fresh-url` server,
as on rc3h; T=1 head-screen on == off parity holds. See [`r9700/README.md`](r9700/README.md#gates).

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
[`jayleaton/Qwen4-35B-A3B-EXL3`](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3) (4.08 bpw, RC6 engine) standalone
or through [LocalRouter](https://github.com/jayleaton/localrouter), with auto speculative decoding by default (the
DFlash2 drafter plus `--mtp-drafts 4`; `--mtp-drafts 3` alone without the unlicensed drafter).

### Measured Stats (`mac/`)

| Metric | Result |
| --- | ---: |
| Prefill — 8K / 32K-token prompt | **10,833 / 10,750 tok/s** (RC5: 8,620 / 8,300; RC4: 4,518 / 4,327) |
| First token — fresh 128K / 400K prompt (400K profile experimental) | 13.3 / 42.25 s (RC5: 16.5 / 53.5 s; RC4: 34.3 / 139.3 s) |
| Decode — 1 stream, plain, code / chat | 127.7 / 127.4 tok/s (RC5: 127.8 / 128.4; RC4 code: 119.5) |
| Decode — 1 stream, `--mtp-drafts 3` (no drafter), code / chat | 214.4 / 175.1 tok/s (RC5: 212.2 / 174.8; RC4 code: 216.4) |
| Decode — 1 stream, auto (default), code / chat | **277.5 / 176.4 tok/s** (RC5: 287.4 / 169.5; RC4: 304.5 / 173.8) |
| Decode — total over 8 / 16 streams, plain / auto | code: 540.3 / 779.8 plain, 532.8 / 760.6 auto; chat: 516.2 / 771.8 plain, 444.8 / 674.5 auto (RC5 plain code: 539.1 / 768.7)¹ |
| Quality — KL / top-1 vs HF BF16 (internal set) | **0.02435 / 95.57%** (RC5: 0.02406 / 95.72%; RC4: 0.02275 / 95.68%) |
| Correctness — drafted == plain, images, cancel, cache reuse | PASS |
| OpenCode soak | post-release (RC4: **705/705** over 66.6 minutes) |

¹ Measured on RC6 `737dfdfbe9` (patches 0001-0020, load 1.7); auto A/B-checked as neutral at C=8/16; plain is unaffected by patch 0021.

### Quick Start (`mac/`)

```bash
cd mac
./fetch.sh ~/models --with-drafter   # checkpoint + DFlash2 drafter, SHA-256 verified (~63 GB); drop --with-drafter for MTP-3 only
./setup.sh ~/src/tensorfold          # clones TensorFold pin, applies patches/metal, builds engine + libjpeg-turbo 3.1.4.1 (needs cmake)

~/src/tensorfold/zig-out/native/bin/tensorfold-native serve \
  ~/models/Qwen4-35B-A3B-EXL3 \
  --name qwen4-35b-a3b --context 32768 --parallel 1 \
  --prompt-cache-gib 4 --vision --drafter ~/models/Qwen4-35B-A3B-Dflash2 --mtp-drafts 4
```

See [`mac/README.md`](mac/README.md) for the full recipe card, the 400K profile, the drafter licence note, the oMLX
comparison (as reported by libre-software.net), xgrammar option, gates and credits.

---

## Licence

The scripts, tools and docs in this repository are MIT ([LICENSE](LICENSE)). Engine patches carry TensorFold's licence
terms (Apache-2.0), and model weights carry their own licences; each folder's README lists them.
