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
| **AMD Radeon AI PRO R9700 (32 GB)** | [`r9700/`](r9700/) | EXL3 4.36 bpw (`v3`) | DFlash2 (`128K` ctx, vision, xgrammar); `400K` on NVMe KV | **434.0** code / **690.1** edit / **682** x16 distinct / **13.68K** 8K PF | `0.0191` / `96.20%` top-1 | **Ready** |
| **Apple Silicon (Metal, M5 Ultra 96 GiB)** | [`mac/`](mac/) | EXL3 4.08 bpw | Auto: DFlash2 + MTP-4 (`32K` ctx, vision); `--drafter-bits 8` Q8 DFlash2; `400K` on NVMe KV (experimental) | **371.4** DFlash2 Q8 / **358.6** auto / **798.6** C=8 auto / **1,384.6** C=32 / **14,301** 8K PF | `0.02358` / `95.61%` top-1 | **Ready** |
| **NVIDIA DGX Spark (GB10)** | [`spark/`](spark/) | EXL3 4.08 bpw (`v2`) | Option B: DFlash2 + MTP (`64K` ctx, xgrammar); `400K+` on NVMe KV | **227.5** code / **224.0** code2 / **71.81** plain / **7.31K** 8K & **7.57K** 32K PF / **1,644** C=32 | `0.02193` (`0/16,384` misses) | **Ready** |

---

## AMD Radeon AI PRO R9700 (32 GB) — [`r9700/`](r9700/)

Measured on one stock Radeon AI PRO R9700 (`0 mV` offset, `300 W` board power, ROCm/HIP 7.17, Linux x86_64) serving
[`jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3`](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3) with
DFlash2 speculative decoding by default (`--mtp-drafts 3` available with no extra download).

### Measured Stats (`r9700/`)

Release rc3o (`patches/hip` 0001-0019, tree `3e915a0a09b2`), stock card; rc3m is the previous release. One-stream
drafted and plain rows are medians of 3 runs (min-max in brackets); see [`r9700/receipts/r9700x1/bench-receipt.json`](r9700/receipts/r9700x1/bench-receipt.json)
for the full recorded batch. The same binary also natively serves `EXL3-INT8` (`mul24`) checkpoints (**484.3** stock →
**505.45–507.46 tok/s** tuned DFlash2 code on `kusuriya-labs` 4.0 bpw; see [`r9700/README.md`](r9700/README.md#optional-tuning--exl3-int8-4bpw-highlights)).

| Metric | rc3m | rc3o (shipped) |
| --- | ---: | ---: |
| Decode — code, 1 stream, DFlash2 (default) | 404.4 tok/s | **434.0 tok/s** (433.7-434.8) |
| Decode — edit, 1 stream, DFlash2 (default) | 614.5 tok/s | **690.1 tok/s** (688.3-692.9) |
| Decode — code / edit, 1 stream, `--mtp-drafts 3` | 227.6 / 459.5 tok/s | **235.0 / 487.6 tok/s** (234.7-235.0 / 486.6-488.5) |
| Decode — plain (no drafts), 1 stream | 146.2 tok/s | **146.3 tok/s** (139.7-146.7) |
| Decode — 16 concurrent streams, same / distinct prompts (total, plain) | 1,008 / 623 tok/s | **1,022** (1,004 code / 1,039 chat) / **682 tok/s** |
| Prefill — 8K / 32K-token prompt | 12.97K / 12.71K tok/s | **13.68K / 13.44K tok/s** |
| Long context — 400K-token prompt, KV on NVMe (`recipe serve long`) | 6,396 prefill / 253.6 decode | **7,036 tok/s** prefill (warm; 6,395 cold), **285.6-289.2 tok/s** decode |
| Quality — KL / top-1 vs HF BF16 | 0.0191 / 96.20% | **0.0191 / 96.20%** |
| Parity | | Drafts == plain, x1 == x16/x32, run-to-run identical, `0` GPU faults |

See [`r9700/README.md`](r9700/README.md#gates) for full gates, optional `-80 mV / 1340 MHz` tuning, and `EXL3-INT8` numbers.

### Quick Start (`r9700/`)

```bash
git clone https://github.com/jayleaton/qwen4-35b-a3b-tensorfold.git && cd qwen4-35b-a3b-tensorfold/r9700
./run.sh start   # Ubuntu/HIP preflight, downloads weights & builds engine once, starts background server
./run.sh stop    # cleanly stops the server and releases GPU VRAM
```

Use `./run.sh start --no-drafter` for MTP-3 without the unlicensed DFlash2 drafter, or `./run.sh status` / `./run.sh logs -f`
to inspect the running server.

See [`r9700/README.md`](r9700/README.md) for Ubuntu 24.04/26.04 ROCm/HIP prerequisites, troubleshooting, profiles (`default`,
`mtp`, `long`, `x16`), gates, known limits, and drafter licence notes.

---

## Apple Silicon (Metal) — [`mac/`](mac/)

Measured on an Apple M5 Ultra (64-core GPU, 96 GiB unified memory) serving
[`jayleaton/Qwen4-35B-A3B-EXL3`](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3) (4.08 bpw, RC13 engine,
`patches/metal` 0001-0033, tree `34dbdde028c8`) standalone or through
[LocalRouter](https://github.com/jayleaton/localrouter), with auto speculative decoding by default (the DFlash2 drafter
plus `--mtp-drafts 4`; `--drafter-bits 8` for Q8 DFlash2; `--mtp-drafts 3` alone without the unlicensed drafter).

### Measured Stats (`mac/`)

| Metric | RC9 | RC13 (shipped) |
| --- | ---: | ---: |
| Prefill — cold 8K / 16K / 32K-token prompt (33 GB RAM) | 13,541 / 13,388 / 13,365 tok/s | **14,301 / 14,173 / 14,102 tok/s** |
| Prefill — long-ctx 64K DFlash2 (`8K longdoc` TTFT vs RC11) | – | **13,530 tok/s** (`13,526` RC12, `+49.4%`; `-23.5%` to `-24.0%` TTFT) |
| First token — fresh 128K / 400K needle prompt (400K profile experimental)¹ | 10.43 / 32.76 s | **10.43 / 32.76 s** |
| Decode — 1 stream, `splashx1` code (640 tok, 4-run median): DFlash2 Q8 / Q4 / auto | 364.8 (peak 365.8) / 362.2 / 348.4 tok/s | **371.4** (peak **373.2**) / **370.3** / **358.6 tok/s** |
| Decode — 1 stream, 4-prompt median, auto (default), code / chat | 333.0 / 195.7 tok/s | **342.0 / 199.6 tok/s** |
| Decode — 1 stream, 4-prompt median, DFlash2 Q4, code / chat | 343.2 / 202.5 tok/s | **348.4 / 208.5 tok/s** |
| Decode — 1 stream, 4-prompt median, `--mtp-drafts 3` (no drafter), code / chat¹ | 234.6 / 187.1 tok/s | **234.6 / 187.1 tok/s** |
| Decode — 1 stream, 4-prompt median, plain, code / chat | 143.0 / 142.5 tok/s | **147.9 / 147.3 tok/s** (`~92%+` cold DRAM floor) |
| Decode — total over 8 streams, plain / DFlash2 Q4 / auto (code) | 621.4 / 704.9 / 788.3 tok/s (peak 803.0) | **638.0 / 733.0 / 798.6 tok/s** (peak **813.5**) |
| Decode — total over 32 streams, plain / DFlash2 Q4 / auto (code, 55–60 GB) | 1,291.8 / 1,267.2 / 1,232.4 tok/s | **1,384.6 / 1,347.4 / 1,312.5 tok/s** (`splashc` **1,015.3**) |
| Quality — KL / top-1 vs HF BF16 (internal 8×2048 set) | 0.02355 / 95.54% | **0.02358 / 95.61%** |
| Correctness & parity — `dfgate` 18/18, SHA-256 vs RC8, Zig test suites | PASS (18/18, 21/21) | **PASS** (18/18, 21/21 + 6/6 + 8/8 SHA-256 exact, 7/7 suites) |
| OpenCode soak | post-release (RC4: 705/705) | post-release (RC4: **705/705** over 66.6 minutes) |

¹ Measured on the unified RC8+NAX prefill gate (`patches/metal` 0001-0028); RC13 (`0030–0033`) re-gated KL (`0.02358` / `95.61%`), `dfgate` 18/18 (all 6 modes including Q8 drafter), cold 8K/16K/32K and 64K prefill, 21/21 SHA-256 exact parity vs RC8 (`+6/6` 32K/64K, `+8/8` diverse), 7/7 Zig test suites, and 0 new `lean_check.py` warnings. On 64 GPU cores, `splashx1` DFlash2 Q8 (**371.4** median, **373.2** peak) beats the 80-core `m5u-moe-splash` 371.3 peak, and plain x1 (**147.9 / 147.3**) hits `~92%+` of practical single-row floor against the measured `1,148.0 GB/s` cold DRAM roofline.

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

## NVIDIA DGX Spark (GB10, CUDA) — [`spark/`](spark/)

Measured on one NVIDIA DGX Spark (`GB10`, `sm_121a`, 48 SMs, 128 GB unified memory, CUDA 13.0, Ubuntu 24.04 aarch64)
serving [`jayleaton/Qwen4-35B-A3B-EXL3`](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3) (4.08 bpw v2, Wave 8
engine, `patches/cuda` 0001–0012, tree `442d1aec93e5`) with Option B speculative decoding by default (DFlash2 drafter
paired with the checkpoint's MTP head; drop `--drafter` for MTP-only without the unlicensed drafter).

### Measured Stats (`spark/`)

Wave 8 (`patches/cuda` 0001–0012, tree `442d1aec93e5`). Cold prefill, plain `x1` decode, and Option B decode are
paired ABBA measurements with page cache dropped between slots against GB10's independent raw silicon floor
(`235.8 GB/s` DRAM read, `148–176 TFLOPS` MXFP8).

| Metric | Wave 8 (shipped) |
| --- | ---: |
| Cold prefill — 8K / 32K real text (paired ABBA) | **7,305.7** (peak **7,308.7**) / **7,570.1 tok/s** (peak **7,587.0**) (`76.0% / 81.3%` silicon floor) |
| Decode — plain (`--no-drafts`), 1 stream (paired ABBA) | **71.81 tok/s** (peak **72.4**, `8/8` wins, `74.8%` DRAM floor; DF2 1r window `13.72 ms`) |
| Decode — Option B DFlash2, 1 stream, `code` / `code2` | **227.5** (peak **229.6**) / **224.0 tok/s** |
| Decode — Option B DFlash2, 1 stream, `chat` / `chat2` | **113.0** (peak **117.4**) / **97.0 tok/s** |
| Decode — Option B batched copies, `x4` / `x16` (aggregate) | **220.2** / **579.5 tok/s** |
| Decode — Option B distinct prompts, `N=1 / 8 / 16 / 32` (aggregate) | **137.6 / 328.3 / 469.2 / 624.9 tok/s** |
| `sparkDash` `c=32` aggregate — `code` / `struct` / `json` / `prose` | **1,644.2 / 1,528.0 / 1,035.6 / 761.2 tok/s** |
| Quality — 16,384-row teacher-forced KL vs HF BF16 (`hs0` / `hs1`) | **0.021866 / 0.021930** (`0/16,384` argmax misses, `0.0` max top-1 diff) |
| Parity, spills & tests | **24/24 exact SHA-256** (`n-hs1 == d-hs1` and `w8 == w7`), `0 B` spills, `13/13` Zig suites PASS, `0` CUDA errors |

### Quick Start (`spark/`)

```bash
cd spark
./fetch.sh ~/models --with-drafter   # checkpoint + DFlash2 drafter, SHA-256 verified (~63 GB); drop --with-drafter for MTP only
./setup.sh ~/src/tensorfold          # clones TensorFold pin, applies patches/cuda, builds for -Dgpu=spark -Dflashnext-shape=a3b

TF_FLASHNEXT_DECODE_GRAPH=1 TF_FLASHNEXT_PDL=1 TF_FLASHNEXT_HEAD_SCREEN=1 \
TF_QMMF_FOLD=1 TF_FLASHNEXT_HC_WEIGHTS=mxfp8 TF_FLASHNEXT_DFLASH_SUBSET=0 TF_FLASHNEXT_DFLASH_CHAIN=0 \
~/src/tensorfold/zig-out/native/bin/tensorfold-native serve ~/models/Qwen4-35B-A3B-EXL3 \
  --name qwen4-35b-a3b --context 65536 --parallel 16 --drafter ~/models/Qwen4-35B-A3B-Dflash2 --drafter-bits 0
```

See [`spark/README.md`](spark/README.md) for the full recipe card, speed switches, 400K+ NVMe KV tiering, page-cache
drop helper (`tools/drop_cache.py`), xgrammar option, patch series, and drafter licence notes.

---

## Licence

The scripts, tools and docs in this repository are MIT ([LICENSE](LICENSE)). Engine patches carry TensorFold's licence
terms (Apache-2.0), and model weights carry their own licences; each folder's README lists them.
