# Qwen4 35B-A3B (EXL3) on an AMD Radeon AI PRO R9700

TensorFold serving [jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3)
(EXL3, 4.36 bits per weight) on one AMD Radeon AI PRO R9700 (32 GB, RDNA 4, `gfx1201`) through HIP. The default serve
drafts with the DFlash2 drafter: **1,252.0 tok/s at C=48 (`1,083.0` C=32), 13,925 tok/s 8K prefill, and 774.2 edit / 421.8 code tok/s on `4.36bpw-v3`** (and **1,453.5 tok/s at C=63 / 1,169.8 C=32 / 907.3 edit / 518.7 code tok/s on `EXL3-INT8`**; solo DFlash2 measured on a reconstructed prompt set — see [Speed](#speed)), one stock 300 W card, every reply token-identical
to plain decode and bit-exact across concurrency levels. The engine is public upstream TensorFold at a pinned commit plus the 24 patches in `patches/hip`
(Waves 2–10, vision scratch & prompt cache, and `0024` batch-invariance & prefill-tail parity, tree `a04755176f35`). Its OpenAI-compatible server runs standalone.

## Quick Start (3 lines)

```bash
git clone https://github.com/jayleaton/qwen4-35b-a3b-tensorfold.git && cd qwen4-35b-a3b-tensorfold/r9700
./run.sh start   # checks Ubuntu/HIP setup, downloads weights (~64 GB) & builds engine on first run, starts server
./run.sh stop    # stops the server cleanly and frees GPU VRAM
```

- **No unlicensed drafter:** `./run.sh start --no-drafter` uses the checkpoint's built-in `--mtp-drafts 3` head instead
  (235.0 code / 487.6 edit tok/s; see [Licences](#licences)).
- **Inspect or verify:** `./run.sh status`, `./run.sh logs -f`, `./run.sh check` (runs preflight only before downloading).
- **Custom paths/port:** `MODEL_DIR=/nvme/models PORT=8081 ./run.sh start` (also supports `--profile mtp|long|x16`).

Once `./run.sh start` prints `Qwen4-35B-A3B (R9700) is ready!`, send an OpenAI-compatible request:

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":16,"temperature":0}' \
  | jq -r '.choices[0].message.content'
```

## Ubuntu 24.04 (and 26.04) + AMD ROCm/HIP Prerequisites

If this is a fresh Ubuntu machine, complete these one-time setup steps before `./run.sh start`:

### 1. Base tools & GPU group permissions

```bash
sudo apt update && sudo apt install -y git jq curl python3 xz-utils
sudo usermod -aG render,video "$USER"
```

Log out and back in (or run `newgrp render` in your current shell) so your user has read/write access to `/dev/kfd` and
`/dev/dri/renderD*`.

### 2. ROCm / HIP driver & SDK (for RDNA 4 / `gfx1201`)

Install AMD's ROCm runtime and HIP compiler (`hipcc`) via AMD's official Ubuntu installer (`amdgpu-install`), then
register `/opt/rocm/lib` with the dynamic linker so `libamdhip64.so` is found automatically:

```bash
# Follow AMD's ROCm Linux installation guide for Ubuntu 24.04/26.04 with RDNA 4 (gfx1201) support:
#   https://rocm.docs.amd.com/projects/install-on-linux/en/latest/
# Ensure both the runtime and HIP compiler (hipcc) are installed, then register the libraries:
echo '/opt/rocm/lib' | sudo tee /etc/ld.so.conf.d/rocm.conf
sudo ldconfig
```

### 3. Zig 0.17.0 (not packaged by Ubuntu `apt`)

```bash
mkdir -p ~/opt
curl -fL https://ziglang.org/download/0.17.0/zig-x86_64-linux-0.17.0.tar.xz | tar -xJ -C ~/opt
mv ~/opt/zig-x86_64-linux-0.17.0 ~/opt/zig-0.17.0
export PATH="$HOME/opt/zig-0.17.0:$PATH"
# Persist in ~/.bashrc:
echo 'export PATH="$HOME/opt/zig-0.17.0:$PATH"' >> ~/.bashrc
```

### 4. Verify before starting

```bash
amd-smi static --asic | grep -E 'MARKET_NAME|TARGET_GRAPHICS_VERSION'   # or: rocm-smi --showproductname
rocminfo | grep -E 'Name:|Marketing Name:'                              # expect gfx1201
/opt/rocm/bin/hipcc --version                                           # expect ROCm/HIP 7.x+
zig version                                                             # expect 0.17.0
./run.sh check                                                          # runs all preflight checks
```

> **Note:** On ROCm 10.1+, `rocm-smi` prints a deprecation notice in favour of `amd-smi`. Both `amd-smi` and `rocminfo`
> work; `./run.sh` uses `rocminfo`/`amd-smi` and kernel sysfs automatically.

## Troubleshooting (Ubuntu + AMD/HIP)

| Symptom | Cause | Fix |
| --- | --- | --- |
| `Permission denied` on `/dev/kfd` or `HipFailed` / `0 GPUs` | User is not in `render` and `video` groups yet | Run `sudo usermod -aG render,video "$USER"`, then log out and back in (verify with `id -nG` and `ls -l /dev/kfd`). |
| `DriverUnavailable` or cannot open `libamdhip64.so` | `/opt/rocm/lib` is not in `ldconfig`, or only a versioned `.so.7` exists | Run `echo '/opt/rocm/lib' \| sudo tee /etc/ld.so.conf.d/rocm.conf && sudo ldconfig`, or set `TENSORFOLD_HIP=/opt/rocm/lib/libamdhip64.so` (`./run.sh` auto-detects and exports this). |
| `this GPU is gfx1036; this build's kernels are for gfx1201` | Ryzen integrated GPU is GPU ordinal 0 ahead of the R9700 | Run `rocminfo` to find the `gfx1201` ordinal and set `HIP_VISIBLE_DEVICES=<N>` (`./run.sh` auto-selects the `gfx1201` ordinal when `HIP_VISIBLE_DEVICES` is unset). |
| `HSA_OVERRIDE_GFX_VERSION` errors or kernel arch mismatch | Stale `HSA_OVERRIDE_GFX_VERSION` from older ROCm setups | Run `unset HSA_OVERRIDE_GFX_VERSION`. RDNA 4 (`gfx1201`) runs natively in ROCm and should not be overridden. |
| `hip/hip_runtime_api.h: No such file` during `zig build` | `hipcc` resolved via `/usr/bin/hipcc` instead of `/opt/rocm/bin/hipcc`, so `../include` points at `/usr/include` | Pass `HIPCC=/opt/rocm/bin/hipcc` (or `-Dhip-include=/opt/rocm/include`). Both `./run.sh` and `./setup.sh` handle this automatically. |
| `zig: command not found` or wrong Zig version | Ubuntu `apt`/`snap` does not ship Zig `0.17.0` | Install Zig `0.17.0` into `~/opt/zig-0.17.0` (step 3 above) or set `ZIG=/path/to/zig`. |
| `KV_DIR is on tmpfs` in `--profile long` (400K ctx) | `kv_dir` points at a RAM-backed filesystem instead of SSD/NVMe | Pass `--kv-dir /path/to/ssd/kv` (or `KV_DIR=/path/to/ssd/kv`). |

## Profiles & CLI Options (`./run.sh`)

```bash
./run.sh start [options]   # idempotent: reuses built binary & verified weights, starts in background
./run.sh stop              # SIGTERM -> wait -> SIGKILL fallback, removes PID file, confirms VRAM freed
./run.sh status            # PID, profile, /v1/models health, GPU VRAM, log path
./run.sh logs [-f] [-n N]  # tail server logs (default: last 50 lines)
./run.sh check             # preflight checks only
```

| Profile (`--profile` / `PROFILE=`) | Context | Streams | Drafting | Notes |
| --- | ---: | ---: | --- | --- |
| `default` | 131,072 | 1 | DFlash2 (`--drafter-bits 4`) | Default. Fastest single-stream decode (421.8 code / 774.2 edit on `4.36bpw-v3`; 518.7 / 907.3 on `EXL3-INT8`, reconstructed prompt set; Wave 4 prior prompt set: 493.7 / 777.4 and 626.5 / 942.7). |
| `mtp` (or `--no-drafter`) | 131,072 | 1 | `--mtp-drafts 3` | Uses checkpoint's own Apache-2.0 MTP head (235.0 code / 487.6 edit tok/s in rc3o); skips unlicensed drafter download. |
| `long` | 409,600 | 1 | DFlash2 (or MTP with `--no-drafter`) | Spills KV past VRAM to `--kv-dir` (SSD/NVMe; `kv=nvme`). |
| `x16` | 8,192 | 16 | Plain | High-throughput batched serving (scales to 1,083.0 C=32 / 1,252.0 C=48 on `4.36bpw-v3`; 1,453.5 C=63 on `EXL3-INT8`). |

Key environment variables (or matching CLI flags): `MODEL_DIR` (`~/models`), `ENGINE_DIR` (`~/src/tensorfold`),
`TENSORFOLD_BIN` (reuse an existing `tensorfold-native` binary without rebuilding), `HOST` (`127.0.0.1`), `PORT`
(`8080`), `NAME` (`qwen4-35b-a3b`), `KV_DIR` (`r9700/kv`), `HF_TOKEN`, `HIPCC`, `ZIG`, `JOBS` (`12`).

---

This is the R9700 folder of the Qwen4-35B-A3B TensorFold recipes (one folder per hardware).
[`recipe.toml`](recipe.toml) holds the whole recipe in one file (pins, build, serve, gates, hardware) for the
[recipe kit](https://github.com/jayleaton/tensorfold-recipe-kit), or for a person to follow by hand.

## Recipe card

| | |
| --- | --- |
| Model | Qwen4-35B-A3B, EXL3 4.36 bpw (v3), `jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3` @ `48f2070541a1` (Apache-2.0) |
| Engine | [TensorFold](https://github.com/ashhart/TensorFold) `c05d9ff3b8` (upstream main, 2026-12-04) + `patches/hip` 0001-0024 (Waves 2–10, vision scratch & prompt cache, and batch-invariance parity, tree `a04755176f35`) |
| Default serve | DFlash2 drafter, `--policy exl3_int8=on,hc_i8=on,head_screen=on --context 131072 --parallel 1 --prompt-cache-gib 4 --vision` |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` @ `cb9d9b218715` (0.79 GB). **Unlicensed: its repository declares no licence** ([Licences](#licences)) |
| No-download option | `--mtp-drafts 3`: the checkpoint's own MTP head, no drafter (235.0 code / 487.6 edit tok/s, median of 3) |
| Long window | `long` arm: 409,600 tokens, attention caches past the card's window on an SSD (`kv=nvme`) |
| Measured on | one Radeon AI PRO R9700, stock clocks, 0 mV offset, 300 W board power, 32 GB of host RAM, ROCm with HIP 7.17, Linux x86_64 |
| Gates | Exact FP32 GDN state; KL 0.019074 (`4.36bpw-v3`) / 0.028144 (`EXL3-INT8`) vs HF BF16 (carried from Wave 4); `hashes.json` 12/12; `conformance.json` 6/6 (`p1`, incl. real eviction) + 76/76 (`p8` concurrent); vision prompt-cache on/off 9/9 (`v3` & `INT8`); `0 B` private spills; 0 GPU faults |

## Speed

Paired measurements on one stock Radeon AI PRO R9700 (`0 mV` offset, `300 W` board power, `1259 MHz` MCLK,
`HIP_VISIBLE_DEVICES=0`), greedy, default policy `exl3_int8=on,hc_i8=on,head_screen=on`. **Wave 4** is the prior release
(`0001–0020`, tree `34fd73e4e787`), **0023** is Waves 5–10 + vision prompt cache before the `0024` invariance fix
(`0001–0023`, tree `b0066958e543`), and **0024 (this recipe)** is the verified release (`0001–0024`, tree `a04755176f35`).
Full recorded measurements (including standalone confirmation on the exact `setup.sh` binary `b89aabe6f03f`) live in
[`receipts/r9700x1/bench-receipt.json`](receipts/r9700x1/bench-receipt.json).

> **Prompt-set note for solo rows:** The original Wave 4 solo prompt file (`code / chat / json`) was unavailable during
> re-measurement, so the `0023` and `0024` solo rows use a reconstructed 5-prompt suite (preserving the `edit` source,
> `ignore_eos=false`, median of 3). Compare `0024` directly against the paired `0023` column rather than across prompt
> sets; Wave 4 numbers are shown for reference from the prior receipt.

### `EXL3 4.36bpw-v3` (default checkpoint, stock 300 W)

| Cell | Wave 4 (`0020` ref) | Paired `0023` (`b006`) | `0024` (this recipe) |
| --- | ---: | ---: | ---: |
| Decode, solo DFlash2 (`code / edit`)¹ | 493.7 / 777.4 tok/s | 463.4 / 763.4 tok/s | **421.8 / 774.2 tok/s** |
| Decode, solo DFlash2 (`chat / json / long`)¹ | 219.9 / 319.3 / 350.5 tok/s | 278.1 / 295.9 / 308.1 tok/s | **273.1 / 295.9 / 305.1 tok/s** |
| Decode, solo plain `C=1` (`code / chat / edit / json / long`)¹ | 154.9 / 155.0 / 154.5 / 155.7 / 146.3 | 155.3 / 155.0 / 154.5 / 160.2 / 146.5 | **155.1 / 154.9 / 154.4 / 159.3 / 146.2 tok/s** |
| Decode, concurrent plain `C=32` (`agg_dec` / `agg_wall`) | 1,073.0 / – | 1,096.5 / 810.6 | **1,083.0 / 814.8 tok/s** (`+0.9%` vs Wave 4) |
| Decode, concurrent plain `C=48` (`agg_dec` / `agg_wall`) | 1,184.1 / 893.8 | 1,263.7 / 913.0 | **1,252.0 / 899.6 tok/s** (`+5.7%` vs Wave 4) |
| Cold prefill, `8K` (stock 300 W TDP wall) | 13,804 (14,018 cool) | 13,584 tok/s | **13,925 tok/s** |
| Cold prefill, `16K` / `32K` (stock 300 W TDP wall) | 13,789 / 13,541 | 13,746 / 13,570 | **13,764 / 13,575 tok/s** |
| Decode, solo `--mtp-drafts 3` (`code / edit`, rc3o ref) | 235.0 / 487.6 tok/s | – | 235.0 / 487.6 tok/s (rc3o ref) |
| `long` arm, 400K-token prompt (`kv=nvme`, rc3o ref) | 7,036 warm PF / 285.6–289.2 dec | – | 7,036 warm PF / 285.6–289.2 dec (rc3o ref) |

¹ Reconstructed solo prompt set on `0023`/`0024` (every reply `5/5` exact vs plain). On `4.36bpw-v3` `code`, unifying
`out_proj` to `SK=8` shifted the 1-ULP greedy stream (`5.172 → 4.741 tok/round`, 99 → 108 rounds) while per-round rate
changed only `89.59 → 88.96 rounds/s` (`-0.70%`); `edit` rose `+1.41%` (`763.4 → 774.2`). Plain `C=1` is within
`-0.06%` to `-0.14%` of `0023` (`-0.55%` on 29-token `json`).

### `EXL3-INT8-4bpw` (`mul24 0x00DCD12D`, same binary, stock 300 W)

The same release binary natively serves `EXL3-INT8` (`kusuriya-labs/shelf`) checkpoints using RDNA 4 `i8a8` WMMA
and pre-rotated `M=17..64` kernels with bit-exact even/odd accumulation matching `M<=16` (patch `0024`):

| Cell (`EXL3-INT8`, stock 300 W) | Wave 4 (`0020` ref) | Paired `0023` (`b006`) | `0024` (this recipe) |
| --- | ---: | ---: | ---: |
| Decode, solo DFlash2 (`code / chat / edit / json / long`)² | 626.5 / 271.5 / 942.7 / 397.9 / 366.4 | 518.7 / 313.0 / 907.3 / 321.8 / 344.6 | **518.7 / 313.0 / 907.3 / 321.8 / 350.7 tok/s** |
| Decode, solo plain `C=1` (`code / chat / edit / json / long`)² | 191.7 / 192.6 / 191.7 / 191.9 / 178.4 | 191.4 / 191.1 / 190.9 / 197.2 / 178.2 | **191.2 / 190.8 / 190.5 / 197.2 / 178.2 tok/s** |
| Decode, concurrent plain `C=8` (`agg_dec` / `agg_wall`) | 682.9 / 553.9 | 708.8 / 562.1 | **699.1 / 565.0 tok/s** (`+2.4%` vs Wave 4) |
| Decode, concurrent plain `C=32` (`agg_dec` / `agg_wall`) | 1,155.3 / 852.1 | 1,183.4 / 838.0 | **1,169.8 / 839.0 tok/s** (`+1.3%` vs Wave 4) |
| Decode, concurrent plain `C=63` (`agg_dec` / `agg_wall`) | 1,380.7 / – | 1,476.6 / 993.6 | **1,453.5 / 981.6 tok/s** (`+5.3%` vs Wave 4) |

² Reconstructed solo prompt set (`5/5` SHA-identical between `0023` and `0024`, and `5/5` exact DFlash2 vs plain;
`edit` stopped at EOS at 323 tokens vs 510 tokens in the Wave 4 receipt). Versus paired `0023`, `0024` is within
`<= 1.56%` `agg_dec` across every concurrency level (`C=8 -1.37%`, `C=32 -1.15%`, `C=63 -1.56%`).

> **Safe tuning note (from rc3o undervolt/MCLK sweep):** `-80 mV` VDDGFX offset with `1340 MHz` MCLK is the maximum
> verified exact setting on our card. Pushing MCLK to **`1385 MHz`** caused **silent greedy SHA-256 corruption with
> 0 `dmesg` GPU faults**. Always verify greedy token SHA-256 parity against stock when overclocking GDDR6 memory.

## Gates

Every gate below ran on the clean `r9700/setup.sh` build of engine tree `a04755176f35371bf22c25f0299e3623fc6d7665`
(patches `0001–0024`, binary SHA-256 `b89aabe6f03fc2cdb50693687fd4a2b8cda5ac8ccbf752f8e03c7eb38679eee1`,
`libtfgrammar.so` SHA-256 `842fb7f41ac3676063e705be75dd958aba550e7714bc55a81943e65f3b38b97f`, recorded in
[`receipts/r9700x1/bench-receipt.json`](receipts/r9700x1/bench-receipt.json)):

- **Exact FP32 GDN state:** full FP32 recurrent state preserved across all decode, prefill, and concurrent kernels.
- **KL against BF16 (16,384 rows, full vocabulary):** `mean_kl = 0.019074` (`top-1 96.20%`) on `4.36bpw-v3`;
  `mean_kl = 0.028144` (`top-1 95.44%`) on `EXL3-INT8` (all finite; carried from the Wave 4 receipt, not re-run).
- **Token hash gate (`gates/hashes.json`):** **12/12 PASS** with DFlash2 and **12/12 PASS** plain, with identical full
  SHA-256 digests (`df2 == plain`; refreshed for `0024`'s unified `out_proj` `SK=8` and `min_rows=1` prefill tail).
- **Served conformance (`gates/conformance.json`):** `p1` (`--context 131072`) **6/6 PASS** (`drafted` 10/10,
  `repeat` 10/10, `refusals` 3/3, `cancel` 4/4, `resumed` 6/6, `evict` 3/3 with `cached 6272 -> 0` after 24 fill prompts
  at `--prompt-cache-gib 4`); `p8` (`--context 16384 --parallel 8`) `concurrent == solo` **76/76 PASS** (up from 18/76
  before `0024`).
- **Cross-concurrency & draft parity:** bit-exact greedy SHA-256 parity across `C=1, 32, 48` on `4.36bpw-v3` (`32/32`)
  and `C=1, 8, 32, 63` on `EXL3-INT8` (`8/8`, `32/32`, up from `3/8` at `C=8` before `0024`), plus `C=1..8` drafted &
  plain and `drafts-on == drafts-off` exact SHA-256 parity on both checkpoints.
- **Vision prompt-cache parity (`--vision --vision-image-share fixed`):** **9/9 PASS** on both `4.36bpw-v3` and
  `EXL3-INT8` (cache-on vs cache-off identical greedy SHA-256), including `delta < 16` resume (`ptok=1097, cached=1088,
  delta=9`, `encoded 0/1 images, skipped 1 cached, from=1088`), repeat `1→2` (`from=1984`, `encoded 1/2`), multi-turn
  `1→2` image append (`ptok=2115, cached=1088`, `encoded 1/2 images, 990 tokens, skipped 1 cached, from=1088`), and
  image swap (`cached=0`).
- **Build, contracts & scratch spills:** `git am` of `0001–0024` reproduces `patched_tree` `a04755176f35` with `0`
  rejects and `0` warnings on patches `0022–0024` (1 pre-existing EOF blank-line warning in `0003`); `zig fmt --check`
  PASS; `zig build test-kernel-contract -Dhip=true -Dhip-arch=gfx1201` PASS; host tests (`zig build test` +
  `zig build test-kv-pool`) PASS; ELF scan shows **`0 B` private scratch and `0` VGPR spills** across all 589
  EXL3/FlashNext kernels (`1,346` total) and `14/14` exact `(VGPR, SGPR, LDS)` contract matches with `0` spills on the
  modified `tf_exl3_m24_*_pr_*` kernels.
- **GPU faults:** `0` new `amdgpu` / `kfd` / reset / fault lines in kernel logs across all runs.

## Features

- **DFlash2 drafts** (`--drafter DIR`, the default) and **MTP drafts** (`--mtp-drafts N`), both exact: drafts only
  change speed, never tokens.
- **Images** (`--vision`) through the checkpoint's vision tower. Single-rank vision chats participate in the prompt
  cache (with exact `{at, tokens, gh, gw, hash}` verification and cached-prefix images skipped during encoding). Pass
  `--vision-image-share fixed` for multi-turn image threads so adding a later image keeps earlier images' token budgets
  and cached prefixes stable.
- **Long context:** 409,600 tokens on one card (the `long` arm), with the attention caches past the card's window in
  files on an SSD (`kv=nvme`) behind a host-memory cache sized at 40% of the available RAM.
- **Prompt cache** (`--prompt-cache-gib N`), with spill to an SSD (`--prompt-cache-disk DIR`). For `512K` vision
  serving on a 32 GiB RAM host, pair `--vision-image-share fixed` with `--prompt-cache-gib 15` and `kv_host_mib=1536`
  (inside `--policy ...,kv=nvme,kv_host_mib=1536,kv_dir=...`) so the host LRU and prompt cache share RAM cleanly.
- **Off-GPU tables:** the per-layer embeddings and the 41 GB n-gram table stay in host memory, so the weights on the
  card fit in 32 GB with room for the caches.

## Known limits

- **Raw completions are not prompt-cached:** a repeated `/v1/completions` prompt is never kept, so it never resumes
  (`cached_tokens` stays 0); chat requests are kept and resume. The kit's `cache_parity` gate and soak probe fail on this.
- **Drafting under load:** several requests in flight draft together in one batch, but from about four streams up the
  server prices drafting against plain decode and mostly runs plain (the concurrency rows are plain).
- **Long prompts:** a 400K-token prompt takes 57 s warm (63 s cold) to its first token. At `--parallel 2`, a decode stream beside a
  400K prefill ran at about 59.5 tok/s (measured before patch 0012).
- **Host memory:** the n-gram table is memory-mapped (41 GB, more than the 32 GB test host's RAM); only the rows a
  prompt touches are read, so prompts slow down on a cold page cache while those rows come from disk.
- **`kv_dir` disk:** the `long` arm writes its attention caches to `kv/` (7.6 GiB for a 400K prompt). Put it on an SSD
  or NVMe drive, never on tmpfs, which would hold the caches in RAM instead.
- **One card:** the drafter runs on one rank; `--tp` above 1 refuses `--drafter`.
- **Other cards:** measured only on the R9700 (gfx1201). The kernels target RDNA 4; other GPUs are untested.

## Manual build and run

If you prefer running each step by hand instead of `./run.sh start`, every command below runs from this folder (`r9700/`):

```sh
./fetch.sh ~/models                  # checkpoint + DFlash2 drafter at their pins, every file by sha256 (~64 GB)
./setup.sh ~/src/tensorfold          # TensorFold at the pin + patches/hip, tree checked, build, then libtfgrammar
```

`fetch.sh` prints a licence warning before it fetches the drafter, and links it here as `drafter/`.
`fetch.sh ~/models --no-drafter` skips it; then serve with `--mtp-drafts 3` instead of the drafter flags.

Serve (the default, DFlash2):

```sh
~/src/tensorfold/zig-out/native-hip/bin/tensorfold-native serve ~/models/Qwen4-35B-A3B-EXL3-4.36bpw-v3 \
  --name qwen4-35b-a3b --host 127.0.0.1 --port 8080 --context 131072 --parallel 1 --no-update-check \
  --policy exl3_int8=on,hc_i8=on,head_screen=on --vision --prompt-cache-gib 4 \
  --drafter ~/models/Qwen4-35B-A3B-Dflash2 --drafter-bits 4
```

Or through the recipe kit, from this folder: `recipe serve default ~/src/tensorfold ~/models/Qwen4-35B-A3B-EXL3-4.36bpw-v3`
(`recipe serve mtp ...` for MTP drafts, `recipe serve long ...` for the 409,600-token window).

Other shapes (same command, these flags changed):

| Shape | Flags |
| --- | --- |
| MTP drafts, no drafter | drop `--drafter`, `--drafter-bits`; add `--mtp-drafts 3` |
| 16 streams | `--context 8192 --parallel 16` |
| 409,600-token window (`long` arm) | `--context 409600 --policy exl3_int8=on,hc_i8=on,head_screen=on,kv=nvme,kv_dir=kv` |

The server speaks the OpenAI API (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`).

## Files

| File | What |
| --- | --- |
| `run.sh` | single-command CLI: `start`, `stop`, `status`, `logs`, `check` (Ubuntu/HIP preflight, fetch, build, daemonize) |
| `recipe.toml` | the recipe kit's manifest: pins, build, the default profile, the `mtp` and `long` arms, gates, soak |
| `pins.json` | the same pins with every model file's size and sha256, read by the scripts |
| `fetch.sh MODELS_DIR [--no-drafter]` | fetch and verify the checkpoint and the drafter; resumable, `HF_TOKEN` honoured |
| `setup.sh ENGINE_DIR` | clone or reuse TensorFold, check out the pin, apply the series, check the tree, build |
| `patches/hip/` | the engine changes as a `git format-patch` series against the pinned commit |
| `patches/optional/` | opt-in engine changes on top of the series, not in the tree check (0025: direction projection) |
| `config/weights.sha256` | the checkpoint's sha256 list for the kit |
| `gates/` | the kit's token hashes and conformance checks for the default profile |
| `receipts/r9700x1/bench-receipt.json` | full recorded benchmark and gate receipt for the shipped tree (`a04755176f35`) |
| `tools/verify_pins.py` | size and sha256 check of a directory against `pins.json` |

## The patch series

Each patch applies with `git am` in order onto `c05d9ff3b8`; the series ends at tree `a04755176f35`, which
`setup.sh` checks (`0001–0023` end at `b0066958e543`; Wave 4 `0001–0020` end at `34fd73e4e787`). Each patch is squashed from the R9700 integration history and lists its commits.

| Patch | What |
| --- | --- |
| 0001 | Load and serve the Qwen4-35B-A3B EXL3 checkpoint on HIP: routed trellis linears over expert stacks |
| 0002 | Prompt path: WMMA EXL3 prefill, chunked WY GDN, fused hyper-connections, QSA attention, off-GPU PLE |
| 0003 | Decode: low-M kernels, tiered KV to 450K, MTP head drafts, the DFlash2 drafter |
| 0004 | Prefill merged with decode into one build; measured kernel-contract records |
| 0005 | Fused one-row MoE, GDN and router; 2-bit head screen; batch-invariant out_proj |
| 0006 | Fused mm16 + GDN conv, mm16 weight-load ring, verify-path hyper-connection, router and head screen |
| 0007 | 16-row verify windows, GQA-grouped DFlash2 attention, one-launch M=1 hyper-connection, multi-row MoE verify |
| 0008 | Tiered KV prefill kept off the fused QSA path; the `--parallel` refusal names its limiting resource |
| 0009 | One-stream DFlash2 verify fusion; multi-row hyper-connection, MoE and GDN kernels |
| 0010 | One-stream hybrid of prompt copies and DFlash2 drafts |
| 0011 | `kv=nvme` prefill staged into flat K/V, prompt fill sharing decode rounds, host-cache sizing |
| 0012 | Distinct-prompt concurrency: multi-stream QSA decode and PLE conv batched into a few launches a layer |
| 0013 | rc3i: WMMA prefill GEMMs, fused decode launches, fewer GEMV bytes, batched multi-stream drafting, sparse-attention prefill |
| 0014 | rc3j: exact batch-invariant head screen, fixed-point MoE combine, packed hyper-connection weights, planar prefill HC |
| 0015 | rc3k: startup VRAM trim (timing pool, prompt arena) and the fast head screen kept for the drafter's head only |
| 0016 | rc3l: exact MoE down-projection sums (no clamping) and an exact top-k screen for sampled decode |
| 0017 | rc3l-T: int32 MoE atomics with an exact overflow replay, and a faster exact head screen |
| 0018 | rc3m: wide W4A8 dense prefill GEMMs, an exact FP16 GEMM for the QSA input projection, prefill hyper-connections planar end to end, and Q norm + RoPE fused into sparse attention |
| 0019 | rc3o: unified decode/prefill, VMM paged KV (`kv_pages`), gfx12 WMMA DFlash2 drafter + fused HC, `EXL3-INT8` (`mul24`) `i8a8` WMMA grouped decode / fused GDN+gnorm / mixed-K MoE / HC prefill, WMMA 4-bit head screen, and device-side `json-schema` argmax |
| 0020 | Wave 2–4: persistent MoE `gudn` (wave-0 ballot scan), 64-CU HC M=1 & N-block packing, 3-deep `m24` prefetch, fused GDN anchor, WMMA INT8 `ple.kv` + `aux_stream` overlap, bit-exact HC-write & wide K=6 prefill, `-2.22 GiB` lazy `StreamBuf`/anchor unlocking `C=63`/`C=48`, pre-rotated `M=17..64` `mul24` i8/f16 with bank-conflict-free LDS staging, single-pass `M<=64` `head_screen`, 1-pass 68-WG router, `RouterSelectSm<18>` bitmask, `sparse_vreg1_gate` float2 layout, and synced `gfx1201` kernel contracts (`0 B` spills) |
| 0021 | Count an image chunk's prompt scratch under `--vision`: multi-chunk vision prompts no longer fail with `OutOfDeviceMemory` (#18); extracts `Engine.scratchAt` into `scratch.zig` and reuses dry-run caches across passes |
| 0022 | Wave 5–10 lossless decode & serving optimizations (squashed from `03f928d..7915a2d`, preserving `0021`'s `scratch.zig`): precomputed `head_screen` `rot_stats`, conservative FP16-RU upper bounds, block-major `y_f32`, lower-LDS `w12_m64` (3 WGs/CU) & `refine_m64`, `w12_m32` 256T, LDS-deduplicated `argmax`, single-pass `M<=64` list rescoring; 64-WG fused HC+router with zero-atomic SWAR grouping and fused shared-expert `tile=16` gate; 512T GDN `plan1_128_b1` with zero-LDS DPP reduction and optional 0-ULP fused `gnorm_rot_q128`/`gnorm_rot_f16` epilogues; `gudn_i8_k8` 4 WGs/CU & wave-0 ballot scan; 64-row XOR-swizzled `mul24` INT8 prefill epilogues; `MemAvailable`-aware PLE trigram prefetch, async warm-up, and resident `ple_late` overlap; slot-agnostic & power-of-two bucketed anchored decode graphs with larger graph caches (256/64); raw KV page mapping (`devMapRaw`); `draw.zig` `max_screen_rows` 32→64; stack buffers in `sampling.zig`; and synced `gfx1201` kernel contracts |
| 0023 | Single-rank vision prompt cache and skip cached-image encode: widens prompt-cache restore/keep guards to single-rank image-bearing chats with exact `{at, tokens, gh, gw, hash}` verification via `st.image_query` / `st.keepBornImages`, adds content-free vision-miss diagnostics, skips `vision.Request` feature allocation/encoding for images strictly inside the cached prefix (`initCancelableFrom`, preserving M-RoPE layout and mid-image cuts), and guards `MediaView.inject` when `m.features == 0` |
| 0024 | Restore batch invariance and prefill-tail parity (13 files, `+60/-52`): unifies EXL3 `mm16`/`mm_rows`/`mm16_gnorm` split-K in `splitKFor` (`SK=1` for `total_nb >= 128`, `SK=8` for `total_nb <= 16` with `K >= 4096`, wired into `denseFromPrF16`, `projectMany`, `denseGnormOutM1/M16`, `projectGroupGdnAnchor`); routes `M=1` EXL3 MoE without pre-routing (`hc_i8=off`) through `moeWmmaGuDn`; restores fixed `parts = 16` in `qsa_batch.zig`; excludes `mul24` from `decode_m5` `linearConvPlan1`'s BF16 `gnorm_out` branch at `C=4..8`; splits `exl3_mul24_pr.hpp` `M=17..64` accumulators into even/odd 16-column steps (`ge`/`go`, `acc`/`acc_o`) matching `M<=16` `kWK=2` (relaxing `mm16_f16_pr` `m64` launch bounds and syncing 14 `gfx1201` kernel contract records, `0 B` spills); and lowers `prefill_wmma_min_rows`, `w4a8_min_rows`, `grouped_min_rows`, and `mul24` prefill min-rows from 16 to 1 for `delta < 16` prompt-cache resume parity |

### Optional: 0025, a per-layer direction projected out of the residual

`patches/optional/0025-flashnext-hip-direction-projection.patch` applies on top of the pinned series, 0001-0024 (checked
on 0001-0021 and 0001-0022 as well; `git -C ENGINE_DIR am` it after `setup.sh`, then rebuild; the tree check covers the pinned series
only). With `TF_FLASHNEXT_REFUSAL_PROJECT=<file>` set at
`serve`, after each layer's residual write it takes out that layer's direction from every hyper-connection stream:
`h -= s_l (h . v_l) v_l`. This is a llama.cpp control vector applied in "project" mode, as Strata's `--cvec-mode project`
does. `tools/refusal_project.py` (in the patch) turns a GGUF control vector (`direction.<layer>` tensors) into the file.
Unset, nothing is loaded and the forward is the same as the pinned series: on rc3o the copy / edit / code / chat prompts give the same
tokens (md5) and the same speed with and without the patch.

On one R9700 with a per-layer refusal direction (layers 1-39), refusals on JailbreakBench-style prompts went from 74 of 82
to 20 of 82, with 0 of 64 refused on harmless prompts (rc3o, thinking off; 4 of 82 with thinking, measured on rc3m).
Short follow-up turns after a cached prefix give the same replies with `--prompt-cache-gib 4` and `0`. These figures come
from a separate client and prompt set (one OpenAI-API client, its own prompts), not from the engine bench behind the
table above, so they compare only with each other. On rc3o, decode with the file against the same build without it:
code 315 against 328 tok/s, chat 191 against 199, file copy 868 against 903 (about 4 % slower). On rc3m, prefill 8K
10.1K against 10.5-10.8K tok/s, MC accuracy 53.4 % and HumanEval 150 / 164 on that client.

## Credits

- [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0): the engine these patches build on, its
  Flash Next family, HIP runtime, server and EXL3 kernels.
- [turboderp/exllamav3](https://github.com/turboderp-org/exllamav3): the EXL3 format and quantizer the checkpoint was
  made with; the trellis decode follows its definitions.
- [kusuriya-labs/shelf](https://github.com/kusuriya-labs/shelf): the `EXL3-INT8` (`mul24 0x00DCD12D`) format and 4.0 bpw
  quant supported natively by this release binary.
- [powderluv/plasm](https://github.com/powderluv/plasm): RDNA 4 `i8a8` WMMA algorithm inspiration for the `EXL3-INT8`
  kernels (ideas only; clean-room implementation).
- [RadixArk](https://huggingface.co/RadixArk): the DFlash2 drafter for Qwen4-35B-A3B
  ([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)), which the default serve
  drafts with. It is fetched from its own repository at the pinned revision and not redistributed here.
- [Qwen](https://huggingface.co/Qwen): Qwen4-35B-A3B (Apache-2.0), including its MTP head and vision tower.

Drafting credits (rc3h): the lone-stream hybrid of prompt copies and DFlash2 drafts adopts ideas from spizzerp's
qwen4-35b-a3b-r9700-radiance (Apache-2.0): a copy takes the whole 16-row verify window, and only when its first token
is the drafter's own (patch 6, --draft-hybrid-agree). The adaptive draft depth follows the rule davetha measured with
radiance's adaptive window (davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2, Apache-2.0), and radiance is by
StillDeadcode (Apache-2.0). Ideas only; no code was copied.

## Licences

- **This repository** (scripts, tools, docs): MIT, see [LICENSE](../LICENSE).
- **Engine patches** (`patches/`): changes to TensorFold, under TensorFold's licence terms (Apache-2.0).
- **Checkpoint:** Apache-2.0, as stated by its repository (`LICENSE`, pinned in `pins.json`).
- **Drafter:** `RadixArk/Qwen4-35B-A3B-Dflash2` is **unlicensed**: its repository declares no licence at the pinned
  revision. Without one there is no stated grant to use or redistribute it; check with its authors first. The default
  serve uses it, so `fetch.sh` warns before it fetches it, and `--no-drafter` with `--mtp-drafts 3` serves without it.
