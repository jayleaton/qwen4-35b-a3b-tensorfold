# Qwen4 35B-A3B (EXL3) on an AMD Radeon AI PRO R9700

TensorFold serving [jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3)
(EXL3, 4.36 bits per weight) on one AMD Radeon AI PRO R9700 (32 GB, RDNA 4, `gfx1201`) through HIP. The default serve
drafts with the DFlash2 drafter: **434.0 tok/s on code and 690.1 tok/s on edits, one stream (median of 3, stock), every
reply token-identical to plain decode**. The engine is public upstream TensorFold at a pinned commit plus the nineteen
patches in `patches/hip` (release rc3o), and the same binary also natively serves `EXL3-INT8` (`mul24`) checkpoints
(**484.3** stock → **505.45–507.46 tok/s** tuned DFlash2 code). Its OpenAI-compatible server runs standalone.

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
| `default` | 131,072 | 1 | DFlash2 (`--drafter-bits 4`) | Default. Fastest single-stream decode (434.0 code / 690.1 edit tok/s). |
| `mtp` (or `--no-drafter`) | 131,072 | 1 | `--mtp-drafts 3` | Uses checkpoint's own Apache-2.0 MTP head (235.0 code / 487.6 edit tok/s); skips unlicensed drafter download. |
| `long` | 409,600 | 1 | DFlash2 (or MTP with `--no-drafter`) | Spills KV past VRAM to `--kv-dir` (SSD/NVMe; `kv=nvme`). |
| `x16` | 8,192 | 16 | Plain | High-throughput batched serving (681.9 distinct / 1,004–1,039 same prompt tok/s). |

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
| Engine | [TensorFold](https://github.com/ashhart/TensorFold) `c05d9ff3b8` (upstream main, 2026-12-04) + `patches/hip` 0001-0019 (rc3o, tree `3e915a0a09b2`) |
| Default serve | DFlash2 drafter, `--policy exl3_int8=on,hc_i8=on,head_screen=on --context 131072 --parallel 1 --prompt-cache-gib 4 --vision` |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` @ `cb9d9b218715` (0.79 GB). **Unlicensed: its repository declares no licence** ([Licences](#licences)) |
| No-download option | `--mtp-drafts 3`: the checkpoint's own MTP head, no drafter (235.0 code / 487.6 edit tok/s, median of 3) |
| Long window | `long` arm: 409,600 tokens, attention caches past the card's window on an SSD (`kv=nvme`) |
| Measured on | one Radeon AI PRO R9700, stock clocks, 0 mV offset, 300 W board power, 32 GB of host RAM, ROCm with HIP 7.17, Linux x86_64 |
| Gates | KL 0.0191 / top-1 96.20% against HF BF16; drafted == plain; x1 == x16; run-to-run and chunk identical; 0 GPU faults |

## Speed

Engine bench against the server directly, one R9700 at stock settings (0 mV offset, 300 W, 1259 MHz MCLK), greedy, the
default serve unless the row says otherwise. `rc3m` is the previous release (patches 0001-0018), `rc3o` is this one
(0001-0019, tree `3e915a0a09b2`), both on the same card. The DFlash2, MTP and plain one-stream rows give the median of
three runs of the spec bench, with the range (min-max) in brackets; full recorded measurements live in
[`receipts/r9700x1/bench-receipt.json`](receipts/r9700x1/bench-receipt.json).

| Cell | rc3m | rc3o (this recipe) |
| --- | ---: | ---: |
| Decode, code, one stream, DFlash2 (default) | 404.4 tok/s | **434.0 tok/s** (433.7-434.8) |
| Decode, edit, one stream, DFlash2 (default) | 614.5 tok/s | **690.1 tok/s** (688.3-692.9) |
| Decode, chat / json / long, one stream, DFlash2 | 205.0 / 251.7 / 243.8 | **219.3 / 273.4 / 272.3** tok/s (218.8-220.1 / 272.4-273.4 / 266.9-275.1) |
| Decode, code / edit, one stream, `--mtp-drafts 3` | 227.6 / 459.5 | **235.0 / 487.6** tok/s (234.7-235.0 / 486.6-488.5) |
| Decode, chat / json / long, one stream, `--mtp-drafts 3` | 200.4 / 217.8 / 212.9 | **206.6 / 223.5 / 222.2** tok/s (206.1-207.8 / 223.5-224.2 / 221.5-222.2) |
| Decode, one stream, plain (no drafts), code | 146.2 tok/s | **146.3 tok/s** (139.7-146.7) |
| Decode, 16 streams at once, total, plain (same prompt) | 1,008 tok/s | **1,022 tok/s** (1,004 code / 1,039 chat; steady 1,066 / 1,063) |
| Decode, 1 / 2 / 4 / 8 / 16 distinct prompts at once, total, plain, greedy | 140 / 202 / 331 / 495 / 623 | **146 / 223 / 355 / 513 / 682** tok/s |
| Decode, 1 / 2 / 4 / 8 / 16 distinct prompts at once, total, plain, T=1 top-k 20 | 137 / 202 / 320 / 477 / 628 | **142 / 225 / 346 / 495 / 692** tok/s |
| Prefill, 8K / 32K-token prompt (2-rep mean) | 12.97K / 12.71K tok/s | **13.68K / 13.44K tok/s** |
| Prefill, 23.5K-token prompt (3-rep median) | 12.47K tok/s | **13.61K tok/s** |
| `long` arm, 400K-token prompt (`kv=nvme`) | prefill 6,396 tok/s (63 s), decode 253.6 | prefill **7,036** tok/s (57 s, warm; 6,395 cold), decode **285.6-289.2** tok/s |

Concurrency rows are wall-clock totals (first request sent to last token) at a 16K context, with `--alone` exactness
verified at every level (0/16 differ).

The 400K row ran with 23.5 GiB peak host RSS, wrote 7.6 GiB to the `kv_dir` NVMe directory, and produced 128/128 token
IDs identical to rc3m.

Thirty-two streams at a 4K context, plain (rc3o): **1,203** code / **1,253** chat tok/s total on one prompt (steady
1,298 / 1,290), **923 tok/s** on 32 distinct prompts greedy (steady 1,058), and **862 tok/s** at T=1 top-k 20 (vs rc3m
1,057 same / 763 distinct; 32/32 `alone` equal).

Drafted, distinct prompts at once, total, greedy (rc3o, 16K context): DFlash2 **372.6 / 439.7 / 511.2 / 686.6 tok/s**
at 2 / 4 / 8 / 16 (steady 428.6 / 462.9 / 610.2 / 752.9; T=1 top-k 20: 332.6 / 415.3 / 488.2 / 691.5; same-prompt code
greedy: 476.3 / 737.6 / 850.8 / 1,004.5). Every reply equals the same prompt served alone and serial plain.

### Optional Tuning & `EXL3-INT8-4bpw` Highlights

Every table above is measured at stock (`300 W / 0 mV / 1259 MHz MCLK`). The same rc3o release binary also natively
serves `EXL3-INT8` (`mul24 0x00DCD12D`) checkpoints using grouped `i8a8` WMMA kernels, and scales cleanly under verified
undervolt + MCLK tuning (all rows below verified 100% SHA-256 greedy exact vs stock, 0 `dmesg` faults):

| Checkpoint & Power/Clock Profile | DFlash2 code | DFlash2 edit | Plain M=1 | 23.5K prefill | Parity / Faults |
| --- | ---: | ---: | ---: | ---: | --- |
| `4.36bpw-v3` (KL `0.0191`) — stock (`300 W / 0 mV / 1259 MHz`) | **434.0** | **690.1** | **146.3** | **13.61K** | 100% exact, 0 faults |
| `4.36bpw-v3` (KL `0.0191`) — `300 W / -80 mV / 1340 MHz` | **457.8** | **727.5** | **154.3** | **14.48K** | 100% SHA-256 exact, 0 faults |
| `4.36bpw-v3` (KL `0.0191`) — `330 W / -80 mV / 1340 MHz` | **459.5** | **735.9** | **155.1** | **14.86K** | 100% SHA-256 exact, 0 faults |
| `EXL3-INT8-4bpw` (`kusuriya-labs`) — stock (`300 W / 0 mV / 1259 MHz`) | **484.3** | **729.6** | **167.7** | **12.45K** | 100% exact, 0 faults |
| `EXL3-INT8-4bpw` (`kusuriya-labs`) — `300 W / -80 mV / 1340 MHz` | **505.45** | **760.1** | **175.9** | **13.00K** | 100% SHA-256 exact, 0 faults |
| `EXL3-INT8-4bpw` (`kusuriya-labs`) — `330 W / -80 mV / 1340 MHz` | **507.46** | **770.4** | **176.6** | **13.41K** | 100% SHA-256 exact, 0 faults |

> **Safe tuning note:** `-80 mV` VDDGFX offset with `1340 MHz` MCLK is the maximum verified exact setting on our card.
> Pushing MCLK to **`1385 MHz`** caused **silent greedy SHA-256 corruption with 0 `dmesg` GPU faults** (observed on both
> `300 W / 0 mV` soak edit replies and `250 W / -80 mV` post-soak prefill). Always verify greedy token SHA-256 parity
> against stock when overclocking GDDR6 memory.

## Gates

Every rc3o number above comes from this series (engine tree `3e915a0a09b2`, recorded in
[`receipts/r9700x1/bench-receipt.json`](receipts/r9700x1/bench-receipt.json)) that passed these on the v3 checkpoint:

- **KL against BF16:** teacher-forced over 8 x 2,048 rows against Hugging Face transformers' BF16 logits (full
  vocabulary): KL 0.01907 mean, top-1 96.20% (identical to rc3m).
- **Drafted == plain:** greedy replies with DFlash2 and with MTP drafts equal `--no-drafts` token for token across all
  3 spec bench runs (15/15 cells EQ and run-to-run identical), 16/16 concurrent streams, and rejection-heavy prompts
  (3/3); all 16/16 greedy SHA-256 hashes match the stock baseline.
- **Batch invariance:** every reply at 1 to 32 streams, plain and DFlash2, greedy and T=1 top-k 20, equals the same
  prompt served alone (`0` unequal).
- **Build & hygiene:** `git am` of 0001-0019 reproduces `patched_tree` `3e915a0a09b2` with 0 warnings on patch 0019;
  `zig fmt --check` passes; `tools/pr_check.py` reports 0 errors and 0 new findings; Gate 5 `hip-kernel-contract-limits`
  reports 0 register spills, 0 scratch bytes on `gfx1201`, and 0 new failures vs rc3m.
- **GPU faults:** `0` new `amdgpu` faults in the kernel log across all rc3o and `EXL3-INT8-4bpw` bench and soak runs.
- **Long context & multimodal:** 400K NVMe KV spill (`kv=nvme`) produces 128/128 token-identical output to rc3m; vision
  (3/3 PNGs EOT exact) and `json-schema` masked argmax exactness pass.

## Features

- **DFlash2 drafts** (`--drafter DIR`, the default) and **MTP drafts** (`--mtp-drafts N`), both exact: drafts only
  change speed, never tokens.
- **Images** (`--vision`) through the checkpoint's vision tower.
- **Long context:** 409,600 tokens on one card (the `long` arm), with the attention caches past the card's window in
  files on an SSD (`kv=nvme`) behind a host-memory cache sized at 40% of the available RAM.
- **Prompt cache** (`--prompt-cache-gib N`), with spill to an SSD (`--prompt-cache-disk DIR`).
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
| `patches/optional/` | opt-in engine changes on top of the series, not in the tree check (0021: direction projection) |
| `config/weights.sha256` | the checkpoint's sha256 list for the kit |
| `gates/` | the kit's token hashes and conformance checks for the default profile |
| `receipts/r9700x1/bench-receipt.json` | full recorded benchmark and gate receipt for the shipped tree (`3e915a0a09b2`) |
| `tools/verify_pins.py` | size and sha256 check of a directory against `pins.json` |

## The patch series

Each patch applies with `git am` in order onto `c05d9ff3b8`; the series ends at tree `3e915a0a09b2`, which
`setup.sh` checks. Each patch is squashed from the R9700 integration history and lists its commits.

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

### Optional: 0021, a per-layer direction projected out of the residual

`patches/optional/0021-flashnext-hip-direction-projection.patch` applies on top of the pinned series, 0001-0020 (checked
on 0001-0019 as well; `git -C ENGINE_DIR am` it after `setup.sh`, then rebuild; the tree check covers the pinned series
only). With `TF_FLASHNEXT_REFUSAL_PROJECT=<file>` set at
`serve`, after each layer's residual write it takes out that layer's direction from every hyper-connection stream:
`h -= s_l (h . v_l) v_l`. This is a llama.cpp control vector applied in "project" mode, as Strata's `--cvec-mode project`
does. `tools/refusal_project.py` (in the patch) turns a GGUF control vector (`direction.<layer>` tensors) into the file.
Unset, nothing is loaded and the forward is the same as 0019: on rc3o the copy / edit / code / chat prompts give the same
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
