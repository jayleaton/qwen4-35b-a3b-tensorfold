# Qwen4 35B-A3B (EXL3) on an AMD Radeon AI PRO R9700

TensorFold serving [jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3)
(EXL3, 4.36 bits per weight) on one AMD Radeon AI PRO R9700 (32 GB, RDNA 4, `gfx1201`) through HIP. The default serve
drafts with the DFlash2 drafter: **404.4 tok/s on code and 614.5 tok/s on edits, one stream (median of 3 runs), every
reply token-identical to plain decode**. The engine is public upstream TensorFold at a pinned commit plus the eighteen
patches in `patches/hip` (release rc3m). Its OpenAI-compatible server runs standalone.

## Quick Start (3 lines)

```bash
git clone https://github.com/jayleaton/qwen4-35b-a3b-tensorfold.git && cd qwen4-35b-a3b-tensorfold/r9700
./run.sh start   # checks Ubuntu/HIP setup, downloads weights (~64 GB) & builds engine on first run, starts server
./run.sh stop    # stops the server cleanly and frees GPU VRAM
```

- **No unlicensed drafter:** `./run.sh start --no-drafter` uses the checkpoint's built-in `--mtp-drafts 3` head instead
  (220.7 code / 399.1 edit tok/s; see [Licences](#licences)).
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
| `default` | 131,072 | 1 | DFlash2 (`--drafter-bits 4`) | Default. Fastest single-stream decode (335.7 code / 520.9 edit tok/s). |
| `mtp` (or `--no-drafter`) | 131,072 | 1 | `--mtp-drafts 3` | Uses checkpoint's own Apache-2.0 MTP head; skips unlicensed drafter download. |
| `long` | 409,600 | 1 | DFlash2 (or MTP with `--no-drafter`) | Spills KV past VRAM to `--kv-dir` (SSD/NVMe; `kv=nvme`). |
| `x16` | 8,192 | 16 | Plain | High-throughput batched serving (620.0 distinct / 921.6 same prompt tok/s). |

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
| Engine | [TensorFold](https://github.com/ashhart/TensorFold) `c05d9ff3b8` (upstream main, 2026-12-04) + `patches/hip` 0001-0018 (rc3m) |
| Default serve | DFlash2 drafter, `--policy exl3_int8=on,hc_i8=on,head_screen=on --context 131072 --parallel 1 --prompt-cache-gib 4 --vision` |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` @ `cb9d9b218715` (0.79 GB). **Unlicensed: its repository declares no licence** ([Licences](#licences)) |
| No-download option | `--mtp-drafts 3`: the checkpoint's own MTP head, no drafter (227.6 code / 459.5 edit tok/s, median of 3) |
| Long window | `long` arm: 409,600 tokens, attention caches past the card's window on an SSD (`kv=nvme`) |
| Measured on | one Radeon AI PRO R9700, stock clocks, 0 mV offset, 300 W board power, 32 GB of host RAM, ROCm with HIP 7.17, Linux x86_64 |
| Gates | KL 0.0191 / top-1 96.20% against HF BF16; drafted == plain; x1 == x16; run-to-run and chunk identical; 0 GPU faults |

## Speed

Engine bench against the server directly, one R9700 at stock settings (0 mV offset, 300 W), greedy, the default serve
unless the row says otherwise. rc3h is the previous release (patches 0001-0012), rc3m is this one (0001-0018), both on
the same card. The DFlash2, MTP and plain one-stream rows give rc3m's median of three runs of the spec bench, with the
range (min-max) in brackets: DFlash2's accepted drafts vary a few percent from run to run on this prompt set, so one
run is not a fair headline. Every other row, and the rc3h column except its `long` row, is one run of a bench batch
that measured rc3h and rc3m side by side.

| Cell | rc3h | rc3m (this recipe) |
| --- | ---: | ---: |
| Decode, code, one stream, DFlash2 (default) | 338.0 tok/s | **404.4 tok/s** (402.5-405.1) |
| Decode, edit, one stream, DFlash2 (default) | 523.6 tok/s | **614.5 tok/s** (612.2-615.2) |
| Decode, chat / json / long, one stream, DFlash2 | 187.8 / 228.2 / 206.5 | **205.0 / 251.7 / 243.8** tok/s (202.4-205.2 / 249.2-251.7 / 240.0-246.1) |
| Decode, code / edit, one stream, `--mtp-drafts 3` | 221.9 / 400.9 | **227.6 / 459.5** tok/s (226.0-227.8 / 457.0-460.3) |
| Decode, chat / json / long, one stream, `--mtp-drafts 3` | 199.6 / 218.4 / 190.0 | **200.4 / 217.8 / 212.9** tok/s (198.5-200.9 / 215.3-217.8 / 211.7-214.6) |
| Decode, one stream, plain (no drafts), code | 144.2 tok/s | **146.2 tok/s** (144.6-146.3) |
| Decode, 16 streams at once, total, plain (same prompt) | 874 tok/s | **1,008 tok/s** |
| Decode, 1 / 2 / 4 / 8 / 16 distinct prompts at once, total, plain, greedy | 139 / 205 / 333 / 460 / 550 | 140 / 202 / 331 / **495** / **623** tok/s |
| Decode, 1 / 2 / 4 / 8 / 16 distinct prompts at once, total, plain, T=1 top-k 20 | 136 / 199 / 324 / 466 / 562 | 137 / 202 / 320 / **477** / **628** tok/s |
| Prefill, 8K / 32K-token prompt | 11.10K / 10.40K tok/s | **12.97K / 12.71K tok/s** |
| `long` arm, 400K-token prompt (`kv=nvme`) | prefill 5,433 tok/s (74 s), decode 189.8 | prefill **6,396** tok/s (63 s), decode **253.6** tok/s |

Concurrency rows are wall-clock totals (first request sent to last token) at a 16K context, each run twice: the table
gives the first run, and the second agreed within 4.5% (rc3m distinct greedy at two prompts: 202 and 207). rc3h's
`long` row comes from its own release batch; rc3m's ran in the side-by-side batch. At 8 and 16 distinct prompts some
of rc3h's replies differ from the same prompt served alone (its head screen was approximate there); rc3m's never do.

The 400K row ran with 19.5 GiB of host memory in use at peak (resident set) and wrote 7.6 GiB to the `kv_dir` disk.

Thirty-two streams at a 4K context, plain: 1,057 tok/s total on one prompt and 763 tok/s on 32 distinct prompts
(rc3m, same batch).

Drafted, distinct prompts at once, total, greedy (rc3m, same batch; 2-16 at a 16K context, 32 at 4K): DFlash2
340 / 335 / 499 / 631 / 765 tok/s at 2 / 4 / 8 / 16 / 32 (the second run agreed within 8%), and `--mtp-drafts 3`
218 / 322 / 432 / 503 / 632 / 765 tok/s at 1 / 2 / 4 / 8 / 16 / 32 (one run). Past a few streams the drafts add
little over plain, because the batch already fills the card. Every reply equals the same prompt served alone.

Undervolt and clock results, if any, come later and are labelled separately: every number in this folder is stock.

## Gates

Every rc3m number above comes from a build of this series (engine tree `5317739a287b`) that passed these, on the v3
checkpoint:

- **KL against BF16:** teacher-forced over 8 x 2,048 rows against Hugging Face transformers' BF16 logits (full
  vocabulary): KL 0.01907 mean, top-1 96.20% (rc3h: 0.02055, 95.91%).
- **Drafted == plain:** greedy replies with DFlash2 and with MTP drafts equal `--no-drafts` token for token, alone
  (6/6), 16 at once (16/16), and on rejection-heavy prompts (3/3), and the spec bench's fifteen cells are identical
  across two runs, in each of four spec bench runs.
- **Batch invariance:** each of 16 prompts served alone equals the same prompt served among 16 (0/16 differ), plain and
  drafted; prompt 498 gives the same reply alone and among 16, plain and drafted (drafted twice).
- **Run to run, chunking:** two runs, and 8192- against 1024-row prompt chunks, give identical logits (0/1024 rows).
- **Concurrency sweeps:** every reply at 1 to 32 streams, greedy and T=1, equals the same prompt served alone.
- **Build limits:** the kernel resource checks fail on the same set as rc3h's build, with no new register spills.
- **GPU faults:** none in the kernel log over any of rc3m's bench runs.

- **Sampling screen:** T=1 decode with the head screen on equals the full head (screen off) at 1, 2, 4 and 8 streams
  (15/15 replies identical).
- **Recipe kit gates** (`recipe gate default`, kit `f26827fba`): conformance, hashes 12/12, nondeterminism (16/16),
  canary 3/3, MMLU 154/200 (0.770, bar 0.7), grounded 17/17 with 0/13 fabricated, tools 8/8. `cache_parity` needs a
  second server started with `--prompt-cache-gib 0` (`--fresh-url`) and fails without one, as on rc3h; `long_context`
  is skipped without `--long-context`. A 19-minute soak served 877 requests with 0 failures and constant probe hashes.
- **Token hashes:** rc3m's replies differ from the v3/rc3h table, so `gates/hashes.json` holds rc3m's recorded hashes
  (same prompts and seeds).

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
- **Long prompts:** a 400K-token prompt takes 63 s to its first token. At `--parallel 2`, a decode stream beside a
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
| `config/weights.sha256` | the checkpoint's sha256 list for the kit |
| `gates/` | the kit's token hashes and conformance checks for the default profile |
| `tools/verify_pins.py` | size and sha256 check of a directory against `pins.json` |

## The patch series

Each patch applies with `git am` in order onto `c05d9ff3b8`; the series ends at tree `5317739a287b`, which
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

## Credits

- [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0): the engine these patches build on, its
  Flash Next family, HIP runtime, server and EXL3 kernels.
- [turboderp/exllamav3](https://github.com/turboderp-org/exllamav3): the EXL3 format and quantizer the checkpoint was
  made with; the trellis decode follows its definitions.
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
