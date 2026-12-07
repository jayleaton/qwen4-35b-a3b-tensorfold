# Qwen4 35B-A3B (EXL3) on an AMD Radeon AI PRO R9700

TensorFold serving [jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3)
(EXL3, 4.36 bits per weight) on one AMD Radeon AI PRO R9700 (32 GB, RDNA 4, gfx1201) through HIP. The default serve
drafts with the DFlash2 drafter: **335.7 tok/s on code and 520.9 tok/s on edits, one stream, every reply
token-identical to plain decode**. The engine is public upstream TensorFold at a pinned commit plus the twelve patches
in `patches/hip`. Its OpenAI-compatible server runs standalone.

This is the R9700 folder of the Qwen4-35B-A3B TensorFold recipes (one folder per hardware).
[`recipe.toml`](recipe.toml) holds the whole recipe in one file (pins, build, serve, gates, hardware) for the
[recipe kit](https://github.com/jayleaton/tensorfold-recipe-kit), or for a person to follow by hand.

## Recipe card

| | |
| --- | --- |
| Model | Qwen4-35B-A3B, EXL3 4.36 bpw (v3), `jayleaton/Qwen4-35B-A3B-EXL3-4.36bpw-v3` @ `48f2070541a1` (Apache-2.0) |
| Engine | [TensorFold](https://github.com/ashhart/TensorFold) `c05d9ff3b8` (upstream main, 2026-12-04) + `patches/hip` 0001-0012 |
| Default serve | DFlash2 drafter, `--policy exl3_int8=on,hc_i8=on,head_screen=on --context 131072 --parallel 1 --prompt-cache-gib 4 --vision` |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` @ `cb9d9b218715` (0.79 GB). **Unlicensed: its repository declares no licence** ([Licences](#licences)) |
| No-download option | `--mtp-drafts 3`: the checkpoint's own MTP head, no drafter (220.7 code / 399.1 edit tok/s) |
| Long window | `long` arm: 409,600 tokens, attention caches past the card's window on an SSD (`kv=nvme`) |
| Measured on | one Radeon AI PRO R9700, stock clocks, 0 mV offset, 300 W board power, 32 GB of host RAM, ROCm with HIP 7.17, Linux x86_64 |
| Gates | KL 0.0206 / top-1 95.91% against HF BF16; drafted == plain; x1 == x16; run-to-run identical; `kv=nvme` == `kv=host`; 0 GPU faults |

## Speed

Engine bench against the server directly, one R9700, greedy, the default serve unless the row says otherwise.

| Cell | v3 (this recipe) |
| --- | ---: |
| Decode, code, one stream, DFlash2 (default) | **335.7 tok/s** |
| Decode, edit, one stream, DFlash2 (default) | **520.9 tok/s** |
| Decode, code / edit, one stream, `--mtp-drafts 3` | 220.7 / 399.1 tok/s |
| Decode, one stream, plain (no drafts) | 143.8 tok/s |
| Decode, 16 streams at once, total (same prompt) | 921.6 tok/s |
| Decode, 1 / 4 / 8 / 16 distinct prompts at once, total | 201.2 / 315.9 / 445.4 / 536.0 tok/s |
| Decode, 16 distinct prompts sent all at once, total (mean) | 620.0 tok/s |
| Prefill, 8K / 32K-token prompt | 11.10K / 10.38K tok/s |
| `long` arm, 400K-token prompt (`kv=nvme`) | prefill 5,433 tok/s (74 s to the first token), decode 189.8 tok/s |

The 400K row ran with 16.7 GiB of host memory in use (resident set) and wrote 8.3 GiB to the `kv_dir` disk.

## Gates

Every number above comes from a build of this series that passed these, on the v3 checkpoint:

- **KL against BF16:** teacher-forced over 8 x 2,048 rows against Hugging Face transformers' BF16 logits (full
  vocabulary): KL 0.02055 mean, top-1 95.91%.
- **Drafted == plain:** greedy replies with DFlash2 and with MTP drafts equal `--no-drafts` token for token, alone,
  16 at once, and on rejection-heavy prompts.
- **Batch invariance:** each of 16 prompts served alone equals the same prompt served among 16.
- **Run to run, chunking:** two runs, and 8192- against 1024-row prompt chunks, give identical logits.
- **`kv=nvme` == `kv=host`:** greedy replies with the caches on the SSD equal the caches in host memory, at 262K and
  400K-token prompts.
- **GPU faults:** none in the kernel log over the whole run.
- **Kit gates** (`recipe gate default`): token hashes 12/12, conformance (drafted, repeat, concurrent, refusals, cancel),
  nondeterminism, MMLU 157/200, grounded 17/17 with 0 fabricated, tools 8/8. `cache_parity` fails: see Known limits.
- **Soak** (`recipe soak default`, 22 minutes, 4 workers): 851 requests, 0 failed, probe hashes constant. The kit marks
  it unstable for the same cache-parity probe.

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
- **One stream drafts:** with more than one request in flight, decode runs plain (the 16-stream row).
- **Long prompts:** a 400K-token prompt takes 74 s to its first token. At `--parallel 2`, a decode stream beside a
  400K prefill ran at about 59.5 tok/s (measured before patch 0012).
- **Host memory:** the n-gram table is memory-mapped (41 GB, more than the 32 GB test host's RAM); only the rows a
  prompt touches are read, so prompts slow down on a cold page cache while those rows come from disk.
- **`kv_dir` disk:** the `long` arm writes its attention caches to `kv/` (8.3 GiB for a 400K prompt). Put it on an SSD
  or NVMe drive, never on tmpfs, which would hold the caches in RAM instead.
- **One card:** the drafter runs on one rank; `--tp` above 1 refuses `--drafter`.
- **Other cards:** measured only on the R9700 (gfx1201). The kernels target RDNA 4; other GPUs are untested.

## Build and run

Every command below runs from this folder (`r9700/`); the scripts also work when called from anywhere else.

Needs Linux on x86_64 with ROCm (hipcc for gfx1201), zig 0.17.0, git, jq, curl and python3, and about 64 GB of free
disk (an SSD: the n-gram table is read from it). `setup.sh` also builds `libtfgrammar` (structured output and required
tool calls) from xgrammar v0.2.8, cloned into `ENGINE_DIR/.deps/xgrammar` unless `XGRAMMAR` names a checkout.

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

The `long` arm keeps its attention caches in files under `kv_dir`, a directory that must exist (`mkdir -p kv` here, or
a link to a directory on another drive). It must sit on an SSD or NVMe drive, not tmpfs. A relative `kv_dir` resolves
against the server's working directory: run it from this folder, or give an absolute path.

The server speaks the OpenAI API (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`).

## Files

| File | What |
| --- | --- |
| `recipe.toml` | the recipe kit's manifest: pins, build, the default profile, the `mtp` and `long` arms, gates, soak |
| `pins.json` | the same pins with every model file's size and sha256, read by the scripts |
| `fetch.sh MODELS_DIR [--no-drafter]` | fetch and verify the checkpoint and the drafter; resumable, `HF_TOKEN` honoured |
| `setup.sh ENGINE_DIR` | clone or reuse TensorFold, check out the pin, apply the series, check the tree, build |
| `patches/hip/` | the engine changes as a `git format-patch` series against the pinned commit |
| `config/weights.sha256` | the checkpoint's sha256 list for the kit |
| `gates/` | the kit's token hashes and conformance checks for the default profile |
| `tools/verify_pins.py` | size and sha256 check of a directory against `pins.json` |

## The patch series

Each patch applies with `git am` in order onto `c05d9ff3b8`; the series ends at tree `52ecaef426c5`, which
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
