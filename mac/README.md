# Qwen4 35B-A3B (EXL3) on Apple Silicon

TensorFold serving [jayleaton/Qwen4-35B-A3B-EXL3](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3) (EXL3,
4.08 bits per weight) on one Apple Silicon Mac through Metal: auto speculative decoding by default (the DFlash2 drafter
and the checkpoint's own MTP head, a per-round choice between them), vision, the prompt cache with an optional NVMe
tier, a 400K-token profile, and presence and frequency penalties. The engine is public upstream TensorFold at a pinned
commit plus the twenty patches in `patches/metal`. Its OpenAI-compatible server runs standalone; it is also how the
model is served inside [LocalRouter](https://github.com/jayleaton/localrouter).

This is the Mac folder of the Qwen4-35B-A3B TensorFold recipes (one folder per hardware).
[`recipe.toml`](recipe.toml) holds the whole recipe in one file (pins, build, serve, verify, hardware), for a person or
an agent to follow without the scripts.

## Recipe card

| | |
| --- | --- |
| Model | Qwen4-35B-A3B, EXL3 4.08 bpw, `jayleaton/Qwen4-35B-A3B-EXL3` @ `b1234ee8328f` (Apache-2.0) |
| Engine | [TensorFold](https://github.com/ashhart/TensorFold) `df7412d482` (upstream main, 2026-12-04) + `patches/metal` 0001-0021 (RC6) |
| Default serve | auto: `--drafter DFLASH2_DIR --mtp-drafts 4` (32K profile below) |
| Drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` @ `cb9d9b218715`, used by the default serve. **Unlicensed: its repository declares no licence** ([Licences](#licences)) |
| Without the drafter | `--mtp-drafts 3` alone: the checkpoint's own MTP head (Apache-2.0, no extra download) |
| Profiles | **32K** (`--context 32768`), TBD-RC6 GiB booked (RC4: 31.00); **400K** (`--context 409600` with the NVMe tier), TBD-RC6 GiB booked (RC4: 54.25), **experimental** |
| Measured on | Apple M5 Ultra, 96 GiB unified memory |
| Gates | KL against HF BF16 TBD-RC6 / TBD-RC6 top-1 (internal set); TBD-RC6 drafted == plain for MTP, DFlash2 and auto; cached == uncached TBD-RC6; 400K needles TBD-RC6; NVMe round trip TBD-RC6 |
| Soak | TBD-RC6 (RC4: 66.6 minutes of OpenCode on the 32K profile, 705/705 requests answered, 0 restarts) |

Every RC6 number below comes from the engine at exactly this patched tree (`24e3f09866bd`). Patch 0021 adds only
licence notices, so its code is the same as the gated tree (`17f75f108740`, patches 0001-0020) and the gate results
apply unchanged. Numbers are gated by the release run and measured on the server directly unless a row says otherwise; decode rows are multi-prompt medians. Cells
marked TBD-RC6 wait for that run. RC4 numbers are kept for comparison.

### Engine bench

Decode-only tokens a second, one stream unless noted. The oMLX column is libre-software.net's M5 Ultra benchmark of
[oMLX](https://github.com/jundot/omlx) 0.8.5, for context: we did not measure it, and its quants differ from this
checkpoint. oQ4e keeps attention, linear-attention and residual-mixing weights at 8 bits; its MTP code numbers by draft
depth were 240 / 289 / 274 / 221 (depth 1 / 2 / 3 / 4).

| Cell | RC6 | RC4 | oMLX 0.8.5, reported by libre-software.net (not measured by us; different quant) |
| --- | ---: | ---: | ---: |
| Plain decode, code | TBD-RC6 | 119.5 tok/s | 193 (oQ4e, MTP off) / 219 (plain 4-bit) |
| MTP (`--mtp-drafts 3`), code | TBD-RC6 | 216.4 tok/s | 289 (oQ4e-mtp, code, depth 2, its best) |
| **Auto (default)**, code | TBD-RC6 | 304.5 tok/s | |
| **Auto (default)**, chat | TBD-RC6 | 173.8 tok/s | |
| DFlash2 (`--drafter` alone), code | TBD-RC6 | | |
| Prefill 8K / 32K | TBD-RC6 / TBD-RC6 tok/s | 4,518 / 4,327 tok/s | 7.6-11.3K |
| First token, fresh 128K prompt | TBD-RC6 | | |
| 400K profile: first token on a fresh 400K prompt | TBD-RC6 | 139.3 s | |
| 400K profile: decode at 400K | TBD-RC6 | 84.5 tok/s | |

On RC4, oMLX was ahead on plain decode and prefill, and auto was ahead of oMLX's MTP on code. RC6: TBD-RC6.

### Concurrency (32K profile)

Total decode tokens a second over C distinct prompts at once, and the median time to first token.

| Streams (C) | 1 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Total decode, tok/s | TBD-RC6 | TBD-RC6 | TBD-RC6 | TBD-RC6 | TBD-RC6 |
| Median time to first token | TBD-RC6 | TBD-RC6 | TBD-RC6 | TBD-RC6 | TBD-RC6 |

### OpenCode soak (32K profile, auto)

OpenCode sessions against the 32K profile with the drafter and `--mtp-drafts 4`:

| What | RC6 | RC4 |
| --- | --- | --- |
| Duration | TBD-RC6 | 66.6 minutes |
| Requests | TBD-RC6 | 705/705 HTTP 200, 0 restarts |
| Leaked reasoning or tool tags | TBD-RC6 | 0 |
| Time to first token, warm / cold | TBD-RC6 | 0.53 s / 2.33 s |
| Peak memory (phys_footprint) | TBD-RC6 | 29.83 GiB, under the 31.00 GiB booking |

### Profiles

| Profile | Serve flags | Booked memory | Status |
| --- | --- | --- | --- |
| 32K | `--context 32768 --parallel 1 --prompt-cache-gib 4 --vision` | TBD-RC6 (RC4: 31.00 GiB) | TBD-RC6 |
| 400K | `--context 409600 --parallel 1 --vision --prompt-cache-disk SPILL_DIR --spill-gib 32` | TBD-RC6 (RC4: 54.25 GiB) | **experimental**: TBD-RC6 (RC4: gated with needles and NVMe round trip, not soaked) |

Both take the same drafting flags (`--drafter DFLASH2_DIR --mtp-drafts 4`, or `--mtp-drafts 3` alone). Bookings are
the measured peak plus 1.5 GiB, rounded up to 0.25 GiB.

**The 400K profile**, measured on RC4 with the drafter, MTP 4 and vision loaded (RC6: TBD-RC6):

- Drop `--prompt-cache-gib`: at `--context 409600` the default budget is 11.4 GiB, one whole-context state and a quarter,
  the least that lets a 400K conversation be written to disk and read back. 4 GiB keeps no 400K state at all.
- Peak 52.61 GiB on a 407,694-token text prompt with the default cache and the disk tier (the follow-up turn stages its
  9.3 GB read-back beside the cache), so 54.25 GiB booked. Without a RAM cache (`--prompt-cache-gib 0`, no disk tier)
  the peak is 35.58 GiB with a 2560×1440 image, 37.25 GiB booked, and a returning conversation prefills again.
- `SPILL_DIR` goes on internal NVMe. One 400K conversation takes 9.3 GB on disk (each follow-up turn adds about 70 MB);
  `--spill-gib 32` holds about three, and the store evicts the oldest past the cap. Writes happen after the reply
  (12.9 s for 400K); reads take 2.4-2.6 s.
- `--checkpoint-slots` is not needed at 400K: one state is 9.3 GB, so the byte budget already spills it to disk.
- A fresh 400K prompt takes about 2.3 minutes to first token. A returning 400K conversation comes back from NVMe in
  seconds; an identical resend resumes from RAM (408,986 of 408,991 tokens cached, 0.6 s).
- Image states stay in RAM only: an image conversation evicted from RAM prefills again.
- Re-checked on RC4 with exactly the flags above: a 400K conversation restored from disk gave its first token in
  4.84 s, its replies equal the uncached run, and the peak was 56.54 GB (52.66 GiB), inside the 54.25 GiB booking.

### Gates

- **KL against HF BF16**, teacher-forced over 8 windows of 2,048 tokens against transformers' BF16 top-128
  log-probabilities: KL TBD-RC6, top-1 TBD-RC6 on the internal set (chat-formatted math-reasoning prompts with their
  replies; not reproducible publicly), and KL TBD-RC6, top-1 TBD-RC6 on the public wikitext-2 reference
  (`tools/kl.py --make-ref`, [KL gate](#kl-gate)). RC6's prompt passes run on the tensor units in a new summation order
  (patches 0019-0020); RC4 scored 0.02275 / 95.68% on the internal set. For context, exllamav3's own EXL3 build of this
  checkpoint scored 0.02195 (top-1 95.85%) on the same set.
- **Drafted == plain:** TBD-RC6 of 18 sequences (multi-turn chat, code and images, alone and four at once) are
  token-identical with and without drafts, for `--mtp-drafts 3`, DFlash2, and auto (drafter plus `--mtp-drafts 4`).
- **Cached == uncached** (TBD-RC6): a multi-turn chat with a 4 GiB prompt cache equals the same chat with the cache off, token for
  token.
- **Long context** (TBD-RC6): a number needle at 50% depth is answered at 128K and at 400K; an identical 32K and 400K resend
  resumes from the cache.
- **NVMe round trip** (TBD-RC6; RC4 numbers): a conversation evicted to `--prompt-cache-disk` and read back resumes with replies equal to the
  uncached run: first token 0.23 s at 16K (3.53 s with no cache), 4.84 s at 400K with the 400K profile's flags.
- **Smoke:** `tools/smoke.py` sends a text, a PNG and a JPEG request through `/v1/chat/completions` (TBD-RC6 on a
  build from `setup.sh`).
- **Vision** (TBD-RC6): 64×64, 4K and 96×2000 images answered; both small-text label images read correctly.
- **Penalties:** presence and frequency penalties match an unpenalized forward minus the penalty, drafts on and off.
- **Cancel** (TBD-RC6): cancelled streams free their slots and the next requests equal the reference, with MTP and with auto.

### Features

- Vision (`--vision`): images through the checkpoint's tower with interleaved M-RoPE positions. Video parts are refused.
- Speculative decoding: MTP drafts (`--mtp-drafts N`) from the checkpoint's own head, with confidence-gated depth and
  draft trees, plus prompt copies of up to 15 tokens; DFlash2 drafts (`--drafter DIR`) with best-first trees; with
  both (auto, the default), each round picks the source with the most expected tokens.
- Prompt cache (`--prompt-cache-gib N`): later turns resume past their images and earlier turns. With
  `--prompt-cache-disk DIR --spill-gib N`, evicted states are kept on disk and read back for a returning conversation.
- `presence_penalty` and `frequency_penalty`, greedy or sampled, drafted or not.

### Known limits

- **400K is experimental:** it has not been soaked under OpenCode.
- **Prompt kernels on the tensor units (Metal 4, M5):** RC6's prompt passes use them by default; on a chip without them
  the engine keeps the earlier kernels. Only the M5 Ultra has been measured. `TF_QWEN4_DENSE_F16`, `_INT8_DENSE`,
  `_INT8_MOE`, `_F16_NAX`, `_HC_NAX`, `_ATTN_TILE` and `_GDN_SCAN` set to 0 turn each one off.
- **Flags `serve --help` does not list:** `--mtp-drafts` (a count from 0 to 64, 0 is plain decode) and `--spill-gib`
  are flags of the native server. The binary has no MTP default, so pass `--mtp-drafts` explicitly.
- **The prompt cache keeps the prompt, not the reply:** states are kept where the prompt pass stands, so a follow-up
  turn re-prefills the previous reply along with the new turn.
- **Cold page cache:** the n-gram table (`ngram_embedding.safetensors`, 41 GB) is memory-mapped. Its pages count in
  memory only while touched, so prompts are slow on a cold page cache, or after the OS reclaims those pages, because
  the rows are read from disk again.
- **Small text in images** can still be misread.
- **Other chips:** the numbers come from one M5 Ultra (96 GiB) and do not predict other chips or smaller memory sizes.
  The binary targets `apple_m1`, so it runs on M1 through M5; only the M5 Ultra has been measured.

## Build and run

Every command below runs from this folder (`mac/`); the scripts also work when called from anywhere else.

Needs an Apple Silicon Mac with Xcode (the Metal compiler), zig 0.17.0, cmake, git, jq, curl and python3, plus about 64 GB
of free disk for the checkpoint and drafter (and up to `--spill-gib` more for the 400K profile's disk tier).

```sh
./fetch.sh ~/models --with-drafter   # checkpoint + DFlash2 drafter at their pinned revisions, every file by sha256 (~63 GB)
./setup.sh ~/src/tensorfold          # clone TensorFold at the pin, git am patches/metal, check the tree, build,
                                     # and build libjpeg-turbo 3.1.4.1 beside the server (needs cmake)
```

**Read the drafter's licence note first** ([below](#the-dflash2-drafter)): `--with-drafter` downloads weights whose
repository declares no licence. Leave it off, and use the MTP-only command, to avoid them.

Serve, 32K profile (auto, the default):

```sh
~/src/tensorfold/zig-out/native/bin/tensorfold-native serve ~/models/Qwen4-35B-A3B-EXL3 \
  --name qwen4-35b-a3b --host 127.0.0.1 --port 8080 --context 32768 --parallel 1 \
  --prompt-cache-gib 4 --vision --drafter ~/models/Qwen4-35B-A3B-Dflash2 --mtp-drafts 4 --no-update-check
```

Serve, 400K profile (experimental; book 54.25 GiB):

```sh
~/src/tensorfold/zig-out/native/bin/tensorfold-native serve ~/models/Qwen4-35B-A3B-EXL3 \
  --name qwen4-35b-a3b --host 127.0.0.1 --port 8080 --context 409600 --parallel 1 --vision \
  --prompt-cache-disk ~/kv/qwen4-35b-a3b --spill-gib 32 \
  --drafter ~/models/Qwen4-35B-A3B-Dflash2 --mtp-drafts 4 --no-update-check
```

Without the drafter, replace `--drafter ~/models/Qwen4-35B-A3B-Dflash2 --mtp-drafts 4` with `--mtp-drafts 3` in either
command (TBD-RC6 tok/s on code instead of TBD-RC6; RC4: 216.4 instead of 304.5). Drafted replies equal plain ones token for token; drop the drafting
flags (or pass `--mtp-drafts 0`) for plain decode.

The server speaks the OpenAI API (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`). Check a running server
with `python3 -I tools/smoke.py http://127.0.0.1:8080 qwen4-35b-a3b` (a text, a PNG and a JPEG request).

JPEG images: the engine decodes JPEG only with libjpeg-turbo at exactly 3.1.4.1 and refuses JPEG (HTTP 400) with any
other release, including Homebrew's `jpeg-turbo` (3.2.x). `setup.sh` builds 3.1.4.1 from its pinned tag into
`zig-out/native/lib/`, beside the server, which looks there before Homebrew; it needs cmake (`brew install cmake`).
`JPEG=none ./setup.sh ...` skips it, and the server then refuses JPEG (PNG still works).

For `tool_choice` required/named and `response_format` json_schema, build the grammar library too:

```sh
git clone --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar ~/src/xgrammar
XGRAMMAR=~/src/xgrammar ./setup.sh ~/src/tensorfold
```

### The DFlash2 drafter

**`RadixArk/Qwen4-35B-A3B-Dflash2` declares no licence.** Without one there is no stated grant to use or
redistribute it; check with its authors first. The default serve uses it, but `fetch.sh` downloads it only when you pass
`--with-drafter`. Without it, serve with `--mtp-drafts 3`: the checkpoint's own MTP head, Apache-2.0, no extra download.

## KL gate

Step 1 builds the HF BF16 reference from the public BF16 release,
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) @ `c06f0c19d941` (106 GB on disk). It runs
transformers on the CPU with the checkpoint memory-mapped in place, over windows of the wikitext-2 (raw) test split
(`Salesforce/wikitext` @ `b08601e04326`, pinned by sha256, downloaded on first use next to the output file). It needs
a transformers build with Qwen4 (`qwen4_moe`; tested at huggingface/transformers `c7dbc44b0166`), torch, accelerate,
numpy, pyarrow and tokenizers.

```sh
huggingface-cli download Qwen/Qwen4-35B-A3B --revision c06f0c19d9411aba77f8d5948f69ae825c7161cb --local-dir ~/models/Qwen4-35B-A3B
python3 -I tools/kl.py --make-ref ~/models/Qwen4-35B-A3B ~/kl/ref-8x2048.safetensors            # default: 8 x 2048
python3 -I tools/kl.py --make-ref ~/models/Qwen4-35B-A3B ~/kl/ref-1x512.safetensors --rows 1 --tokens 512
```

Cost on the M5 Ultra (96 GiB), CPU only: the default 8 x 2048 reference took 37.5 minutes (208 to 361 s a window,
with other work on the machine); a 1 x 512 slice takes under 2 minutes. Peak resident memory was 66 GB, nearly all of
it file-backed checkpoint pages the OS can reclaim; the process's own footprint peaked at 14 GB. Plan for 64 GB of
memory or more, and 106 GB of disk for the checkpoint. The reference file is small (17 MiB for 8 x 2048).

Step 2 scores a server started with the logit dump on and the prompt cache off (standard library only):

```sh
TF_QWEN4_LOGITS=/tmp/kl-dump.bin ~/src/tensorfold/zig-out/native/bin/tensorfold-native serve \
  ~/models/Qwen4-35B-A3B-EXL3 --name qwen4-35b-a3b --host 127.0.0.1 --port 8899 \
  --context 16384 --parallel 4 --prompt-cache-gib 0 --no-update-check &
python3 -I tools/kl.py http://127.0.0.1:8899 qwen4-35b-a3b ~/kl/ref-8x2048.safetensors /tmp/kl-dump.bin
```

| Reference | Build | KL | top-1 |
| --- | --- | ---: | ---: |
| internal: 8 x 2048 chat-formatted math reasoning (not reproducible publicly) | RC6 | **TBD-RC6** | **TBD-RC6** |
| internal, same set | RC4 | 0.02275 | 95.68% |
| internal, same set | RC3 | 0.02130 | 95.78% |
| internal, for context: exllamav3's own EXL3 build of the same checkpoint | | 0.02195 | 95.85% |
| public: `--make-ref` default, 8 x 2048 wikitext-2 test | RC6 | **TBD-RC6** | **TBD-RC6** |
| public, same reference | RC3 | 0.05332 | 90.55% |
| public: `--make-ref --rows 1 --tokens 512` (window 0 only, a quick check) | RC3 | 0.05285 | 88.87% |

Raw wikitext scores worse than the chat-formatted internal sequences. Compare a build against a reference made from the
same text. The `--make-ref` side needs the Python packages above, while scoring needs only python3.

## Files

| File | What |
| --- | --- |
| `recipe.toml` | the whole recipe in one file: pins, build, serve, verify, hardware |
| `pins.json` | the same pins with every model file's size and sha256, read by the scripts |
| `fetch.sh MODELS_DIR [--with-drafter]` | fetch and verify the checkpoint (and, with `--with-drafter`, the drafter); resumable, `HF_TOKEN` honoured |
| `setup.sh ENGINE_DIR` | clone or reuse TensorFold, check out the pin, apply the series, check the tree, build |
| `patches/metal/` | the engine changes as a `git format-patch` series against the pinned commit |
| `tools/verify_pins.py` | size and sha256 check of a directory against `pins.json` |
| `tools/kl.py`, `tools/kl_ref.py` | the KL gate: `--make-ref` builds the HF BF16 reference, the default path scores a server |
| `tools/smoke.py` | a text, a PNG and a JPEG request against a running server (standard library and macOS `sips`) |

## The patch series

Each patch applies with `git am` in order. 0001-0010 are RC3's series, 0011-0017 take it to RC4, and 0018-0020 take
it to RC6; 0021 adds the RC6 kernels' third-party notices (docs only).

| Patch | What |
| --- | --- |
| 0001 | Serve the routed qwen4_moe EXL3 checkpoint on Metal: placed trellis projections and expert stacks, EXL3 products on the tensor units, fp32 hyper-connections and logits, bf16 routing as in transformers, 64/128-row prompt forwards, the logit dump and op timer diagnostics, and kernel-contract records |
| 0002 | Images (`--vision`) with M-RoPE positions |
| 0003 | Presence and frequency penalties |
| 0004 | DFlash2 drafter support (`--drafter`): the DFlash runtime binds to a foreign target; Qwen4 drafter taps |
| 0005 | One-row decode: the hc32 boundary norm folded into down and mix, and the routed combine writes back into the residual |
| 0006 | Prefill: 2048-row prompt chunks with prompt kernels that keep the decode arithmetic |
| 0007 | MTP drafts (`--mtp-drafts`), per-round draft choice, and the n-gram suffix index for prompt copies (adapted from rad, MIT) |
| 0008 | Decode and verify-window fusions (bit-exact) |
| 0009 | One-row decode launch fusions: each launch's last group runs the next one's body (bit-exact; `TF_QWEN4_FUSE` selects them) |
| 0010 | Prefill: 128-row routed units, idle tile simdgroups skip their tensor ops, hyper-connection activations once a row; `TF_QWEN4_INT8_DENSE` option (default off) |
| 0011 | Multi-row decode and verify kernels (MoE tiles fit to the row count, fused gate+up+SwiGLU, indirect dispatch, deferred GDN commit); the MTP head on the tensor units (bit-exact) |
| 0012 | Prefill: GDN recurrence in one launch a layer, prompt hyper-connection kernels; one-row decode commits its command buffer early (bit-exact) |
| 0013 | Long contexts cost the rows a stream uses; evicted prompt states kept on disk (`--prompt-cache-disk`, `--spill-gib`) |
| 0014 | Prompt passes on the tensor units: prompt kernels at every width, attention parts on the tensor units (new summation order for text prompts), router, rotations and combine regrouped |
| 0015 | DFlash2 decode in one command buffer, auto path pricing by expected tokens a round, fused verify to 16 rows |
| 0016 | Speculative trees: confidence-gated MTP depth, adaptive MTP trees, DFlash2 best-first trees, bit-exact tree verify |
| 0017 | The default prompt cache fits a whole long context; a reply's end never evicts its prompt's state |
| 0018 | Multi-stream decode (batched GDN, stage-batched QSA, experts grouped from two rows), router top-k fused into gate+up, cold n-gram prefetch, tree compaction deferred into the next forward, MTP head skips unused MLP rows (bit-exact) |
| 0019 | Prompt passes on the Metal 4 tensor units: fp16 dense scratch, int8 dense and MoE, fp16 router, HC32, QSA attention tile, index selection and chunked GDN (new summation order; each behind a `TF_QWEN4_*` switch, on by default) |
| 0020 | RC6 prefill: WY chunk-parallel GDN scan, single-dispatch MoE tiles, two-row QSA tiles, one-pass index rescoring, overlapped prompt chunks with a GPU-broadcast embedding (bit-exact to 0019) |
| 0021 | Third-party notices for the RC6 kernels: `THIRD_PARTY_NOTICES.md` entries for mote and oMLX, and `LICENSES/mote-MIT.txt` (docs only; no code change) |

## Credits

- [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0): the engine these patches build on, its
  Qwen4 family, Metal runtime, server and EXL3 kernels.
- [turboderp/exllamav3](https://github.com/turboderp-org/exllamav3): the EXL3 format and quantizer the checkpoint was
  made with; the Metal trellis decode follows its definitions.
- [metaspartan/rad](https://github.com/metaspartan/rad) (MIT, Copyright (c) 2026 Carsen Klock): `SuffixIndex`
  (revision `7572d08`, `crates/rad-core/src/qwen_mtp.rs`), adapted for the prompt-copy drafts in patch 0007. Its
  Qwen4-35B-A3B Metal decode, hyper-connection and DFlash2 code were also read as a reference.
- DankAttn (MIT, Copyright (c) 2026 Dankpaws), the engine behind `Dankpaws/Qwen4-35B-A3B-DankAttn-w4g64`: a prompt
  block's hyper-connection writeback paid by the next boundary's norm launch (`engine/kernels/ops.metal`, `hc_pre_pf`,
  patch 0014); async n-gram rows ahead of the PLE layer and deferred tree compaction (`engine/step.inc`,
  `OPUS_COMMIT_OVL`, patch 0018); all reimplemented. Its int8-activation prefill products were prior art for
  `TF_QWEN4_INT8_DENSE`.
- mote ([ddalcu/mote](https://github.com/ddalcu/mote), MIT, Copyright (c) 2026 David Dalcu; incorporates Apache-2.0 oMLX
  and MIT mlx-serve parts, see its NOTICE): the MTP head skipping its MLP on rows that need no logits (`src/model.zig`
  `head(false)`, patch 0018, reimplemented); the per-chunk fp16 dense scratch (`src/model.zig`, `kernels/gemm.metal`),
  the QSA prompt attention tile (`kernels/attn_tile.metal`) and the chunked tensor-unit GDN scan
  (`kernels/gdn_scan.metal`, `kernels/gdn_prep.metal`), ported in patches 0019-0020 with their notices kept in the
  kernel files.
- [oMLX](https://github.com/jundot/omlx) 0.8.5 (Apache-2.0, the oMLX contributors): the int8-activation prefill kernels
  (`omlx/custom_kernels/quant_matmul/csrc/oq_a8{,_nax}.metal`) and the M5 gathered int8 MoE products
  (`omlx/patches/m5_gather_qmm_a8.py`, `m5_gather_qmm_nax.py`), ported in patches 0019-0020 with notices kept; the
  routed-decode router with its top-k fused into gate+up (`omlx/patches/qwen35_moe_routed_decode.py`, patch 0018,
  reimplemented); `qsa_nax.py` for the QSA attention tile. Prior art for the one-launch prompt GDN recurrence
  (`gated_delta_pipelined`, patch 0012). oMLX PR #6059 (batch policy and DFlash depth control) was studied; its ports
  are not in this engine.
- [Apple MLX](https://github.com/ml-explore/mlx) and mlx-lm (MIT, Copyright (c) 2023 Apple Inc.): Metal kernels in
  TensorFold repeat their arithmetic (covered by upstream's notice); the new kernels compile with the same Metal
  options; `steel_attention_nax.h` was prior art for the tensor-unit prompt attention (idea only).
- mlx-serve (MIT), through mote and oMLX: the QSA prompt attention tile's origin.
- [RadixArk](https://huggingface.co/RadixArk): the DFlash2 drafter for Qwen4-35B-A3B.
- [Qwen](https://huggingface.co/Qwen): Qwen4-35B-A3B (Apache-2.0), including its MTP head and vision tower.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT): the drafter taps first took the mean of the hyper-connection
  streams, as its `hc_stream_mean` does.
- FR-Spec ("Accelerating Large-Vocabulary Language Models via Frequency-Ranked Speculative Sampling"): the MTP draft
  head scores only the first 65,536 tokens.
- [Hugging Face transformers](https://github.com/huggingface/transformers) (Apache-2.0): the BF16 reference and the
  routing and M-RoPE behaviour the engine matches.
- [libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo) (BSD-3-Clause and IJG licences): the JPEG decoder;
  `setup.sh` builds 3.1.4.1 from source on your machine, and nothing here redistributes it.
- [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) (CC BY-SA): the KL reference text.

## Licences

- **This repository** (scripts, tools, docs): MIT, see [LICENSE](../LICENSE).
- **Engine patches** (`patches/`): changes to TensorFold, under TensorFold's licence terms (Apache-2.0), with the
  third-party notices they add (patch 0007 adds `LICENSES/rad-MIT.txt` and a `THIRD_PARTY_NOTICES.md` entry). Patches
  0011-0018 reimplement the credited techniques and copy no third-party code. Patches 0019-0020 port kernels from mote
  (MIT, Copyright (c) 2026 David Dalcu) and oMLX (Apache-2.0, the oMLX contributors); each ported kernel file keeps
  its copyright and licence notice in its header. Patch 0021 lists them in `THIRD_PARTY_NOTICES.md` and adds
  `LICENSES/mote-MIT.txt`; the Apache-2.0 text is upstream's `LICENSES/Apache-2.0.txt`.
- **Checkpoint:** Apache-2.0, as stated by its repository (`LICENSE`, pinned in `pins.json`).
- **Drafter:** `RadixArk/Qwen4-35B-A3B-Dflash2` is **unlicensed**: its repository declares no licence at the pinned
  revision. The default serve uses it; `fetch.sh` downloads it only with `--with-drafter`, and `--mtp-drafts 3` alone
  serves without it.
