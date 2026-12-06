# Qwen4 35B-A3B (EXL3) on Apple Silicon

TensorFold serving [jayleaton/Qwen4-35B-A3B-EXL3](https://huggingface.co/jayleaton/Qwen4-35B-A3B-EXL3) (EXL3,
4.08 bits per weight) on one Apple Silicon Mac through Metal: MTP drafting by default, vision, the prompt cache, and
presence and frequency penalties. The engine is public upstream TensorFold at a pinned commit plus the ten patches in
`patches/metal`. Its OpenAI-compatible server runs standalone; it is also how the model is served inside
[LocalRouter](https://github.com/jayleaton/localrouter).

This is the Mac folder of the Qwen4-35B-A3B TensorFold recipes (one folder per hardware).
[`recipe.toml`](recipe.toml) holds the whole recipe in one file (pins, build, serve, verify, hardware), for a person or
an agent to follow without the scripts.

## Recipe card

| | |
| --- | --- |
| Model | Qwen4-35B-A3B, EXL3 4.08 bpw, `jayleaton/Qwen4-35B-A3B-EXL3` @ `b1234ee8328f` (Apache-2.0) |
| Engine | [TensorFold](https://github.com/ashhart/TensorFold) `df7412d482` (upstream main, 2026-12-04) + `patches/metal` 0001-0010 |
| Default serve | `--context 32768 --parallel 1 --prompt-cache-gib 4 --vision --mtp-drafts 3`: MTP drafts from the checkpoint's own head (Apache-2.0, built into the checkpoint, no extra download) |
| Optional drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` @ `cb9d9b218715`, opt-in only. **Unlicensed: its repository declares no licence** ([Licences](#licences)) |
| Measured on | Apple M5 Ultra, 96 GiB unified memory |
| Memory | 29.48 GiB peak, 31.00 GiB booked |
| Gates | KL against HF BF16: 0.05332 / 90.55% on public wikitext-2 (8×2048, reproducible), 0.02130 / 95.78% on an internal set; 18/18 MTP == plain (and DFlash2 == plain); cached == uncached |

Every number below comes from the engine at exactly this patched tree. The KL gates and the MTP check were run on a
build from `setup.sh`; the rest come from the same engine commit measured before it was cut into this series.

### Through LocalRouter (end to end)

| What | Result |
| --- | --- |
| Time to first token, 3,095 / 9,530 / 31,612-token prompts | 1.46 / 3.80 / 12.7 s |
| Decode, code, with `--drafter` | 188.5 tok/s |
| 2560×1440 image, time to first token | 4.2 s |
| Memory | 29.48 GiB peak (phys_footprint over a 31.6K-token prompt, a 2560×1440 image and the 4 GiB prompt cache), with the drafter loaded; 31.00 GiB booked (peak + 1.5 GiB, rounded up to 0.25 GiB) |

### Engine bench (the server alone)

**Engine-bench numbers**, measured against the server directly, not through LocalRouter; not comparable with the
table above.

| Cell | Result |
| --- | --- |
| Plain decode, one stream (chat / code / prose) | 109.3 tok/s |
| **MTP (default)**, code, one stream | 185.9 tok/s (179.8 on the recipe's own check) |
| **MTP (default)**, file rewrite, one stream, server-reported decode | 600.7 tok/s (595.7 on the recipe's own check), 13.1 tokens a round |
| DFlash2 (`--drafter`), code, four streams | 356.0 tok/s aggregate |
| Prefill 2K / 8K / 32K | 2,909 / 2,733 / 2,649 tok/s |

### Gates

- **KL against HF BF16**, teacher-forced over 8 windows of 2,048 tokens against transformers' BF16 top-128
  log-probabilities, on two references:
  - **Public, reproducible:** KL 0.05332, top-1 90.55% on wikitext-2 (raw) test windows. `tools/kl.py --make-ref`
    rebuilds the reference from public data ([KL gate](#kl-gate) has the exact commands).
  - **Internal:** KL 0.02130, top-1 95.78% on chat-formatted math-reasoning prompts with their replies. That dataset is
    internal and not reproducible publicly. For context, exllamav3's own EXL3 build of this checkpoint scored 0.02195
    (top-1 95.85%) on the same internal set.
- **Drafted == plain:** 18 of 18 sequences (multi-turn chat, code and images, alone and four at once) are
  token-identical with and without drafts: with `--mtp-drafts 3` (re-checked on a build from this series), and with
  DFlash2 and auto.
- **Cached == uncached:** a 4-turn chat with a 4 GiB prompt cache equals the same chat with the cache off, token for
  token.
- **Penalties:** presence and frequency penalties match an unpenalized forward minus the penalty, drafts on and off.
- **Cancel:** a cancelled stream frees its slot and the next request is served.

### Features

- Vision (`--vision`): images through the checkpoint's tower with interleaved M-RoPE positions. Video parts are refused.
- MTP drafts (`--mtp-drafts N`, on in the default serve command at 3) from the checkpoint's own head, plus prompt
  copies; DFlash2 drafts (`--drafter DIR`, opt-in); with both, a per-round choice between them.
- Prompt cache (`--prompt-cache-gib N`): later turns resume past their images and earlier turns.
- `presence_penalty` and `frequency_penalty`, greedy or sampled, drafted or not.

### Known limits

- **Small text in images:** 2 of 5 small text-label test images were misread.
- **`--mtp-drafts` is not listed by `serve --help`:** it is a flag of the native server, which takes a count from 0
  to 64 (0 is plain decode). The binary has no MTP default, so pass it explicitly.
- **Code decode through LocalRouter** is behind Qwen3.8-27B on the same Mac.
- **Cold page cache:** the n-gram table (`ngram_embedding.safetensors`, 41 GB) is memory-mapped. Its pages count in
  memory only while touched, so prompts are slow on a cold page cache, or after the OS reclaims those pages, because
  the rows are read from disk again.
- **Other chips:** the numbers come from one M5 Ultra (96 GiB) and do not predict other chips or smaller memory sizes.
  The binary targets `apple_m1`, so it runs on M1 through M5; only the M5 Ultra has been measured.

## Build and run

Every command below runs from this folder (`mac/`); the scripts also work when called from anywhere else.

Needs an Apple Silicon Mac with Xcode (the Metal compiler), zig 0.17.0, git, jq, curl and python3, plus about 64 GB
of free disk for the checkpoint.

```sh
./fetch.sh ~/models                  # the checkpoint at its pinned revision, every file by sha256 (~62 GB)
./setup.sh ~/src/tensorfold          # clone TensorFold at the pin, git am patches/metal, check the tree, build
```

Serve (MTP drafts, the default):

```sh
~/src/tensorfold/zig-out/native/bin/tensorfold-native serve ~/models/Qwen4-35B-A3B-EXL3 \
  --name qwen4-35b-a3b --host 127.0.0.1 --port 8080 --context 32768 --parallel 1 \
  --prompt-cache-gib 4 --vision --mtp-drafts 3 --no-update-check
```

The server speaks the OpenAI API (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`). Drafted replies equal
plain ones token for token; drop `--mtp-drafts 3` (or pass `--mtp-drafts 0`) for plain decode. PNG images work as is; JPEG images need libjpeg-turbo 3.1.4.1's TurboJPEG library
(`TENSORFOLD_LIBTURBOJPEG` names its file), and the server refuses JPEG and warns at start without it.

For `tool_choice` required/named and `response_format` json_schema, build the grammar library too:

```sh
git clone --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar ~/src/xgrammar
XGRAMMAR=~/src/xgrammar ./setup.sh ~/src/tensorfold
```

### Optional: the DFlash2 drafter

**`RadixArk/Qwen4-35B-A3B-Dflash2` declares no licence.** Without one there is no stated grant to use or
redistribute it; check with its authors first. Nothing here fetches or uses it unless you ask:

```sh
./fetch.sh ~/models --with-drafter   # adds Qwen4-35B-A3B-Dflash2/ (0.79 GB)
# then add to the serve command:  --drafter ~/models/Qwen4-35B-A3B-Dflash2
# (with both --drafter and --mtp-drafts, each round picks its draft source)
```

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

Measured with the engine build on the M5 Ultra (the full public reference: 8 windows, 37.5 minutes of CPU):

| Reference | KL | top-1 |
| --- | ---: | ---: |
| **public:** `--make-ref` default, 8 x 2048 wikitext-2 test | **0.05332** | **90.55%** |
| public: `--make-ref --rows 1 --tokens 512` (window 0 only, a quick check) | 0.05285 | 88.87% |
| internal: 8 x 2048 chat-formatted math reasoning (not reproducible publicly) | 0.02130 | 95.78% |
| internal, for context: exllamav3's own EXL3 build of the same checkpoint | 0.02195 | 95.85% |

Raw wikitext scores worse than the chat-formatted internal sequences. An earlier wikitext check of a different 4-bit
build (MLX 4-bit, top-20 bound over other windows) against the same HF BF16 model landed in the same band (0.067 /
87.9%). Compare a build against a reference made from the same text: 0.05332 / 90.55% for the public one. The `--make-ref` side
needs the Python packages above, while scoring needs only python3.

## Files

| File | What |
| --- | --- |
| `recipe.toml` | the whole recipe in one file: pins, build, serve, verify, hardware |
| `pins.json` | the same pins with every model file's size and sha256, read by the scripts |
| `fetch.sh MODELS_DIR [--with-drafter]` | fetch and verify the checkpoint (and, only when asked, the drafter); resumable, `HF_TOKEN` honoured |
| `setup.sh ENGINE_DIR` | clone or reuse TensorFold, check out the pin, apply the series, check the tree, build |
| `patches/metal/` | the engine changes as a `git format-patch` series against the pinned commit |
| `tools/verify_pins.py` | size and sha256 check of a directory against `pins.json` |
| `tools/kl.py`, `tools/kl_ref.py` | the KL gate: `--make-ref` builds the HF BF16 reference, the default path scores a server |

## The patch series

Each patch applies with `git am` in order, and the release binary builds after each one.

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

## Credits

- [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (Apache-2.0): the engine these patches build on, its
  Qwen4 family, Metal runtime, server and EXL3 kernels.
- [turboderp/exllamav3](https://github.com/turboderp-org/exllamav3): the EXL3 format and quantizer the checkpoint was
  made with; the Metal trellis decode follows its definitions.
- [metaspartan/rad](https://github.com/metaspartan/rad) (MIT, Copyright (c) 2026 Carsen Klock): `SuffixIndex`
  (revision `7572d08`, `crates/rad-core/src/qwen_mtp.rs`), adapted for the prompt-copy drafts in patch 0007. Its
  Qwen4-35B-A3B Metal decode, hyper-connection and DFlash2 code were also read as a reference.
- [RadixArk](https://huggingface.co/RadixArk): the DFlash2 drafter for Qwen4-35B-A3B.
- [Qwen](https://huggingface.co/Qwen): Qwen4-35B-A3B (Apache-2.0), including its MTP head and vision tower.
- [Apple MLX](https://github.com/ml-explore/mlx) and mlx-lm (MIT): Metal kernels in TensorFold repeat their arithmetic
  (covered by upstream's notice); the new kernels compile with the same Metal options.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT): the drafter taps first took the mean of the hyper-connection
  streams, as its `hc_stream_mean` does.
- FR-Spec ("Accelerating Large-Vocabulary Language Models via Frequency-Ranked Speculative Sampling"): the MTP draft
  head scores only the first 65,536 tokens.
- [Hugging Face transformers](https://github.com/huggingface/transformers) (Apache-2.0): the BF16 reference and the
  routing and M-RoPE behaviour the engine matches.
- [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext) (CC BY-SA): the KL reference text.

## Licences

- **This repository** (scripts, tools, docs): MIT, see [LICENSE](../LICENSE).
- **Engine patches** (`patches/`): changes to TensorFold, under TensorFold's licence terms (Apache-2.0), with the
  third-party notices they add (patch 0007 adds `LICENSES/rad-MIT.txt` and a `THIRD_PARTY_NOTICES.md` entry).
- **Checkpoint:** Apache-2.0, as stated by its repository (`LICENSE`, pinned in `pins.json`).
- **Drafter:** `RadixArk/Qwen4-35B-A3B-Dflash2` is **unlicensed**: its repository declares no licence at the pinned
  revision. It is opt-in only, and the default path never fetches or loads it.
