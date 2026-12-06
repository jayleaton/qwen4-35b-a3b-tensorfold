# Release build: speed runs and exactness (BF16, series 0001-0033)

The release engine: TensorFold `c05d9ff3b` with `patches/cuda` 0001-0033 (tree `63413a68`), built with
`-Dgpu=spark -Dflashnext-shape=a3b`, on one GB10, under the shared GPU lock with the host otherwise idle. The model is
`Qwen/Qwen4-35B-A3B` as released (BF16). No quality evals were run here; exactness is greedy token hashes against the
same server with `--no-drafts`.

Prompts: two code (`code`, `code2`) and two chat (`chat`, `chat2`), greedy, up to 400 tokens. x1 is one request at a
time (decode tok/s a prompt); x4 and x16 are the four prompts sent together once and four times (aggregate tok/s).
`runs.json` holds every run's speeds and the 12-hex greedy hashes the server logged.

## The default profile (context 65,536, parallel 16, the five recipe settings)

`TF_FLASHNEXT_DECODE_GRAPH=1 TF_FLASHNEXT_PDL=1 TF_FLASHNEXT_HEAD_SCREEN=1 TF_QMMF_FOLD=1 TF_FLASHNEXT_KV_TIER=device`

| Run | code | code2 | chat | chat2 | x4 | x16 | greedy hashes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `r-mtp`: MTP (the default) | 57.9 | 60.9 | 46.4 | 43.4 | 93.9 | 284.5 | x1, x4, x16 all equal `--no-drafts` |
| `r-nodrafts`: `--no-drafts` | 30.3 | 31.3 | 29.9 | 29.9 | - | 199.0 | the reference |

Reference hashes: code `d26a1a194328`, code2 `bbea1a92ec78`, chat `9391b8e8511c`, chat2 `3732456a1fd5`. The same
`r-mtp` server answered `gates/hashes.json`'s 12 greedy and sampled rows with the values committed there.

## The switches (`runs.json`)

| Run | Settings | code | code2 | chat | chat2 | x4 | hashes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `e-off` | no drafts, 8K window, 1 stream, none | 25.5 | 26.3 | 25.0 | 25.3 | - | reference |
| `e-FLASHNEXT_DECODE_GRAPH` | + that one alone | 27.1 | 27.5 | 26.6 | 26.8 | - | equal |
| `e-FLASHNEXT_PDL` | + that one alone | 26.7 | 27.2 | 26.4 | 26.2 | - | equal |
| `e-FLASHNEXT_HEAD_SCREEN` | + that one alone | 28.4 | 29.0 | 27.7 | 28.0 | - | equal |
| `e-QMMF_FOLD` | + that one alone | 25.8 | 26.1 | 25.3 | 24.9 | - | equal |
| `m-off` | MTP, default window and streams, none | 53.2 | 56.6 | 42.6 | 39.4 | 88.9 | equal |
| `m-noscreen` | + graph, PDL, fold | 53.8 | 56.9 | 42.9 | 39.9 | 90.8 | equal |
| `m-all` | + head screen | 57.5 | 61.2 | 46.6 | 43.6 | 94.1 | equal |
| `d-auto` | `--parallel 1 --drafter` (DFlash2 beside MTP), all four | 57.3 | 83.7 | 46.9 | 42.4 | - | equal |

`t-pdl`, `t-nopdl`, `t-off`: `TF_FLASHNEXT_KV_TIER=nvme` forced at x1 and x16 with ample host memory, no drafts:
every hash equal to the reference, the 16 copies included.

## Not settled

Two earlier runs with `TF_FLASHNEXT_KV_TIER=auto` spilled to NVMe while about 20 GB of host memory was held by paused
builds; in them `code2` came out `224cbc9c` (no drafts) and `2aa3921a` (MTP), and the 16 copies at x16 disagreed.
Not reproduced with ample memory; the recipe pins `device`, which the default profile fits (16 streams of 1.83 GiB in
about 33.6 GiB on an idle host). On a host with less free memory the server refuses `--parallel 16` at boot and names
the stream count that fits.

The drafter's gain on BF16 is smaller than on lighter weights (code2 +37%, code and chat level with MTP): a BF16
verify pass costs more, so DFlash2's deeper windows pay less.
