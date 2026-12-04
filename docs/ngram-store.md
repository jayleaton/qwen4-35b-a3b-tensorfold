# The n-gram table off the accelerator

Qwen4's n-gram embedding ("engram") is a 20B-parameter table of about 10 million bigram and trigram rows, read
at layer 2. In BF16 it is 40 GB, in FP8 20 GB. A token reads 16 rows (two n-gram orders x 8 heads), each one head
slice of `ple_embed_dim / 16` values: 256 bytes in BF16 for the 35B-A3B checkpoint. The table is a lookup, so it does
not need to sit in accelerator memory. This page says how TensorFold keeps it off the device, on every backend.

## What upstream already does (TensorFold main `c05d9ff3b`)

Flash Next's CUDA path never uploads the table. `cuda_ple.zig` maps every shard read-only (`MADV_RANDOM`) and a
pass's rows are gathered on the host while the GPU embeds the tokens and runs layer 0 (`cuda_batch_state.zig`
`Gather`), then uploaded with the pass's other inputs before layer 2. The gather:

- hashes each token's row ids (`Hash`), sorts them, reads each distinct row once and copies the duplicates
  (`cuda_ple_gather.zig`); a shared round reads every lane's rows in one call (`cuda_ple_gather_lanes.zig`);
- reads rows with `pread` on Linux (default) or from the mapping (`TF_FLASHNEXT_PLE_IO` 0 or 1), on up to 128
  parked host workers (`host_pool.zig`, which the HIP reader shares);
- can hint the kernel ahead: `TF_FLASHNEXT_WARM_AHEAD` (`POSIX_FADV_WILLNEED` for a prompt's coming rows) and
  `TF_FLASHNEXT_TABLE_WARM` (read the whole table into the page cache after load).

Row formats: MLX affine, NVFP4 (ModelOpt), FP8 with one table scale, and BF16 (this recipe's series, as stored).

## The gap on unified memory

On a DGX Spark the page cache is the same 128 GB as the GPU's memory. Every row read stays cached, so after a
long session the table's hot set (and, with `TABLE_WARM`, all 40 GB) competes with KV pages and the prompt cache.
The kernel reclaims page cache under pressure, but not before a CUDA allocation fails or earlyoom fires. On a
discrete card (RTX PRO 6000, R9700) host RAM is separate, so there the cache is free speed; on Apple silicon it is
the same unified pool as on the Spark.

## The store: one host interface, three residencies

`NgramStore` sits behind the existing `Reader` (`cuda_ple_reader.zig`), so the hash, dedup, pool and upload stay as
they are and every backend (CUDA, HIP, Metal) takes the same code:

| Residency | Reads | Host memory it holds | When |
| --- | --- | --- | --- |
| `page-cache` | `pread` / mapping, as upstream | grows to the hot set, the kernel's to reclaim | discrete cards with spare RAM |
| `direct` | `O_DIRECT` reads of the 4 KiB block that holds the row, into a bounded LRU of blocks | the LRU only (`--ngram-cache-mib`) | unified memory: the default on GB10 and Apple |
| `resident` | the whole table read once into host RAM | the table | a benchmark baseline only |

Rules:
- The residency is chosen at load from the hardware profile (`[memory] unified`), not a request-time switch; the
  hot path sees one `Reader` either way.
- `direct` never touches the page cache, so its footprint is exactly the LRU size; a read that misses goes to the
  NVMe (one 4 KiB block a row; a token's 16 rows are 16 independent reads issued in parallel on the pool).
- Prefetch: the rows a token needs are known the moment the token is chosen. While the GPU verifies a drafted
  window, the store reads the rows of every MTP-drafted token, so accepted drafts find their rows in the LRU.
  Prompts already gather while layer 0 runs.
- Bits are unchanged: every residency returns the same bytes as the mapping (a gate compares them).

## Measured on one DGX Spark

Filled in from receipts as they land: decode tok/s x1 and x16 for `resident`, `page-cache` and `direct` at three
LRU sizes, cold and warm; host RSS plus page cache after a 30-minute soak; and the share of rows the LRU served.

## Reuse

- Mac (Metal): the same store; `direct` uses `F_NOCACHE` instead of `O_DIRECT`.
- R9700 (HIP): `host_pool.zig` is already shared; take `page-cache` when host RAM is free, `direct` otherwise.
