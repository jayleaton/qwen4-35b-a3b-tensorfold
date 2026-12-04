# NVFP4 against BF16: KL and top-1

`RadixArk/Qwen4-35B-A3B-NVFP4` at `7d83fac3c8f038eebf69d6373e332853fb5001a7` (modelopt MIXED_PRECISION: routed experts
NVFP4 g16, the n-gram table FP8, everything else BF16 as released) against the BF16 checkpoint (`[weights] rev`), both
through series 0001-0007 on one GB10, under the shared GPU lock.

Method: `tools/kl_ids.py` cuts six 2,048-token windows (five spread over wikitext-2-raw-v1's test split, tokenized in
one pass; one of CPython source, the first 2,048 ids of `prompts/ids-8192.json`). `flashnext-rows` (patch 0007) runs
each checkpoint teacher-forced over them in 256-row passes and writes every row's bf16 scores; `tools/kl_rows.py` gives
KL(BF16 || NVFP4) per row and the share of rows whose argmax agrees. 12,288 rows. Window ids' sha256:

```
4901c5094be6a2ec4ba78481298addc1f9a09470556f721806ba9fddb036f9b1  kl-00.json
02afa40583151de595f5a0549fef359b6376b2ef2bd36cc91fa0dce355ce7196  kl-01.json
4156415a06d0d3b730c688f8f5db8284d59e99fa2ad4d27d5319a3f0b3c916aa  kl-02.json
38bdefcf23933dd9a20d879a890b9313bb94f2a4aab6b1df1b35261bcadc3918  kl-03.json
c9a21e53cacf291e81d9a69bd176b9673feb5a2fab6c887863b55c3248184c82  kl-04.json
2fdb2a6711eb630b72b4ee487e14a35b4a263fc8ac6a4fa353696a6e0fbcf6a7  kl-05.json
```

| | NVFP4 |
| --- | ---: |
| top-1 agreement with BF16 | **92.1%** |
| top-1 where BF16's top-2 gap > 0.5 (9,710 rows) | 97.9% |
| KL mean / median (nats) | 0.0504 / 0.0146 |
| KL p99 / max | 0.588 / 3.53 |

Perplexity a window (`tools/kl_ppl.py`), BF16 then NVFP4: 4.807/4.850, 3.901/3.900, 9.781/9.761, 7.446/7.337,
7.638/7.784 (wikitext), 2.899/2.854 (code).

For scale, Unsloth's published top-1 agreement bars for their GGUFs: Q8_0 about 95.5%, Q4_K_M about 93.2%, IQ4_XS
about 91.7%. NVFP4 sits between Q4_K_M and IQ4_XS. Their eval set differs from this one, so the comparison is indicative.

`kl.json` is `kl_rows.py --json`'s output.
