# Against q4check's BF16 teacher (the lanes' shared quality bar)

The teacher is q4check's: Hugging Face transformers running the BF16 checkpoint on the CPU, teacher-forced over the
first 8 rows of 2,048 tokens of `eval-q4.exl3.safetensors` (sha256 `06f96676...d57be`; code, tools, chat and prose),
logits stored as fp16 (`full_hf_ref_8x2048.pt`). TensorFold's rows come from `flashnext-rows` (series 0001-0007, one
GB10, under the shared GPU lock), scored by `tools/q4check_rows.py` the way `q4check.py` scores an EXL3 model:
KL(teacher || model) a token, top-1 agreement, the largest |logit difference|. 16,384 rows each.

| Model | KL | top-1 | max abs dlogit | file |
| --- | ---: | ---: | ---: | --- |
| TensorFold BF16 (the checkpoint as released) | 0.0128 | 96.87% | 14.3 | `q4check-bf16.json` |
| exllamav3 BF16, unquantized (the R9700 lane) | 0.0134 | 96.85% | 10.0 | `exl3-unquant-vs-hf.json` |
| TensorFold NVFP4 (`RadixArk/Qwen4-35B-A3B-NVFP4` `7d83fac3`) | **0.0259** | **95.42%** | 11.9 | `q4check-nvfp4.json` |
| exllamav3 EXL3 4.08 bpw (the R9700 lane) | 0.0219 | 95.85% | 12.8 | `exl3-q408-vs-hf.json` |

Any BF16 engine sits at about KL 0.013 / 96.9% here: the floor is the teacher's (CPU bf16 kernels, fp16-stored
logits), not the format. NVFP4 against TensorFold's own BF16 on the same rows (`q4-nvfp4-vs-tfbf16.json`): KL 0.0264,
top-1 95.44%, 98.9% where BF16's top two are more than 0.5 apart.
