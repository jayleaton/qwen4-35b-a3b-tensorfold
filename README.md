# Qwen4-35B-A3B on TensorFold

Recipes for serving [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) with
[TensorFold](https://github.com/ashhart/TensorFold), one folder per hardware. Each folder is self-contained: it has
its own pins, patches, build and serve steps, gates and measured numbers.

| Folder | Hardware | Format | Status |
| --- | --- | --- | --- |
| [`mac/`](mac/) | Apple Silicon (Metal), measured on an M5 Ultra (96 GiB) | EXL3 4.08 bpw | ready |
| `spark/` | NVIDIA DGX Spark (GB10) | | not yet in this repository |
| [`r9700/`](r9700/) | AMD Radeon AI PRO R9700 (HIP, gfx1201), one card, DFlash2 drafts by default | EXL3 4.36 bpw (v3) | ready |

Start with the folder's `README.md`; its `recipe.toml` holds the whole recipe in one file.

## Licence

The scripts, tools and docs in this repository are MIT ([LICENSE](LICENSE)). Engine patches carry TensorFold's licence
terms (Apache-2.0), and model weights carry their own licences; each folder's README lists them.
