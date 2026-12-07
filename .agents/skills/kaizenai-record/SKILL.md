---
name: kaizenai-record
description: Record real measured benchmark numbers, multi-hardware concurrency/prefill sweeps, and model capabilities in kaizenai-bench.json and submit merged or pre-merge runs to KaizenAI.
---

# KaizenAI Benchmark Recording Skill

Use this skill ONLY after running a real benchmark on actual hardware.

## Rules

1. **Never invent, estimate, or interpolate numbers.** Only record measured outputs (`decode`, `prefill`, `ttft_ms`, `ttft_p95_ms`, `acceptance_length`, `hardware`, `backend`, `quant`, `engine_version`, `commit_sha`, `ref`, `pr_url`).
2. **Never commit secrets.** Read your personal runner key from `$KAIZENAI_API_KEY` (`kza_...`).
3. **Prefer `recipe_slug` (`<project>/<recipe>`)** when known; otherwise supply catalog slugs `model`, `quant`, `hardware`, and `hardware_count`.
4. **Record full multi-hardware, concurrency (`1/4/8/16/32`), prefill depth (`8k/32k/64k/128k/256k`), capabilities, and backend support** whenever measured (the minimal single-run v1 flat format also remains supported).

## 1. Update the Repo Bench File (`kaizenai-bench.json`)

Before committing or opening a release/PR, write the measured numbers into `kaizenai-bench.json` (or `.kaizenai/bench.json`).

### Rich Multi-Hardware & Capabilities Schema (v2, Recommended)

```json
{
  "schema_version": 2,
  "recipe_slug": "project-slug/recipe-slug",
  "checkpoint": "Qwen/Qwen3-235B-A22B",
  "revision": "a1b2c3d4",
  "max_context": 262144,
  "drafter": "DFlash2",
  "drafting": "dflash2",
  "kv_cache_dtype": "fp8",
  "memory_floor_gb": 112,
  "capabilities": {
    "vision": true,
    "tools": true,
    "reasoning": true,
    "code": true,
    "structured_outputs": true,
    "prompt_cache": true
  },
  "support": [
    { "backend": "cuda", "status": "supported", "hardware": ["dgx-spark-1", "dgx-spark-2", "rtx-pro-6000"] },
    { "backend": "metal", "status": "experimental", "hardware": ["apple-silicon"] }
  ],
  "benchmarks": [
    {
      "hardware": "dgx-spark-gb10",
      "hardware_count": 1,
      "backend": "cuda",
      "engine_version": "v0.8.0",
      "drafting": "dflash2",
      "acceptance_length": 4.2,
      "context_capacity": 262144,
      "slots": 32,
      "rate_scope": "per-stream",
      "ttft_ms": 142,
      "ttft_p95_ms": 198,
      "decode": { "1": 68.3, "4": 54.1, "8": 46.2, "16": 38.0, "32": 29.4 },
      "prefill": { "8k": 4108, "32k": 4144, "64k": 4030, "128k": 3813, "256k": 4296 }
    },
    {
      "hardware": "dgx-spark-gb10",
      "hardware_count": 2,
      "backend": "cuda",
      "engine_version": "v0.8.0",
      "rate_scope": "per-stream",
      "decode": { "1": 102.4, "4": 84.0, "8": 71.5, "16": 58.2, "32": 44.8 },
      "prefill": { "8k": 7650, "32k": 7420, "64k": 7190, "128k": 6890, "256k": 6610 }
    }
  ],
  "commit_sha": "a1b2c3d4e5f6",
  "ref": "refs/heads/main",
  "repo": "owner/repo",
  "trigger": "pr_merge",
  "notes": "Measured on 1x & 2x DGX Spark, cold cache"
}
```

Supported capability flags (or `tags[]` array): `vision`, `audio`, `video`, `tools`, `reasoning`, `code`, `chat`, `structured_outputs`, `prompt_cache`, `logprobs`.
Supported backends: `cuda`, `metal`, `hip`, `rocm`, `vulkan`, `mlx`, `cpu`.
Supported `rate_scope`: `per-stream` (default) or `aggregate`.

### Minimal Single-Run Format (v1, Backwards Compatible)

```json
{
  "recipe_slug": "project-slug/recipe-slug",
  "decode_tok_s": 148.6,
  "prefill_tok_s": 3920.0,
  "concurrency": 1,
  "commit_sha": "a1b2c3d4e5f6",
  "ref": "refs/heads/main",
  "repo": "owner/repo",
  "trigger": "pr_merge",
  "engine_version": "v0.11.0",
  "notes": "Measured on 1x RTX PRO 6000, cold cache"
}
```

Or address the recipe by catalog target (`model`, `quant`, `hardware`, `hardware_count`) instead of `recipe_slug`.

## 2. Post to KaizenAI

### Merged Release / Main Branch Run

```bash
curl --fail-with-body -sS -X POST "https://kaizenai.codes/api/core/v1/ingest/runner" \
  -H "Authorization: Bearer $KAIZENAI_API_KEY" \
  -H "Content-Type: application/json" \
  --data-binary @kaizenai-bench.json
```

### Pre-Merge / Unverified Run (Before PR Merge)

Set `"pre_merge": true` and include `"pr_url"` so every recorded run is marked **Unconfirmed (Pre-merge)** and linked to the open PR:

```bash
curl --fail-with-body -sS -X POST "https://kaizenai.codes/api/core/v1/ingest/runner" \
  -H "Authorization: Bearer $KAIZENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "schema_version": 2,
    "recipe_slug": "project-slug/recipe-slug",
    "benchmarks": [
      {
        "hardware": "rtx-pro-6000",
        "hardware_count": 1,
        "backend": "cuda",
        "decode": { "1": 148.6, "4": 122.4, "8": 98.1 },
        "prefill": { "8k": 3920, "32k": 3810, "64k": 3690 }
      }
    ],
    "commit_sha": "'"$(git rev-parse HEAD)"'",
    "ref": "'"$(git rev-parse --abbrev-ref HEAD)"'",
    "repo": "owner/repo",
    "pre_merge": true,
    "pr_url": "https://github.com/owner/repo/pull/123",
    "engine_version": "v0.11.0",
    "notes": "Pre-merge branch run"
  }'
```

## 3. Verify and Report Links

Confirm the HTTP status is `200` (or `201`) and report these fields from the JSON response (`data`):

- `data.recipe_url` — public recipe, capabilities, matrices & improvement history page
- `data.card_image_url` — 1200x630 Share Card PNG for X / PR comments
- `data.dashboard_url` — account dashboard
- `data.runs_recorded` — total hardware × concurrency runs appended
- `data.hardware_targets` — list of hardware setups recorded
