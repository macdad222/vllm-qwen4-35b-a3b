# Recipe: Serving Qwen4-35B-A3B on vLLM (2× RTX 5090, 1M context)

A production-tested recipe for serving `Qwen/Qwen4-35B-A3B-FP8` with vLLM on a
dual-consumer-GPU box, with real 1M-token context, MTP speculative decoding,
and nvfp4 KV cache. Verified working 2026-12-03.

## Why this model

Qwen4-35B-A3B is a sparse MoE: **35B total parameters, only ~3B active per
token**. That makes it unusually fast for its quality class on consumer
hardware — the kind of model that feels instant in a chat loop instead of
making you wait.

## Hardware

| Component | Spec |
|---|---|
| GPUs | 2× NVIDIA GeForce RTX 5090 (32 GB each), tensor-parallel = 2 |
| CPU | 48 cores |
| Total VRAM | 64 GB |

## Software

- **Engine:** vLLM (dev build `0.1.dev26393+gf247de72b`), container image
  `vllm/vllm-openai:qwen4`
- **Model:** `Qwen/Qwen4-35B-A3B-FP8` (FP8 weights)
- **Served name:** `Qwen4-35B-A3B`

## Launch

```bash
docker run -d --name vllm-qwen4 \
  --gpus '"device=0,1"' \
  -v $HF_HOME:/root/.cache/huggingface \
  -p 8000:8000 \
  vllm/vllm-openai:qwen4 \
  serve Qwen/Qwen4-35B-A3B-FP8 \
  --host 0.0.0.0 --port 8000 \
  --served-model-name Qwen4-35B-A3B \
  --api-key <your-…key> \
  --trust-remote-code \
  --tensor-parallel-size 2 \
  --max-model-len auto \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --disable-flashinfer-autotune \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

### Flag notes

- `--max-model-len auto` — vLLM reads the model card and allocates the full
  **1,048,576-token** context. The engine confirms it via
  `GET /v1/models` → `max_model_len: 1048576`. Max output: 131,072 tokens.
- `--kv-cache-dtype nvfp4` + `--attention-config.indexer_kv_dtype fp8` —
  4-bit KV cache is what makes 1M context fit in 64 GB of VRAM alongside FP8
  weights. This is the key trick.
- `--speculative-config` MTP — the model ships with Multi-Token-Prediction
  heads; drafting 3 tokens per step with
  `index_share_for_mtp_iteration: true` gives a large decode-speed boost.
- `--reasoning-parser qwen4` / `--tool-call-parser qwen4` — native reasoning
  and tool-call parsing (this is a reasoning model; responses stream a
  `reasoning` delta alongside `content`).
- `--enable-prefix-caching` — big win for agentic loops with repeated system
  prompts.

## Performance (measured, single stream)

### Decode (generation)

| Test | Tokens | Result |
|---|---|---|
| 1024-token generation (run A, temp 0.6) | 1024 | **263 tok/s**, TTFT 0.03 s (warm) |
| 1024-token generation (run B, temp 0.6) | 1024 | **266 tok/s** |
| 2048-token generation (temp 0.6) | 2048 | **273 tok/s** |
| Short non-stream probe | 105 | 338 tok/s end-to-end |

Sustained decode lands in the **~260–340 tok/s** range depending on length
and cache state. A 1000-token reply streams out in ~4 seconds.

### Prefill (prompt processing)

Measured with `max_tokens=1` and unique filler text (prefix caching
defeated), TTFT → prompt_tokens / TTFT:

| Prompt size | Prompt tokens | TTFT | Prefill speed |
|---|---|---|---|
| ~0.5K words | 4,546 | 0.25 s | **~18,000 tok/s** |
| ~2K words | 19,439 | 0.94 s | **~20,700 tok/s** |
| ~8K words | 80,746 | 3.99 s | **~20,200 tok/s** |
| ~24K words | 258,563 | 13.58 s | **~19,000 tok/s** |

Prefill holds **~19–21K tok/s** across the board — even a 258K-token prompt
fully processes in ~14 seconds, which is what makes the 1M context usable in
practice rather than theoretical.

### Notes

- Cold start with a long system prompt: TTFT ~1.6–2.5 s (prefill-bound).
- Token counts include reasoning tokens (the model thinks before answering).

## Wiring into LiteLLM (optional)

```yaml
model_name: Qwen4-35B-A3B-low
litellm_params:
  model: hosted_vllm/Qwen4-35B-A3B
  api_base: http://<engine-host>:8000/v1
  api_key: ***
  temperature: 0.6
  top_k: 20
  extra_body:
    reasoning_effort: low
model_info:
  max_input_tokens: 1048576
  max_output_tokens: 131072
```

## Verification checklist

1. `curl -H "Authorization: Bearer ***" http://<host>:8000/v1/models`
   → `max_model_len` should read `1048576`.
2. Send a streaming chat completion; confirm the response `model` field is
   `Qwen4-35B-A3B` (guard against silent proxy fallbacks).
3. Time a 1024-token generation; expect ≥250 tok/s on this hardware.
