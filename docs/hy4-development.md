# Hy4-flash development status

**Preview.** Whallm installs Tencent Hy4-flash from a pinned community MLX 4-bit
quantization and runs it on the MLX runtime with text and still-image input. The
equations were checked against an independent reference on a small random model.
Full-model checks are listed under [Validation](#validation); they do not establish
model quality, speed or a usable 1M-token context.

## Pinned sources

- Request: [Whallm issue #22](https://github.com/yanun0323/Whallm/issues/22)
- Installed checkpoint: [`nace-ai/Hy4-flash-MLX-4bit`](https://huggingface.co/nace-ai/Hy4-flash-MLX-4bit)
  at revision `5f41b03efbd7b2c8ac82ae31834424770bb44d51`
- Text equations: the checkpoint's `hy_v4_flash.py` at the same revision (read, not executed)
- Image processor, vision tower and 3D positions: transformers PR
  [#50903](https://github.com/huggingface/transformers/pull/50903) at
  `48f7d0cadec76d64936a218bf2def615da3c7cf8` (`HYV4VLImageProcessorPil`,
  `HYV4VLVisionModel`, `get_rope_index`)
- Model ID: `hy4-flash`; model kind: `hy4-flash`; manifest format 5

The checkpoint was chosen among the public 4-bit Hy4-flash quantizations because it
keeps the vision tower and publishes its quality measurements. Those measurements are
the publisher's, not Whallm results: on 11 texts (5,621 scored tokens) it reports
0.113 KL and 90.5% top-1 agreement against the native model, for 131.20 GB of text
weights including Engram tables.

## Installed model

The App repacks byte ranges only; it does not requantize.

| Path | Contents |
| --- | --- |
| `experts/layer_00.bin` … `layer_40.bin` | 512 routed experts per layer, one 3,981,312-byte blob each |
| `engram/layer_{01,11,21,31}.{weight,scales,biases}.bin` | 4-bit Engram tables (group 32, 96 values per row) |
| `common.bin` | Every other text tensor, unchanged |
| `vision/model.safetensors` | The 441 BF16 `vit.*` tensors, unchanged |
| companions | `config.json`, generation and processor configs, tokenizer, template, `LICENSE`, `MODIFICATIONS.md` |

An expert blob holds the affine 4-bit weights, then the BF16 scales, then the BF16
biases (group 64). Within each part the gate, up and down projections are stored in
that order, so gate and up form one fused `gate_up` matrix. Backbone layer 0 is dense;
expert layer `i` is backbone layer `i + 1`. The DFly2 drafter (`model-dfly.safetensors`)
is not installed.

## Runtime

`runtime/deepseek_v4_ssd/hy4/` implements the model for MLX:

- **Attention**: MLA with the value and key up-projections absorbed into the query
  and output. The cache stores one 576-value row per token (normalized 512-value
  latent plus the 64-value rotated key). Sliding-window layers keep 511 rows. Sparse
  layers select key groups with the compressed indexer once a call has more than
  2,048 keys. Learnable sinks are applied.
- **Positions**: interleaved 3D M-RoPE. Text uses the same position on all three axes.
- **Hyper-connections** (4 streams) around every attention and MLP block, and a hyper head.
- **Engram**: four layers hash the last three tokens with the configured multipliers
  and read 4-bit rows from SSD. Image, video and pad tokens are excluded. Following
  Tencent's current `engram_fp8_embedding=false`, rows are not rounded through FP8.
- **LatentMoE**: a down-projection to 1,536 values, 16 of 512 routed experts with a
  clamped SwiGLU (limit 10), the shared expert and the up-projection. The router uses
  sigmoid scores with a bias, normalizes the top 16 and scales them by 3.998.
- **Head**: the language-model head runs in FP32 (`enable_lm_head_fp32`).
- **Prefill**: inputs of 1,024 tokens or more run layer by layer in blocks of up to
  4,096 tokens, so each layer's experts are read once per block.
- **Conversation format**: the bundled chat template. Thinking off sends
  `reasoning_effort=no_think`; thinking on sends `high`. Whallm never sends `max`.
  Tool calls use the template's `<tool_calls:opensource>` markup.

### Images

- PNG, JPEG and WebP still images. System messages cannot contain images (the
  template rejects them).
- Images are resized with the checkpoint's processor rules (bicubic, multiples of 32,
  at least 4,096 pixels) but to at most 1,048,576 pixels, Whallm's shared limit. The
  reference allows 4,194,304.
- An image of `h × w` 16-pixel patches becomes `(h/2) × (w/2 + 1)` tokens: one per 2×2
  block plus a newline at the end of each merged row, between the image start and end
  tokens. All images in a request may use up to 2,048 such tokens.
- The vision weights are loaded for each image request and released afterwards.
  Text-only requests do not load them.

## Differences from the reference

- Absorbed attention gives the same result in exact arithmetic but rounds differently in BF16.
- Engram rows are not rounded through FP8 (see above).
- Images are limited to 1,048,576 pixels instead of 4,194,304.
- No DFly2 speculative decoding, prompt cache, approximate mode, video, audio or documents.
- Engram rows are read from SSD as needed. Long inputs may be limited by these reads.

## Validation

`runtime/tests/test_hy4.py` compares the runtime with independent reimplementations of
the reference equations on a small random model (FP32):

- full forward, cached chunks crossing the sliding window and the sparse-attention
  threshold, single-token decode and layer-major prefill;
- Engram hashing and n-grams against reference loops, and installed table reads;
- the expert blob layout and BF16 slot views;
- prompt rendering, tool-call parsing and streaming with the real tokenizer and template;
- image patches, resizing, position interpolation, the vision tower and merger, the 3D
  position layout from `get_rope_index`, media limits, and an image prompt prefilled in
  chunks then decoded, against a single full forward.

### Full-model smoke checks (2026-12-10)

The App's repacker installed the pinned checkpoint (63 files, 132,139,463,334 bytes),
and `dsv4-repack verify` passed. The checks below called `ModelRuntime` directly with
greedy sampling (temperature 0, seed 0) and 1,536 expert slots. Each case ran in order in
one process, starting with an empty expert cache.

Environment: M5 Pro, 48 GiB memory, macOS 27.2.1, MLX 0.32.2. Code: `ded828b` plus the
uncommitted Hy4-flash changes.

| Check | Prompt tokens | Result | First token (s) | Decode (tok/s) |
| --- | ---: | --- | ---: | ---: |
| English question | 37 | "The capital of France is Paris." | 3.5 | 5.1 |
| Chinese question | 29 | A correct one-sentence description of the Great Wall | 2.7 | 4.5 |
| Thinking on, 17 × 23 | 37 | Reasoning separated from the answer "391" | 3.2 | 5.0 |
| Tool call | 262 | `get_weather` with `{"city":"Paris","unit":"celsius"}` | 11.5 | 4.9 |
| Tool result | 302 | Answered from the result: 18 °C and cloudy | 13.7 | 4.8 |
| Recall from a long prompt (layer-major prefill) | 3,945 | Found the planted word | 29.2 | 3.4 |
| Image: two color halves | 176 | "Red, blue." (left, right) | 9.4 | 4.5 |
| Image: two shapes | 192 | Green circle upper left, yellow square lower right | 8.9 | 5.2 |
| Image: 1024 × 768 text card | 833 | Read "WHALLM 4271" and the red border | 31.5 | 5.0 |

Peak MLX memory was 14.3 GiB, and peak process memory 15.6 GiB.
For every text case, the streaming parser gave the same reasoning and content as the
full parse. These are single short runs, not benchmarks: they say nothing about general
quality, sustained speed, warm-cache speed or context lengths beyond about 4,000 tokens.
