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
  A call with 4,096 or more rows (a prefill of 256 or more tokens) reads its unique
  rows on 16 threads, so many page reads are in flight at once.
- **LatentMoE**: a down-projection to 1,536 values, 16 of 512 routed experts with a
  clamped SwiGLU (limit 10), the shared expert and the up-projection. The router uses
  sigmoid scores with a bias, normalizes the top 16 and scales them by 3.998.
- **Head**: the language-model head runs in FP32 (`enable_lm_head_fp32`).
- **Prefill**: text inputs of 160 tokens or more run layer by layer in blocks of up to
  32,768 tokens. Each expert layer is read whole into a layer buffer (2.04 GB) while the
  previous layer computes, so at most two layer buffers exist; the decode slots are
  released meanwhile. The routed experts of up to 4,096 tokens run as two `gather_qmm`
  calls. Sliding-window layers score each block of 64 queries only against the keys it
  can see. With **Batch expert calculations** off, each layer's experts stay pinned in
  the slot pool instead.
- **Decode**: each token's experts start computing as soon as they are in memory while
  the others are read (**Compute experts as they load**).
- **Conversation format**: the bundled chat template. Thinking off sends
  `reasoning_effort=no_think`; thinking on sends `high`. Whallm never sends `max`.
  Tool calls use the template's `<tool_calls:opensource>` markup.
- **Prompt cache**: a text prompt that starts with a stored prompt processes only the
  new tokens. An entry holds each layer's cache: the last 511 rows of a sliding-window
  layer, and every row, indexer key and group key of a sparse layer. Because
  sliding-window layers drop older rows, an entry cannot be shortened: it is used only
  when the new prompt begins with all of its tokens. The template renders an earlier
  assistant turn the same way as the generation prompt, so the next request of a tool
  loop starts with the stored prompt. Two entries are kept by default.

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
- No DFly2 speculative decoding, approximate mode, video, audio or documents.
- Engram rows are read from SSD as needed. Long inputs may be limited by these reads.
- Image prompts use chunked prefill, not layer-major prefill.

## Validation

`runtime/tests/test_hy4.py` compares the runtime with independent reimplementations of
the reference equations on a small random model (FP32):

- full forward, cached chunks crossing the sliding window and the sparse-attention
  threshold, sliding-window query blocks shorter than the window, single-token decode,
  and layer-major prefill with pinned slots and with whole-layer `gather_qmm` batches;
- Engram hashing and n-grams against reference loops, and installed table reads,
  single-threaded and parallel;
- prompt-cache copies and snapshots, restored and continued (also through the disk
  encoding) against the reference;
- the expert blob layout, BF16 slot views, and layer-buffer views against each expert's slot;
- prompt rendering, tool-call parsing and streaming with the real tokenizer and template;
- image patches, resizing, position interpolation, the vision tower and merger, the 3D
  position layout from `get_rope_index`, media limits, and an image prompt prefilled in
  chunks then decoded, against a single full forward.

### Full-model smoke checks (2026-12-10)

The App's repacker installed the pinned checkpoint (63 files, 132,139,463,334 bytes),
and `dsv4-repack verify` passed. The checks below called `ModelRuntime` directly with
greedy sampling (temperature 0, seed 0) and 1,536 expert slots, starting with an empty
expert cache. They ran twice:

- **First run**: `ded828b` plus the uncommitted Hy4-flash changes, with
  `ready_expert_decode=false` and layer-major prefill from 1,024 tokens. The text cases ran
  in order in one process; the image cases ran in two later processes.
- **After tuning**: `cfc8144` plus the uncommitted tuning, with its defaults. All cases
  ran in order in one process.

Environment: M5 Pro, 48 GiB memory, macOS 27.2.1, MLX 0.32.2.

| Check | Prompt tokens | Result | First token (s): first run → tuned | Decode (tok/s): first run → tuned |
| --- | ---: | --- | ---: | ---: |
| English question | 37 | "The capital of France is Paris." | 3.5 → 3.0 | 5.1 → 6.6 |
| Chinese question | 29 | A correct one-sentence description of the Great Wall | 2.7 → 2.1 | 4.5 → 6.6 |
| Thinking on, 17 × 23 | 37 | Reasoning separated from the answer "391" | 3.2 → 2.7 | 5.0 → 6.8 |
| Tool call | 262 | `get_weather` with `{"city":"Paris","unit":"celsius"}` | 11.5 → 7.1 | 4.9 → 6.1 |
| Tool result | 302 | Answered from the result: 18 °C and cloudy | 13.7 → 7.0 | 4.8 → 6.4 |
| Recall from a long prompt | 3,945 | Found the planted word | 29.2 → 11.2 | 3.4 → 6.0 |
| Image: two color halves | 176 | "Red, blue." (left, right) | 9.4 → 7.2 | 4.5 → 6.5 |
| Image: two shapes | 192 | Green circle upper left, yellow square lower right | 8.9 → 7.7 | 5.2 → 6.7 |
| Image: 1024 × 768 text card | 833 | Read "WHALLM 4271" and the red border | 31.5 → 27.0 | 5.0 → 6.2 |

Both runs gave the same text and tool calls for every case. Peak MLX memory was 14.3 GiB
in the first run and 14.9 GiB after tuning; peak process memory 15.6 and 17.3 GiB.
For every text case, the streaming parser gave the same reasoning and content as the
full parse. These are single short runs, not benchmarks: they say nothing about general
quality, sustained speed, warm-cache speed or context lengths beyond about 4,000 tokens.

## Performance

[Benchmarks](../BENCHMARK.md#prefill-and-decode-tuning-2026-12-10) records the formal
before/after runs: on an M5 Pro, the first token of a 4,089-token prompt went from
28.5 to 11.6 seconds and of a 16,377-token prompt from 99 to 50 seconds; decode went
from about 4.8 to about 6 tokens per second. The changes:

- **Whole-layer prefill**: each expert layer is read once per 32,768-token block, the next
  layer while the current one computes, and its experts run as `gather_qmm` batches. At
  16,377 tokens this read 85.7 GB of experts instead of 271.6 GB, and expert read waits
  fell from 20.5 to 0.2 seconds.
- **Layer-major prefill from 160 tokens**, fixed by the model descriptor. Chunked
  prefill reads each layer's routed experts again for every 128-token chunk; from about
  200 tokens, reading each layer whole once was faster. Single runs with 8 output tokens:

  | Prompt tokens | Chunked: first token (s) | Layer-major: first token (s) |
  | ---: | ---: | ---: |
  | 121 | 5.1 | 6.9 |
  | 153 | 6.8 | 6.9 |
  | 217 | 7.9 | 7.0 |
  | 313 | 11.5 | 7.0 |
  | 761 | 24.0 | 7.1 |

  The 761-token runs gave identical text. Image prompts still use chunked prefill: the
  shared generation path does not run layer-major prefill for media.
- **Sliding-window blocks**: 64-query blocks cut sliding-window attention in a
  4,096-token prefill from 4.5 to 3.5 seconds.
- **Compute experts as they load** in decode: 5.32 → 6.47 tokens per second in one pair
  of runs with identical text.

Timing each sublayer of a 4,096-token prefill: MoE 5.1 s, sliding-window attention
3.5 s and sparse attention 1.6 s of 11.0 s. Before the 64-query blocks, a sliding-window
layer spent 37.6 ms per 1,024-token chunk; the scores alone took 15.7 ms in a separate
test with the same shapes. The rest is the layer's projections, norms and
hyper-connections. At 16,384 tokens the 12 sparse layers took a quarter of prefill
(12.7 of 51.7 s): they score every key and mask all but the 2,048 recalled ones.

Decode is limited by expert reads. With 1,536 slots, 35% of a token's 656 routed experts
are in memory after the first 32 tokens: each token reads about 425 experts (1.7 GB).
Reads and computation alternate layer by layer, because a layer's experts are known only
after its router runs. In a 48-token profile at 4,096 tokens, a token took 198 ms: 101 ms
waiting for reads, 60 ms waiting for the GPU at the routers, and 35 ms of other CPU work,
including about 13 ms of evaluation calls (one per expert, about 20 µs each in a separate
test). These did not help in single runs:

| Change | Result |
| --- | --- |
| 3,072 slots | 5.06 → 5.26 tokens per second |
| 8 read workers | 5.06 → 5.13 tokens per second |
| LRU eviction | 5.37 → 4.77 tokens per second (128 tokens) |
| Route-aware eviction | 392 instead of 425 reads per token, but 5.37 → 5.03 tokens per second |
| Predicting the next layer's experts | The next layer's router found 42% of that layer's 16 experts from this layer's router input, and 56% from the stream before the next attention (24 decode tokens) |
| `mx.compile` of norms, hyper-connections, rotary and router | With experts stubbed, 54.4 → 49.7 ms per token and the same tokens; not adopted |

With experts stubbed and one evaluation per token, the GPU took about 40 ms per token
for the rest of the model, which reads about 7.6 GB of resident weights.

### Agent loop (2026-12-12)

A user's opencode session on the first build took 126–384 seconds to the first token
per step, at 18,176–29,954 input tokens: every step processed the whole conversation
again, although each added only 0.5–3.8K tokens. [Benchmarks](../BENCHMARK.md#agent-loop-with-the-prompt-cache-2026-12-12)
records a script that replays such a session: about 19,600 tokens of system prompt
and tool definitions, then the model's own tool calls answered with this repository's
files.

- **Prompt cache**: from the second step, each step reused the previous request's
  tokens, including its output, and took 1.7–30 seconds to the first token instead of
  151–207 seconds with the cache off. 4,000–5,000 new tokens still took 20–30 seconds:
  from 160 new tokens, layer-major prefill reads every expert layer whole (85.7 GB).
- **Engram reads**: a cold prefill of the 19,641-token prompt spent 40–54 of 105–125
  seconds reading Engram rows. Each Engram layer looked up 314,240 rows (122,000
  unique, on 3.5 GB of pages; 7.6–7.9 GB was read from SSD), and a single gather
  waited for each absent page in turn, at about 0.5 GB/s. Asking for the pages first,
  or a few layers ahead, did not help. Gathering the unique rows on 16 threads read a
  cold layer in 0.8–1.3 seconds instead of 14.5–18.3, and the first step's time to the
  first token went from 99–111 to 68–74 seconds.

The first step of a new session still processes the whole system prompt: the prompt
cache only reuses a stored prompt that the new one begins with, and a new session's
first request differs from the last session's after the system prompt.

Possible follow-ups, not measured as changes: a prompt-cache checkpoint at the end of
the system prompt, so new sessions skip it; layer-major prefill for image prompts; a
gather kernel for sparse attention; and computing a layer's resident experts with one
`gather_qmm` from a single slot buffer.
