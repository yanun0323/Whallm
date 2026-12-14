# Benchmark

User-provided v1.1.13 Swift1.5 Native measurements are listed first, followed by the Hy4-flash preview and its tuning runs. Qwen results from v1.1.12 and earlier used the previous MLX engine and remain historical reference observations. The datasets are not controlled comparisons between engines or versions.

## v1.1.13: Swift1.5 · Native engine

All rows below have a 512-token output limit and report 512 output tokens. Automatic cache sizing used 8,192 slots on these machines; fixed sizing used 2,089. Automatic sizing can choose a different size on another Mac or when less memory is free. The source does not record the prompt type, MTP or 8-bit settings, temperature, seed, cache state, complete hardware/software environment, source commit, raw runs or output token hashes. These are reference observations, not a controlled comparison with earlier versions.

**TTFT** is time to first token; **TPOT** is time per output token. **Prefill** and **Decode** are input and output tokens per second. **Total** is elapsed time; **Throughput** counts input plus output tokens per second. **Peak memory** is the reported process-memory peak, not Peak MLX or total Mac memory. The App samples physical footprint about every 10 ms; brief peaks may be missed. The source does not specify whether the measurement includes the App or only a standalone inference process.

### Separate 16K input / 512 output tables

The source’s quick summary and 16K tables show different peak-memory values; this table uses the more precise values from the 16K tables. Older Qwen and DeepSeek results remain below, with their original versions. These values differ from the 16K entries in the full length sweep; neither set is averaged or substituted for the other.

| Chip | Cache mode | Slots | Input / Output | TTFT | TPOT | Prefill (tok/s) | Decode (tok/s) | Total | Peak memory (GiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M2 Max | Auto | 8192 | 16K / 512 | 57.2s | 52ms | 286.4 | 19.4 | 1m24s | 31.71 |
| M2 Max | Fixed | 2089 | 16K / 512 | 56.6s | 60ms | 289.6 | 16.5 | 1m27s | 16.99 |
| M5 Pro | Auto | 8192 | 16K / 512 | 31.4s | 39ms | 521.1 | 25.6 | 51.4s | 31.11 |
| M5 Pro | Fixed | 2089 | 16K / 512 | 30.6s | 46ms | 536.0 | 21.7 | 54.1s | 16.25 |

### M2 Max · Auto · Full length sweep

| Model | Slots | Output limit | Input / Output | TTFT | TPOT | Prefill (tok/s) | Decode (tok/s) | Total | Throughput (tok/s) | Peak memory (GiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Swift1.5 | 8192 | 512 | 4096 / 512 | 13.6s | 48ms | 302.0 | 20.9 | 38s | 121.1 | 29.94 |
| Swift1.5 | 8192 | 512 | 8192 / 512 | 27.4s | 48ms | 298.8 | 20.8 | 52s | 167.5 | 30.39 |
| Swift1.5 | 8192 | 512 | 16384 / 512 | 56.8s | 51ms | 288.6 | 19.5 | 1m23s | 203.6 | 31.27 |
| Swift1.5 | 8192 | 512 | 32768 / 512 | 2m3s | 55ms | 266.1 | 18.3 | 2m31s | 220.2 | 32.30 |
| Swift1.5 | 8192 | 512 | 65536 / 512 | 4m45s | 60ms | 230.3 | 16.8 | 5m15s | 209.7 | 34.45 |

### M2 Max · Fixed · Full length sweep

| Model | Slots | Output limit | Input / Output | TTFT | TPOT | Prefill (tok/s) | Decode (tok/s) | Total | Throughput (tok/s) | Peak memory (GiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Swift1.5 | 2089 | 512 | 4096 / 512 | 13.7s | 57ms | 299.3 | 17.5 | 42.8s | 107.6 | 15.17 |
| Swift1.5 | 2089 | 512 | 8192 / 512 | 27.3s | 57ms | 300.0 | 17.5 | 56.5s | 154.0 | 15.63 |
| Swift1.5 | 2089 | 512 | 16384 / 512 | 56.5s | 60ms | 290.2 | 16.6 | 1m27s | 193.6 | 16.50 |
| Swift1.5 | 2089 | 512 | 32768 / 512 | 2m2s | 62ms | 269.0 | 16.2 | 2m33s | 217.0 | 17.61 |

### M5 Pro · Auto · Full length sweep

| Model | Slots | Output limit | Input / Output | TTFT | TPOT | Prefill (tok/s) | Decode (tok/s) | Total | Throughput (tok/s) | Peak memory (GiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Swift1.5 | 8192 | 512 | 1024 / 512 | 5.2s | 35ms | 197.6 | 28.6 | 23s | 66.7 | 29.44 |
| Swift1.5 | 8192 | 512 | 4096 / 512 | 8.4s | 38ms | 489.6 | 26.6 | 27.6s | 166.9 | 29.84 |
| Swift1.5 | 8192 | 512 | 8192 / 512 | 15.9s | 37ms | 515.9 | 26.9 | 34.9s | 249.6 | 30.23 |
| Swift1.5 | 8192 | 512 | 16384 / 512 | 31.2s | 39ms | 525.7 | 25.6 | 51.1s | 330.6 | 31.06 |
| Swift1.5 | 8192 | 512 | 32768 / 512 | 1m5s | 39ms | 505.8 | 25.5 | 1m25s | 392.2 | 32.06 |

### M5 Pro · Fixed · Full length sweep

| Model | Slots | Output limit | Input / Output | TTFT | TPOT | Prefill (tok/s) | Decode (tok/s) | Total | Throughput (tok/s) | Peak memory (GiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Swift1.5 | 2089 | 512 | 1024 / 512 | 5.4s | 41ms | 188.9 | 24.3 | 26.5s | 58.1 | 14.60 |
| Swift1.5 | 2089 | 512 | 4096 / 512 | 8.6s | 48ms | 475.9 | 20.7 | 33.3s | 138.3 | 15.01 |
| Swift1.5 | 2089 | 512 | 8192 / 512 | 16.4s | 45ms | 499.7 | 22.0 | 39.6s | 219.8 | 15.41 |
| Swift1.5 | 2089 | 512 | 16384 / 512 | 31.8s | 51ms | 514.7 | 19.5 | 58.1s | 290.8 | 16.22 |
| Swift1.5 | 2089 | 512 | 32768 / 512 | 1m6s | 50ms | 492.8 | 19.9 | 1m32s | 361.1 | 17.26 |

## Hy4-flash preview · MLX engine (M5 Pro)

Recorded by the user with the built-in **Throughput** test on a local build of the change that adds Hy4-flash (based on `ded828b`). Machine: M5 Pro with 48 GiB memory, macOS 27.2.1. 1,537 slots is the default expert cache (5.7 GiB); other settings were not recorded. Slot count, output limit, temperature and seed are as displayed. Each row is a single run. The rows do not record the cache state, raw run artifacts or output token hashes. They are reference observations, not a controlled comparison with other models or engines.

| Model | Context | Slots | Output limit | Input / Output | TTFT | TPOT | PP tok/s | TG tok/s | Total | Throughput | Peak Memory | Temperature | Seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hy4-flash | Code | 1537 | 128 | 4096 / 128 | 58.1s | 0.3s | 70.5 | 3.7 | 1m32s | 45.9 | 15.68 GiB | 0.0 | 42 |
| Hy4-flash | Code | 1537 | 128 | 8192 / 128 | 1m31s | 0.3s | 90.3 | 3.7 | 2m5s | 66.3 | 16.22 GiB | 0.0 | 42 |
| Hy4-flash | Code | 1537 | 128 | 16384 / 128 | 2m26s | 0.3s | 112.4 | 3.9 | 2m59s | 92.4 | 17.17 GiB | 0.0 | 42 |

These rows predate the prefill and decode tuning below.

### Prefill and decode tuning (2026-12-10)

Measured with a script that calls `ModelRuntime` directly, not with the App's Throughput test, so the times are not comparable with the table above. Machine: M5 Pro with 48 GiB memory, macOS 27.2.1, MLX 0.32.2. **Before** is commit `cfc8144` with the settings the App then sent for Hy4-flash (`ready_expert_decode=false`, `batched_expert_prefill=false`). **After** is `cfc8144` plus the uncommitted tuning, with its defaults.

Workload: generated Python handler functions followed by "Summarize what this code does.", thinking off, temperature 0, seed 0 and 128 output tokens. Settings: 1,536 expert slots, 4 read workers, 2 prefetch read workers, LFU eviction, cached expert file reads. Each run was a new process with an empty expert cache. The macOS file cache was not cleared; runs went in table order. Each row is a single run.

| Code | Input / output | TTFT | Prefill (tok/s) | Decode (tok/s) | Total | Peak MLX | Expert reads in prefill |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 4,089 / 128 | 28.5s | 143.3 | 4.88 | 54.6s | 13.94 GiB | 76.2 GB |
| After | 4,089 / 128 | 11.6s | 351.9 | 6.19 | 32.1s | 13.34 GiB | 85.8 GB |
| Before | 16,377 / 128 | 1m39s | 165.7 | 4.71 | 2m6s | 15.27 GiB | 271.6 GB |
| After | 16,377 / 128 | 49.7s | 329.3 | 5.79 | 1m12s | 14.11 GiB | 85.7 GB |

SHA-256 of the output text:

- 4,089 tokens: before `b45c0bf88d48f19ad21bd1d61f0af571ffc89b8cb353918c7d68ed61b11158d1`, after `7eef08592f27099db71eb81363458a8ab6e33771367687a77d1ff2161edeaf0e`
- 16,377 tokens: before `77399a22dbff73cb09798a22d4c212596bb83b1344b370938164225bb5beaad8`, after `bbc1dafbc52351b5f50603c85df2116e7d3a65619d366247b97f941904f2a7d0`

The outputs differ in single near-tie words (for example "that key" and "the key"), from BF16 rounding in different kernels; the content is the same. With 64 output tokens at 4,089 input tokens, prefill with and without batched experts gave identical text. Decode speed varied by up to about 20% between runs of the same code, with the file cache state. See the [Hy4-flash development status](docs/hy4-development.md) for the changes, the functional checks and what limits decode.

### Agent loop with the prompt cache (2026-12-12)

A script that calls `ModelRuntime` directly replays an opencode-like session. The system message holds about 46,000 characters of an agent prompt and this repository's documentation; ten tool definitions follow (read, list, grep, glob and six others that return a refusal). The user asks how Hy4-flash parses tool calls while streaming. The model's tool calls are answered with this repository's files, for six steps. Machine: M5 Pro with 48 GiB memory, macOS 27.2.1, MLX 0.32.2. Code: the commit that adds this section, measured before it was committed. The session and the cache-off requests read Engram rows on one thread, as at `830abdc`; the parallel Engram gather was added after them. Settings: thinking off, temperature 0, seed 0, up to 400 output tokens, 1,536 expert slots, 4 read workers, 2 prefetch read workers, LFU eviction, cached expert file reads, in-memory prompt cache with 2 entries and 8 GiB. Each run is a new process with an empty expert and prompt cache. Each row is a single run.

The session, file cache not cleared beforehand:

| Step | Input tokens | Reused from the prompt cache | TTFT | Output tokens | Decode (tok/s) | Step | Tool calls |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 19,641 | 0 | 1m53s | 36 | 5.21 | 2m0s | read `hy4/codec.py` |
| 2 | 23,848 | 19,677 | 21.7s | 46 | 4.69 | 31.3s | grep for the stream parser |
| 3 | 25,848 | 23,894 | 13.1s | 174 | 5.58 | 44.1s | four reads in `server.py`, `model_support/hy4.py`, `tool_codec.py` |
| 4 | 30,892 | 26,022 | 28.2s | 56 | 5.48 | 38.2s | grep in `server.py` |
| 5 | 30,962 | 30,948 | 1.7s | 54 | 5.35 | 11.6s | grep in `runtime/deepseek_v4_ssd` |
| 6 | 31,538 | 31,016 | 8.1s | 44 | 5.44 | 16.0s | read in `server.py` |

Peak MLX memory was 16.31 GiB. SHA-256 of each step's parsed tool calls (compact JSON of name and arguments):

1. `6e894bde2fcd931085edcada3e36176ae389a259514ed2449c07f75f4540ae75`
2. `af65aa079978487427f686963ef69af6ae071cbf54c2316db614f1f200fa2aa0`
3. `8a488da2681a7e6c90a36d7ce3d6afce76795cd204aec2f880f1f8ca85df6b0f`
4. `1f48c21eabb42a9f2adf1c998689c877ca7e28346f888228933b3273bde2008f`
5. `63367218790195ce972d61642c029f086d225de73175f8a72ae7cac7600c34a9`
6. `9ce4a88054777eaac8e00749939c6adf3669ac4904a9b4f9955c337b34c6d2ba`

The same requests with the prompt cache off (`prompt_cache_entries=0`), each generating one token, in one process: step 1 2m1s, step 2 2m31s, step 4 3m27s, step 6 3m11s.

Engram row gathers, serial (as at `830abdc`) and on 16 threads (as committed), replaying steps 1–4 with one output token each. Runs alternated, and each started after reading all 41 expert files (84 GB) to push Engram pages out of the file cache:

| Run | Step 1 (19,641 new tokens) | Step 2 (4,206) | Step 3 (2,000) | Step 4 (5,043) |
| --- | ---: | ---: | ---: | ---: |
| Serial | 1m39s | 19.5s | 11.4s | 26.2s |
| 16 threads | 1m8s | 22.0s | 12.1s | 29.5s |
| Serial | 1m51s | 22.2s | 12.5s | 29.5s |
| 16 threads | 1m14s | 24.7s | 12.4s | 30.1s |

These are observations from one session, not a benchmark of agent workloads: the prompt, tools and answers are one example, and the user's opencode session differed. Timing the cold prefill's parts gave 40–54 seconds of Engram reads in 105–125 seconds; the [Hy4-flash development status](docs/hy4-development.md#agent-loop-2026-12-12) has the breakdown.

## DeepSeek V4.1 Native observations

Retained from the README. The original summary did not record a source commit, exact build, complete configuration, raw runs or output token hashes. These are reference observations, not a new formal performance result.

Measured on M2 Max with 64 GiB and the file cache emptied first: Whallm read a 3,000-token Code prompt at about 70 tok/s and a 16,000-token one at about 140 tok/s. Without DSpark, it wrote about 3.4 tok/s. DSpark's speed has not been measured again since the latest speed-ups. With greedy sampling, the output matched the old MLX engine. Quality, inputs longer than 16,000 tokens and M5 have not been tested.

## v1.1.12: Qwen models with MTP and 8-bit resident weights (M5 Pro, M2 Max)

Recorded by the user with the built-in **Throughput** test on v1.1.12, with MTP and **Use 8-bit resident weights** on. Slot count, output limit, temperature and seed are as displayed. These rows do not include a source commit, full configuration, cache state, raw run artifact or output token hash. Treat them as reference observations, not a controlled comparison with other versions.

### M5 Pro

| Model | Context | Slots | Output limit | Input / Output | TTFT (ms) | TPOT (ms) | PP tok/s | TG tok/s | Total (s) | Throughput | Peak Memory | Temperature | Seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Swift1.5-Qwen3.8-Flash-Next | Code | 2089 | 512 | 4096 / 512 | 6976.5 | 51.4 | 587.1 | 19.4 | 33.3 | 138.5 | 13.13 GiB | 0.0 | 42 |
| Swift1.5-Qwen3.8-Flash-Next | Code | 2089 | 512 | 8192 / 512 | 13911.4 | 50.5 | 588.9 | 19.8 | 39.7 | 219.2 | 13.86 GiB | 0.0 | 42 |
| Swift1.5-Qwen3.8-Flash-Next | Code | 2089 | 512 | 16384 / 512 | 29654.2 | 53.7 | 552.5 | 18.6 | 57.1 | 296.0 | 14.29 GiB | 0.0 | 42 |

### M2 Max

| Model | Context | Slots | Output limit | Input / Output | TTFT (ms) | TPOT (ms) | PP tok/s | TG tok/s | Total (s) | Throughput | Peak Memory | Temperature | Seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Swift1.5-Qwen3.8-Flash-Next | Code | 2089 | 512 | 4096 / 512 | 15151.2 | 66.8 | 270.3 | 15.0 | 49.3 | 93.4 | 13.15 GiB | 0.0 | 42 |
| Swift1.5-Qwen3.8-Flash-Next | Code | 2089 | 512 | 8192 / 512 | 30693.5 | 63.5 | 266.9 | 15.8 | 63.2 | 137.8 | 13.84 GiB | 0.0 | 42 |
| Swift1.5-Qwen3.8-Flash-Next | Code | 2089 | 512 | 16384 / 512 | 65538.0 | 68.0 | 250.0 | 14.7 | 100.3 | 168.5 | 14.42 GiB | 0.0 | 42 |
| Qwen3.8-Flash-Next | Code | 2089 | 128 | 4096 / 128 | 15019.1 | 66.4 | 272.7 | 15.1 | 23.5 | 180.1 | 12.58 GiB | 0.0 | 42 |
| Qwen3.8-Flash-Next | Code | 2089 | 128 | 8192 / 128 | 30346.1 | 58.3 | 270.0 | 17.2 | 37.8 | 220.4 | 13.15 GiB | 0.0 | 42 |
| Qwen3.8-Flash-Next | Code | 2089 | 128 | 16384 / 128 | 64771.4 | 69.6 | 253.0 | 14.4 | 73.6 | 224.3 | 14.05 GiB | 0.0 | 42 |

## v1.1.11: both Qwen models with MTP (M5 Pro)

Recorded by the user with the v1.1.11 App's built-in **Throughput** test on an M5 Pro, with MTP on. Slot count, output limit, temperature and seed are as displayed. These rows do not include a source commit, full configuration, cache state, raw run artifact or output token hash. Treat them as reference observations, not a controlled comparison with other versions.

| Model | Context | Slots | Output limit | Input / Output | TTFT (ms) | TPOT (ms) | PP tok/s | TG tok/s | Total (s) | Throughput | Peak Memory | Temperature | Seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3.8-Flash-Next | Code | 2089 | 128 | 4096 / 128 | 8456.6 | 66.7 | 484.4 | 15.0 | 16.9 | 249.4 | 16.58 GiB | 0.0 | 42 |
| Qwen3.8-Flash-Next | Code | 2089 | 128 | 8192 / 128 | 14968.3 | 58.1 | 547.3 | 17.2 | 22.4 | 372.2 | 17.41 GiB | 0.0 | 42 |
| Qwen3.8-Flash-Next | Code | 2089 | 128 | 16384 / 128 | 32572.7 | 66.7 | 503.0 | 15.0 | 41.1 | 402.2 | 18.38 GiB | 0.0 | 42 |
| Swift1.5-Qwen3.8-Flash-Next | Code | 2089 | 128 | 4096 / 128 | 7140.3 | 68.3 | 573.6 | 14.6 | 15.8 | 267.0 | 16.93 GiB | 0.0 | 42 |
| Swift1.5-Qwen3.8-Flash-Next | Code | 2089 | 128 | 8192 / 128 | 13357.9 | 57.2 | 613.3 | 17.5 | 20.6 | 403.4 | 17.83 GiB | 0.0 | 42 |
| Swift1.5-Qwen3.8-Flash-Next | Code | 2089 | 128 | 16384 / 128 | 28679.3 | 66.9 | 571.3 | 14.9 | 37.2 | 444.1 | 18.81 GiB | 0.0 | 42 |

## v1.1.11: M5 Pro · Swift1.5 image prompts with MTP

Historical MLX-engine results retained from the README, not measurements of the current Native engine. The README did not include a source commit, full environment, raw runs or output token hashes; these remain reference observations, not reproducible performance validation.

Measured on 1.1.11 with a 160-token answer, temperature 0, Prompt Cache off and 3,084 expert slots (7.5 GiB). Each number is the middle result of 3 runs. Draft acceptance is the share of MTP's guesses that the model kept.

| Image | Image tokens | Input tokens | MTP | Decode (tok/s) | First token (s) | Draft acceptance |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| House drawing | 384 | 404 | Off | 12.31 | 3.78 | — |
| House drawing | 384 | 404 | On | 17.13 | 3.56 | 67% |
| Bar chart | 256 | 281 | Off | 11.92 | 3.19 | — |
| Bar chart | 256 | 281 | On | 17.07 | 3.09 | 74% |

With MTP on, answers came 1.38× and 1.43× as fast, and the first token came slightly sooner.

## Swift1.5 Qwen3.8 Flash Next

These retained M5 Pro rows record the displayed workload, slot count, output limit,
temperature and seed. They do not include a source commit, full environment and
configuration, cache state, raw run artifact or output token hash. Treat them as
reference observations, not reproducible release validation or evidence of a
speedup over another model or version.

### M5 Pro, v1.1.10 (2026-10-09)

Recorded with the v1.1.10 App's built-in **Throughput** test, after Qwen tuning
became fixed values and MTP became on by default. Slot count, output limit,
temperature and seed are as displayed. The same evidence gaps apply.

| Model | Context | Slots | Output limit | Input / Output | TTFT (ms) | TPOT (ms) | PP tok/s | TG tok/s | Total (s) | Throughput | Peak Memory | Temperature | Seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Swift1.5-Qwen3.8-Flash-Next | Code | 2089 | 128 | 4096 / 128 | 7188.6 | 74.3 | 569.8 | 13.5 | 16.6 | 254.0 | 16.71 GiB | 0.0 | 42 |
| Swift1.5-Qwen3.8-Flash-Next | Code | 2089 | 128 | 8192 / 128 | 13509.5 | 63.1 | 606.4 | 15.8 | 21.5 | 386.4 | 17.60 GiB | 0.0 | 42 |
| Swift1.5-Qwen3.8-Flash-Next | Code | 2089 | 128 | 16384 / 128 | 32737.4 | 76.1 | 500.5 | 13.1 | 42.4 | 389.3 | 18.59 GiB | 0.0 | 42 |

### M5 Pro, earlier run

| Model | Context | Slots | Output limit | Input / Output | TTFT (ms) | TPOT (ms) | PP tok/s | TG tok/s | Total (s) | Throughput | Peak Memory | Temperature | Seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| swift1.5-qwen3.8-flash-next-mxfp4 | Code | 3084 | 128 | 1024 / 128 | 7208.6 | 96.3 | 142.1 | 10.4 | 19.4 | 59.2 | 17.57 GiB | 0.0 | 42 |
| swift1.5-qwen3.8-flash-next-mxfp4 | Code | 3084 | 128 | 4096 / 128 | 26232.5 | 93.6 | 156.1 | 10.7 | 38.1 | 110.8 | 17.64 GiB | 0.0 | 42 |
| swift1.5-qwen3.8-flash-next-mxfp4 | Code | 3084 | 128 | 8192 / 128 | 50188.0 | 95.5 | 163.2 | 10.5 | 62.3 | 133.5 | 17.92 GiB | 0.0 | 42 |
| swift1.5-qwen3.8-flash-next-mxfp4 | Code | 3084 | 128 | 16384 / 128 | 104258.4 | 111.3 | 157.1 | 9.0 | 118.4 | 139.5 | 18.37 GiB | 0.0 | 42 |

## Historical PR measurements: DeepSeek V4.1 prefill on M5 Max

The following measurements were supplied by the author of [PR #11](https://github.com/yanun0323/Whallm/pull/11).
They describe the pre-merge implementation, not the merged `develop` runtime.
The merge retains request-scoped buffer cleanup and the DSpark/CED restriction
from `develop`; no full-model performance or memory measurement was rerun during
integration. The uncommitted source and truncated output hashes below limit
reproducibility; do not treat these rows as current release validation.

These rows were measured on 2026-09-17 from the source tree at commit
`7887a15` plus the uncommitted V4.1 prefill changes (region-major contiguous
expert layer buffers, pooled layer buffers, attention chunks with the MoE
batched over 4,096 tokens, and layer-major prefill with next-layer prefetch on
by default). The runtime ran from a Python 3.13.14 virtual environment with
MLX 0.32.2, not from the packaged App, through the same `run_trial` function as
the built-in **Throughput** benchmark.

Environment: MacBook Pro, Apple M5 Max, 128 GB unified memory, macOS 27.0,
internal SSD (about 13 GB/s for expert reads with the page cache bypassed).
Workload: **Code** context, output limit **128 tokens**, one run per row.
Configuration: 4,608 slots, LRU expert eviction, bf16 KV cache, 100 GiB memory
limit, 4 read workers, 2 prefetch read workers, prompt cache off, DSpark off.
Cache state: the expert slot cache is released at the start of every
layer-major prefill and prefill reads bypass the page cache, so prefill rows
do not depend on earlier runs; decode starts with an empty slot cache. Output
hashes are the first 16 hex digits of the SHA-256 over the generated token ids.

| Input tokens | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Peak MLX (GiB) | Expert bytes read | Output hash |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1024 | 27129 | 37.8 | 4.03 | 92.60 | 383 GB | 98b10a8ed5f8acf6 |
| 4096 | 34126 | 120.1 | 3.74 | 92.67 | 415 GB | bb2be29d9724a930 |
| 8192 | 51023 | 160.5 | 4.15 | 92.77 | 383 GB | 09a7a573f977090c |
| 16384 | 103425 | 158.4 | 4.09 | 92.97 | 383 GB | 104ced323450be0a |

Expert bytes read cover prefill and decode; every layer-major prefill reads the
complete 289 GB expert set once. Peak MLX memory is set by the 4,608 slots that
decode refills after each prefill.

Control rows from the same harness and machine with the v1.1.7 runtime
(token-major V4.1 prefill, the previous default), same configuration:

| Input tokens | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Peak MLX (GiB) | Expert bytes read | Output hash |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1024 | 53938 | 19.0 | 4.20 | 92.60 | 506 GB | f623db1be43cfd08 |
| 4096 | 88111 | 46.5 | 4.10 | 92.68 | 738 GB | 7fd55b255f3b160d |

For reference, the v1.1.7 App's Throughput benchmark on this Mac with the same
settings reported TTFT 51672 ms (19.8 tok/s), 98919 ms (41.4 tok/s),
219828 ms (37.3 tok/s), and 472847 ms (34.6 tok/s) for 1,024, 4,096, 8,192,
and 16,384 input tokens. Those App rows were not produced by this harness, so
their commit and cache state are not recorded here.

DSpark rows from the same harness and configuration with DSpark enabled
(768 DSpark slots, confidence threshold 0.6). Decode counts accepted draft
tokens as generated tokens, so it is not comparable with the rows above. The
control row uses the previous token-major prefill, which DSpark required before
this change:

| Prefill | Input tokens | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Peak MLX (GiB) | Expert bytes read | Output hash |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| layer-major | 1024 | 23186 | 44.2 | 3.89 | 93.58 | 382 GB | b1f87721338c7e39 |
| layer-major | 4096 | 33614 | 121.9 | 5.20 | 96.05 | 419 GB | 3da271deec0f6e61 |
| token-major (control) | 1024 | 44091 | 23.2 | 4.65 | 95.87 | 477 GB | de4d738a8356a3ff |

## Qwen MTP draft context and rewind (2026-09-29)

Historical source comparison of `ba9e126` against `35ae599` with four MTP changes. First, the
native draft layer's attention cache is filled from the whole prompt after layer-major
Prefill. Previously it received only the last `mtp_slots // 10` positions, 3-4 tokens
at default budgets. Second, that fill reads the draft layer's experts once into a
whole-layer buffer. Third, grouped expert Prefill is no longer disabled with MTP.
Fourth, rejected drafts roll back without replaying accepted tokens through the MoE:
attention layers trim the verified cache, and linear-attention layers rerun only PLE
and the Gated DeltaNet mixer on captured verification inputs. The installed model,
sampling, and MTP-off paths are unchanged.

These measurements predate the correction that makes `eval_prompt_cache` wait for
Qwen's recurrent, convolution, and N-gram arrays. Previously, rejected-draft rewind
could defer linear-attention calculations until the next forward pass, understating
its recorded `replay_seconds`. The table remains a historical end-to-end result,
not a measurement of the corrected source. No corrected full-model timings have
been recorded here.

Environment: Apple M4 Max, 36 GB, macOS 27.0.1, Python 3.14.7, MLX 0.32.2, mlx-lm
0.31.3. Direct runtime harness, not the App or HTTP server. Workload: bundled Code or
Novel context, 4,096 input tokens, 256 output tokens, greedy seed 42, top-p 1,
top-k 0. Each run used one request in a fresh process with empty expert slots and Prompt
Cache off. Runs were interleaved A/B/B/A; the OS page cache was not purged.
Settings: 7.5 GiB main expert cache, LFU, 16 read workers, 1,024-token batched
layer-major Prefill, 30 GiB MLX limit. MTP runs used a 1.3 GiB MTP cache, 2 draft
tokens, and a zero-acceptance limit of 32. Each cell lists two runs.

| Workload | Configuration | Decode tok/s, `ba9e126` | Decode tok/s, changed | TTFT s, `ba9e126` | TTFT s, changed | MTP acceptance |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Code | MTP off | 8.04 / 8.59 | 8.14 / 8.54 | 26.4 / 26.0 | 26.1 / 26.4 | - |
| Code | MTP on | 7.38 / 7.42 | 9.87 / 9.90 | 25.3 / 25.2 | 21.5 / 21.5 | 64.9% -> 80.9% |
| Novel | MTP on | 5.77 / 5.79 | 8.37 / 8.27 | 32.2 / 24.7 | 21.4 / 29.5 | 34.8% -> 42.5% |
| Novel | MTP off | - | 9.66 / 9.74 | - | 20.5 / 28.1 | - |

MTP-off output tokens are identical before and after the change. MTP-on outputs are
stable within each version but differ from MTP-off output starting at the second
token. At that position the three largest target logits fall within one bf16 step
(17.375, 17.25, 17.25), and the verification batch shape changes the argmax. The
unchanged source shows the same behavior. With these changes, MTP improved Code decode
by 18.5% over MTP off, but slowed Novel by 14%. The App's 2-draft / 2-zero-round
strategy switched MTP off after the first two Code rounds in one run, at 8.06 tok/s.
A rate-aware fallback remains open. Novel TTFT varied by 8-10 s in both versions
with uncontrolled OS cache state. No swap activity occurred, and the sampled peak
process footprint was 19.6 GiB with MTP and 18.4 GiB without.

A decode-time prefetch of experts predicted by the next layer's router was rejected.
On this SSD, one 2.6 MB expert read takes about 0.65 ms, and four concurrent reads take
about 1.95 ms. Decode is therefore bandwidth-bound, so mispredicted reads delayed
demand reads. Prefetching the top 4, 6, 10, or 16 experts reduced Code decode to 7.52,
7.34, 7.15, and 6.30 tok/s. Output tokens were unchanged.

## Runtime profiling

For opt-in Qwen phase, 48-layer and component metrics, see
[Qwen runtime profiling](docs/qwen-runtime-profiling.md). Normal asynchronous
measurements and synchronized diagnostic spans are intentionally separate.

### Qwen resident-tail submission candidate: rejected, 2026-09-22

A separate candidate submitted the first ready expert immediately, coalesced
only the already-resident tail, and flushed pending work before every possible
expert-read wait. It did not change arithmetic, QMM shapes, routing, slot
protection or fences. This was not fixed-pair waiting or a grouped GPU kernel.
Using the refresh configuration below, normal uninstrumented A/B/B/A ran two
4096/128 requests per process. All eight outputs and integer expert counters
matched. Baseline runtime hash was `c14dc99194a7050d7cf249d63c4f1ed044774848191bf42fc71dc21015af0b81`;
candidate hash was `3804cecd4147f5ae78c16dd4fa048edd97699e213db5c855387584f28ab5d3dd`.

Second-request mean Decode **regressed from 13.287 to 13.864 s (+4.34%)**;
request time rose from 45.443 to 46.023 s (+1.28%). Both Decode pairs regressed;
first-request mean Decode also regressed 4.56%. System swapin/out deltas were
zero throughout and second-request Decode process-read spread was only
0.0122 GiB. Footprint remained about 17.49 GiB and MLX peak about 16.971 GiB.
Aggregate process CPU fell from 19.081 to 17.934 seconds during Decode, but
consumer-wait and route-materialization times increased: less CPU work did not
mean lower latency. These counters are not an additive causal breakdown.
Both sources passed 560 existing tests, plus ten applicable isolated contract
checks for the candidate. Submission-count reduction was checked in a small
real-MXFP4 fixture, not measured as full-model Metal buffers. The candidate is
**not integrated**; no further batching sweep, setting change or packaging.

### Qwen CPU/GPU handoff investigation: 2026-09-22

Using the same source, environment and 4096/128 configuration as the refresh
below, control → thin Decode instrumentation → control ran two requests each.
All six outputs and corresponding integer expert counters matched. No inference
code, App settings or fences changed. Second-request Decode was
13.373 / 13.695 / 13.212 s: instrumentation added 3.024% against the control mean,
with 1.208% control drift. However, system swapins were 0 / 4 / 8 (swapouts zero),
so the predeclared clean-environment gate **failed**. The first control request
also read 12.229 GiB during Decode versus about 0.02 GiB in later requests;
it is retained, not treated as a comparable warm baseline.

In the second instrumented request, 60,960 expert `async_eval` calls consumed
2.202 owner-CPU seconds; `_one` graph construction consumed 0.223 and weight views
0.576. The route-materialization boundary took 7.278 wall seconds, including
1.959 owner-CPU seconds: it is not pure GPU waiting. These are diagnostic costs,
not additive parent/child totals or a promised speedup.

A new analysis of the **historical** September 21 normally asynchronous Metal
capture split its 15.524-second Decode into 7.684 s of target GPU activity,
3.851 s without activity but with observed committed work outstanding, and
3.988 s without observed committed work. Its native CPU samples also contained
1.858 sample-weight seconds of main-thread trace logging. Do not interpret the
historical GPU gaps or driver samples as undisturbed production costs.
This is evidence to investigate work preparation/submission, not permission to
remove dependencies or revive the rejected batching candidates. 560 existing
tests and four isolated diagnostic-tool checks passed; no App was packaged.

### Qwen 48-layer metrics refresh: source tree, 2026-09-22

This is not an App release benchmark or a new inference optimization. M2 Max /
64 GiB / 30 GPU cores, macOS 27.0, Python 3.14.7, MLX 0.32.2 and mlx-lm 0.31.3;
Code 4096, greedy seed 42, 3072 slots, LRU, 16 readers, 1024-token layer-major
non-batched prefill, ready decode, 30 GiB MLX limit, phase memory and compiled
ops on, optimized N-gram and pooled index on, Prompt Cache/MTP/DSpark off.
OS cache was not purged. New processes started with empty expert slots; the
second request below retained slots. All runs used the same source/configuration.

| Normal run | Output | Prefill s | Decode s | Request s | Decode process reads GiB |
|---|---:|---:|---:|---:|---:|
| Before observers, request 1 |128|31.611|13.305|44.917|0.022|
| Same process, request 2 |128|32.127|13.291|45.418|0.015|
| After observers, new process |128|33.995|15.399|49.395|14.342|

The slower final run is retained: its decode consumer wait increased from
0.531 to 2.674 s, consistent with different OS-cache conditions, not a changed
inference algorithm. Normal-run swap deltas were zero; footprint stayed near
17.49 GiB and decode MLX peak near 16.971 GiB. These memory measures overlap.
Process disk accounting is not physical SSD traffic.

A matched 4096/32 baseline plus host and sync/Metal diagnostics covered all
48 layers. Their decode times were 3.388, 4.643 and 9.537 s: neither diagnostic
is zero-overhead. Sync target GPU active intervals occupied 60.97% of prefill
and 20.55% of decode scope time; these are **not normal utilization, hardware
occupancy, bandwidth or recoverable idle time**. Sync recorded four system
swapins and zero swapouts. Its top-level prefill MoE/QSA/GDN spans were
17.758/10.245/3.216 s, including synchronization and other host work.

Six requests completed; all 128-token outputs matched, and all 32-token outputs
matched their prefix. The matched short runs' integer expert counters and the
first normal requests' counters matched. 560 Python tests passed. No new
candidate or default was adopted. Tools and interpretation are documented in
[Qwen runtime profiling](docs/qwen-runtime-profiling.md).

Commit `242fac89c75dae3f58dd373a9bc3086c31296dda` plus working-tree profiling and
previous bulk-eviction changes; runtime Python source hash
`c14dc99194a7050d7cf249d63c4f1ed044774848191bf42fc71dc21015af0b81`.
Input hash: `36ce33df62894de9ce32be48d584e7b2c2568c53b353f2ec0fd819a202ad750f`.
128-token output hash: `f0e95cc75ccbf0a07dd926dc1488cb0dde8eb081f418cf100f3f73a9548d8dec`.
32-token output hash: `b0b273c280d3f77117d87f677fb97054897a5e3331c7bd068c2c077bd15f63f8`.

### Qwen bulk eviction: source-tree validation, 2026-09-21

This is not a packaged App or release benchmark. On M2 Max / 64 GiB, macOS 27.0,
Python 3.14.7 and MLX 0.32.2, the same complete installed Qwen3.8 model ran the
bundled **4096-token Code input and 128-token output**. Configuration: 3072 slots,
LRU, 16 readers, ready-expert decode, 1024-token layer-major **non-batched** Prefill,
30 GiB MLX limit; optimized N-gram, compiled tensor ops, pooled index and phase
memory enabled. Exact, greedy, seed 42; Prompt Cache, MTP and DSpark off.

The only inference change was the bulk slot-eviction selector described in
[the profiling guide](docs/qwen-runtime-profiling.md#bulk-eviction-follow-up).
Before/after/after/before processes each ran two requests. The table separates
empty initial expert slots from the second request retaining slots; OS file
cache was **not purged**. Each cell is the mean of two matching requests.
Load/tokenization are excluded; the normal runs have a half-second nominal
system sampler but **no model hooks**. Synchronizing diagnostics are excluded.

| Request / metric | Before | After | Time reduction |
| --- | ---: | ---: | ---: |
| First / Prefill through first yield | 35.896 s | 31.579 s | 12.0% |
| First / total request | 49.105 s | 44.791 s | 8.8% |
| Second / Prefill through first yield | 40.689 s | 32.076 s | 21.2% |
| Second / total request | 53.944 s | 45.292 s | 16.0% |

Decode remained about 13.2 seconds (9.6 tok/s); no meaningful decode improvement
is claimed. Prefill eviction fell from 5.482 to 0.992 seconds on first requests,
and 10.502 to 1.753 seconds on second requests. Logical expert reads, cache
hits/misses/evictions and output token hashes matched. Process footprint remained
about 17.49 GiB, Decode MLX peak 16.97 GiB, and system swapin/swapout deltas were zero.
These are overlapping memory gauges, not additive memory use. This is one workload
with two observations per request/cache category, not a cross-workload speed guarantee.

Baseline commit: `242fac89c75dae3f58dd373a9bc3086c31296dda` plus the profiler.
Candidate: the same source with the bulk selector; archived runtime files differ
only in `expert_cache.py`. Runtime source SHA-256 before/after:
`8afe87f6b9a579a5442328ab9a587c1e5b251c8c71787d24a5b47a9850fc0114` /
`3d8433122ea9b2a197ac92025c25508193c02724229f2307282b54234102d339`.
Installed manifest SHA-256:
`a71f38985d7b46919e4ba5abd5ca37f209c6864e6a51fe635e48cd45788326dc`.
Input/output token SHA-256 (newline-delimited decimal IDs):
`36ce33df62894de9ce32be48d584e7b2c2568c53b353f2ec0fd819a202ad750f` /
`f0e95cc75ccbf0a07dd926dc1488cb0dde8eb081f418cf100f3f73a9548d8dec`.
All eight normal requests and the separate diagnostic request produced the same
128 tokens. Python regression suite: 553 passed. Reproduce the configuration with
`Scripts/profile_qwen_runtime.py --requests 2` in separate before/after source
snapshots, following the profiling guide; do not mix synchronized runs into throughput.

### Follow-up diagnosis: same post-eviction runtime, 2026-09-21

The same machine, model, runtime/input hashes and configuration above were used
for eight new single-request processes. Baseline and shared-expert overlap each
ran twice; query chunk16, SDPA, SDPA+indexed and whole-layer batched Prefill each
ran once. OS cache was not purged. No defaults or runtime code were changed.

| Configuration | Prefill | Decode | Request | Same output hash as above |
| --- | ---: | ---: | ---: | --- |
| Baseline, mean of two | 31.692 s | 13.426 s | 45.118 s | Yes |
| Shared overlap, mean of two | 31.488 s | 13.655 s | 45.143 s | Yes |
| Query chunk16, one trial | 30.539 s | 13.235 s | 43.774 s | Yes |

Chunk16 is only a preliminary 3.0% request-time signal: Prefill MLX peak rose from
14.832 to 15.456 GiB, despite an unchanged overall peak near 17.49 GiB. Overlap's
second trial had much higher process disk reads, so its average is not a clean
cache-controlled estimate. SDPA/indexed changed the generated tokens and routed
working set; whole-layer batched Prefill regressed. None was promoted.

Baseline Decode issued 41.85 GiB of logical expert reads but only 0.024–0.279 GiB
of process-accounted disk reads, with 0.447–0.629 s of consumer wait. This cached
workload does not support treating logical bytes as SSD traffic or identifying
SSD as the main Decode bottleneck.

A separate same-output Metal System Trace attributed 7.684 s of active-interval
union to the model during 15.524 s of instrumented Decode (49.5%), across 77,221
command-buffer IDs. Top-level active intervals had a 35.79 µs median. Fine-grained
expert submission and host/GPU handoffs therefore warrant controlled follow-up;
**the inactive fraction is not a promised speedup**. Instrumented Decode was
15.6% slower than the normal mean and had different OS-cache I/O. Encoder activity
is not kernel occupancy or memory bandwidth. Normal trials had zero swapin/out
deltas; the trace had 16 system swapins and zero swapouts. A local cProfile timing
attempt was rejected after detecting cross-thread capture and inconsistent times.

Subsequent isolated validation of resident weight-view reuse and first-plus-pair
submissions did not meet the declared complete-model speed and environment gates;
neither candidate was integrated. Fewer command buffers in a resident component
probe did not establish an end-to-end speedup. Cache-warming effects and small
system swap-in deltas were reported explicitly, not hidden or credited as gains.

## Run a benchmark

To test your own Mac, open **Throughput** and pick:

- an installed model
- **Code** or **Novel** input
- an input length from **1K to 200K**
- an output limit of **128, 512, 1024 or 4096**

You can copy the results as plain text, JSON or Markdown. The app unloads the test model when the run finishes or is cancelled. Local builds also offer **Dry run**, which shows simulated results.

Results depend on SSD speed, prompt length, cache state and settings.

## Current Throughput sampling

Throughput fixes **`temperature=0` and `seed=42`** for every trial, regardless
of saved model temperature, Qwen adaptive temperature, or sampling values sent
to the benchmark endpoint. Chat and other generation endpoints are unchanged.
Other sampling parameters and model options still apply; fixed sampling does
not guarantee identical output across different acceleration paths.

Results report `temperature`, `seed`, `top_p`, `top_k`, `min_p`,
`presence_penalty`, and `repetition_penalty`. JSON exports retain all of them;
text and Markdown exports also show Temperature and Seed. Missing fields from
older servers remain unknown, not retroactively labeled 0/42. Historical
measurements below have not been rerun and do not inherit this new policy.

## Current Throughput memory metric

Current source uses **Peak Memory** (GiB), not Peak MLX. Each trial samples
macOS physical footprint at a nominal 10 ms interval, plus start/end samples,
from before model loading through generation (excluding final unload). It takes
the maximum of each sample's Whallm + Python inference process total, not the sum
of their independent peaks. This is an absolute footprint, not growth since start.
A standalone server counts only its inference process, not its shell or API client.
Other helper processes and system-wide memory are outside this measurement.

The endpoint and JSON export use `peak_app_memory_bytes` and `memory_scope`
(`app`, `process`, or `simulated` for App Dry run); Throughput no longer exports
`peak_memory_bytes`. Failed reads make the metric unavailable: the endpoint sends
`null`, the App displays `—`, and its JSON export omits the unavailable value.
There is no RSS or MLX fallback. Sampling can miss brief peaks and is not guaranteed
to match Activity Monitor. No new full-model performance result is claimed here;
the historical MLX measurements below retain their original meaning.

**Status uses the same physical-footprint metric and process scope**, not RSS.
Its server-owned monitor samples nominally every **10 ms during model work**
(including loading, generation, warmup, queued work and unload) and every
**1 second while idle**. Status/health polling does not enable fast sampling.
The UI still refreshes roughly once per second, but receives the retained peak,
so a sampled peak is not lost between UI updates.

Status Maximum covers the time since server start or **Clear metric history**,
including idle time and model changes; it is not Throughput's independent trial
window. Clear also resets the server peak. A failed process read makes the
current sample unavailable and invalidates that window's maximum until Clear;
there is no RSS, MLX or zero fallback. Memory P95 retains the older, slower UI
history cadence (generation/completion snapshots, cleared on model changes),
not a percentile of the 10 ms stream. Different windows and sampling times mean
Status and Throughput maxima need not be identical.

## Qwen optimization correctness pilot (2026-09-17)

The following are the standalone runtime defaults and the historical pilot's
opt-in configuration, not the v1.1.8 App defaults. New or reset Qwen App settings
enable pooled index caching, optimized N-gram lookup, compiled tensor operations,
and phase memory; explicitly saved choices are preserved. MTP and its custom
strategy remain off by default. This default change is not evidence of a speedup.

| RuntimeConfig field | Default | Candidate scope |
| --- | --- | --- |
| `qwen_pooled_index_cache` | `false` | Incremental pooling/normalization/RoPE of complete QSA index blocks; raw history still retained |
| `qwen_ngram_lookup_optimized` | `false` | Deduplicate/sort requested rows, FP8 lookup-table decoding, avoid a redundant host copy |
| `qwen_compile_tensor_ops` | `false` | Compile pure grouped RMS normalization; no RNG or mutable-cache capture |
| `qwen_phase_memory` | `false` | Shrink the main expert cache for Prefill; restore capacity for Decode and request cleanup |
| `qwen_mtp_draft_tokens` | `5` | Draft depth from 1 through 5 |
| `qwen_mtp_zero_acceptance_limit` | `1` | Consecutive zero-acceptance rounds before request-local fallback, from 1 through 32 |

These fields are optional in runtime catalogs. At the time of the pilot, Qwen
model settings exposed independent experimental switches, all off by default,
applied on next load. v1.1.8 changes the App defaults as described above.
The custom MTP switch reveals depth and retry choices (initially 2/2); switching
it off uses 5/1 without erasing the choices. MTP must be installed and enabled
to edit that strategy. Model locking and two-confirmation reset still apply.

Phase memory is now connected to generation and warmup. For configured capacity
`S`, Prefill uses `min(S, max(512, S // 2))` slots for the installed Qwen model.
Small budgets therefore remain unchanged. Decode, completion, cancellation and
error cleanup restore `S`, without increasing the expert budget. Readers drain
and GPU work synchronizes before resizing; shrinking drops only slots outside
the smaller range, while growing preserves existing buffers. The released space
is available for temporary work, not a guarantee about total process memory or
speed. The main expert budget changes neither KV nor MTP/DSpark budgets.

On M5 Pro / 64 GiB, an 89-token prompt and 32-token greedy output matched the
non-MTP baseline exactly for each of the first three candidates and their
combination. The expert budget was 7.5 GiB, MLX memory limit 40 GiB, prompt cache
off, LFU eviction, 32 MTP slots, and App-style prefill controls off. These are
fixed pilot settings, not a copy of every App default. OS page cache was not purged.
This short correctness check establishes **no speedup** or long-context guarantee.

Default MTP diverged from non-MTP at output token 11. Both outputs reproduced
with the unchanged `879fc68` source, so this divergence was not introduced by
these candidates; its cause remains unresolved. Further full-model MTP-depth
and retry runs stopped at that gate. Unit tests are not a substitute for resolving it.

Reproduce a single fresh-process pilot using the tracked fixture:

```sh
PYTHONPATH=runtime:. .venv/bin/python Scripts/research_qwen_optimizations.py \
  --model /path/to/qwen3.8-flash-next.dsv4 \
  --prompt runtime/tests/fixtures/qwen_optimization_prompt.txt \
  --variant pooled --output scratch/qwen-pooled-pilot.json
```

A subsequent phase-memory pilot compared `baseline`, `phase`, and `phase-combined`
(the latter also enables the other three non-MTP candidates). The same short
32-token output matched exactly. At 7.5 GiB, capacity changed 3084 → 1542 → 3084
slots. With `--lifecycle`, baseline and combined runs also matched continuation,
cancellation-after-first-token, warmup and the next request, both with normal
Prefill and `--layer-major` batched Prefill. Every checked request boundary
restored 3084 slots. This is short greedy state validation, not a long-context,
stochastic, MTP-combination or performance result. The MTP stop above remains.

Run `baseline` separately and compare `generated_token_ids`. The runner records
source hashes, configuration, workload, environment, token hashes and sampled
process physical footprint; it does not change saved settings or model files.

## v1.1.7

These results were recorded with the built-in **Throughput** benchmark using
**Code** context, input lengths of **1,024, 4,096, 8,192, and 16,384 tokens**,
and an output limit of **128 tokens**.

Each row is an individual measurement, not a P95 statistic. Build revisions
and cache state were not recorded alongside these rows, so they are reference
results rather than a controlled comparison of acceleration settings.
The workload and output limit differ from the older API benchmarks below;
no cross-version improvement percentages are calculated for these runs.

TTFT is the time to the first token, in milliseconds. Prefill measures input
processing and Decode measures output generation, both in tokens per second.
Peak MLX is MLX allocation in **GiB**, not process RSS or total Mac memory.
That version's app export labels this value GB but divides bytes by 1024³.

### M5 Pro

| Model | Slots | Input tokens | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Peak MLX (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DeepSeek V4 | 1152 | 1024 | 19112.3 | 53.6 | 7.7 | 22.77 |
| DeepSeek V4 | 1152 | 4096 | 24498.6 | 167.2 | 5.9 | 22.80 |
| DeepSeek V4 | 1152 | 8192 | 42137.5 | 194.4 | 6.8 | 22.83 |
| DeepSeek V4 | 1152 | 16384 | 81517.9 | 201.0 | 6.3 | 22.90 |
| Qwen3.8 | 3072 | 1024 | 10336.3 | 99.1 | 10.6 | 16.86 |
| Qwen3.8 | 3072 | 4096 | 28831.0 | 142.1 | 9.2 | 16.92 |
| Qwen3.8 | 3072 | 8192 | 53303.2 | 153.7 | 10.1 | 17.01 |
| Qwen3.8 | 3072 | 16384 | 112353.1 | 145.8 | 8.5 | 17.18 |

### M2 Max

| Model | Slots | Input tokens | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Peak MLX (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.8 | 3072 | 1024 | 14016.3 | 73.1 | 9.0 | 16.86 |
| Qwen3.8 | 3072 | 4096 | 40902.4 | 100.1 | 7.6 | 16.92 |
| Qwen3.8 | 3072 | 8192 | 79125.0 | 103.5 | 8.3 | 17.01 |
| Qwen3.8 | 3072 | 16384 | 158838.7 | 103.1 | 7.1 | 17.18 |
| DeepSeek V4.1 | 1152 | 1024 | 73426.4 | 13.9 | 2.2 | 32.05 |
| DeepSeek V4.1 | 1152 | 4096 | 106742.4 | 38.4 | 1.8 | 32.11 |
| DeepSeek V4.1 | 1152 | 8192 | 144011.4 | 56.9 | 2.1 | 32.19 |
| DeepSeek V4.1 | 1152 | 16384 | 248481.9 | 65.9 | 1.9 | 32.75 |

## v1.1.4

Run on a MacBook Pro with Apple M5 Pro, 64 GB of unified memory, and 1 TB of
storage.

The benchmark used mixed SPEED-Bench prompts through `/v1/completions`, three
runs per input size, and a 64-token output limit. The prompt cache was not
cleared between runs, but every run used a different input and reused zero
prompt tokens. The filesystem cache was not purged. With three runs,
nearest-rank P95 equals the maximum.

Percentages in parentheses show the improvement over v1.1.0. For total time,
TTFT, and memory, improvement is `(v1.1.0 − v1.1.4) / v1.1.0`. For prefill
and decode throughput, improvement is `(v1.1.4 − v1.1.0) / v1.1.0`. Positive
values are improvements and negative values are regressions. The v1.1.0
baseline used two runs per size, so these percentages are a descriptive release
comparison, not a paired causal measurement.

### DeepSeek V4 Flash 0731

| Input tokens | P95 total time | P95 TTFT | P95 prefill | P95 decode | Peak memory |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 27.10 s(+42.0%) | 17.75 s(+52.4%) | 59.9 tok/s(+188.7%) | 7.8 tok/s(+15.6%) | 32.84 GiB(−42.6%) |
| 2,048 | 27.35 s(−1.0%) | 17.60 s(−4.0%) | 117.3 tok/s(+8.5%) | 7.3 tok/s(+11.7%) | 33.26 GiB(−0.2%) |
| 8,192 | 50.12 s(−5.2%) | 40.47 s(−6.6%) | 206.3 tok/s(−1.5%) | 7.4 tok/s(+10.3%) | 34.50 GiB(+0.7%) |
| 16,384 | 88.27 s(−2.6%) | 78.61 s(−3.0%) | 209.0 tok/s(−1.5%) | 7.2 tok/s(+8.0%) | 35.70 GiB(−0.2%) |

### Qwen3.8 Next Flash FP8

v1.1.4 increases the slot count from 1,152 to 4,096 to improve the expert cache
hit rate, at the cost of higher memory use.

| Input tokens | P95 total time | P95 TTFT | P95 prefill | P95 decode | Peak memory |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 22.60 s(+7.6%) | 15.65 s(+9.0%) | 69.2 tok/s(+15.7%) | 10.4 tok/s(+11.6%) | 20.92 GiB(−37.7%) |
| 2,048 | 31.42 s(+22.3%) | 24.90 s(+23.7%) | 87.5 tok/s(+34.7%) | 9.8 tok/s(+18.1%) | 21.26 GiB(−29.6%) |
| 8,192 | 84.88 s(+40.4%) | 77.74 s(+42.2%) | 111.9 tok/s(+81.4%) | 10.4 tok/s(+25.0%) | 21.90 GiB(−22.3%) |
| 16,384 | 157.89 s(+42.9%) | 150.33 s(+43.9%) | 113.3 tok/s(+83.4%) | 9.7 tok/s(+23.9%) | 22.75 GiB(−20.3%) |

## v1.1.0 baseline

The v1.1.0 benchmark used the same MacBook Pro, endpoint, dataset files, input sizes, and
64-token output limit, with two runs per input size. With two runs,
nearest-rank P95 also equals the maximum.

### DeepSeek V4 Flash 0731

| Input tokens | P95 total time | P95 TTFT | P95 prefill | P95 decode | Peak memory |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 46.72 s | 37.26 s | 20.7 tok/s | 6.7 tok/s | 23.03 GiB |
| 2,048 | 27.08 s | 16.91 s | 108.1 tok/s | 6.6 tok/s | 33.19 GiB |
| 8,192 | 47.66 s | 37.96 s | 209.5 tok/s | 6.7 tok/s | 34.74 GiB |
| 16,384 | 86.01 s | 76.34 s | 212.3 tok/s | 6.7 tok/s | 35.64 GiB |

### Qwen3.8 Next Flash FP8

| Input tokens | P95 total time | P95 TTFT | P95 prefill | P95 decode | Peak memory |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 24.45 s | 17.20 s | 59.8 tok/s | 9.3 tok/s | 15.19 GiB |
| 2,048 | 40.45 s | 32.63 s | 65.0 tok/s | 8.3 tok/s | 16.41 GiB |
| 8,192 | 142.39 s | 134.44 s | 61.7 tok/s | 8.3 tok/s | 17.90 GiB |
| 16,384 | 276.41 s | 267.88 s | 61.8 tok/s | 7.8 tok/s | 18.92 GiB |

Performance changes with the prompt, SSD speed, cache state, and runtime
configuration. Memory is peak MLX active memory observed during each request,
not process RSS. These API benchmarks are exploratory measurements and do not
claim model-quality results.
