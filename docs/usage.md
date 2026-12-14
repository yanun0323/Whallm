# Model settings and API reference

[Quick start](../README.md) · [Benchmarks](../BENCHMARK.md) · [Release notes](../Packaging/ReleaseNotes/1.1.13.md)

## API model IDs

Use these case-sensitive IDs in requests, or set an Alias in **Model → Advanced Settings**. Chat, Status and Throughput show display names; requests and benchmark JSON use API model IDs.

| Model | API model ID |
| --- | --- |
| DeepSeek V4 | `deepseek-v4-flash-0731` |
| DeepSeek V4.1 | `deepseek-v4.1-flash` |
| Qwen3.8 | `qwen3.8-flash-next-fp8` |
| Swift1.5 Qwen3.8 | `swift1.5-qwen3.8-flash-next-mxfp4` |
| MiMo (preview) | `mimo-v2.6-flash-rl` |

## Qwen models

Both Qwen models use Whallm's own engine, written in C++ and Metal (the **Native engine**), instead of MLX. Your downloads, model names, API IDs and Aliases stay the same. If a client still uses an old `-Native` test ID, switch it to the ID below. Prompt caches saved by the old MLX engine are not reused.

### Swift1.5-Qwen3.8-Flash-Next

- API model ID: `swift1.5-qwen3.8-flash-next-mxfp4`
- Source: `Yanun/Swift1.5-Qwen3.8-Flash-Next-Whallm-MXFP4`, revision `257cb509d72ecc07519be35a8b7558fde3b31b21`
- Download size: **127,714,522,478 bytes** (about **118.94 GiB**), including **897,864,704 bytes** of image weights.
- It uses the same engine as Qwen3.8 FP8 but has its own folder, settings, Alias and prompt cache.

### Qwen3.8-Flash-Next

- API model ID: `qwen3.8-flash-next-fp8`
- It uses the same engine and settings as Swift1.5, with its own install, Alias and prompt cache.

### Settings

- **Advanced Settings** covers generation, expert cache size, read workers, Prompt Cache, warmup, MTP and 8-bit resident weights.
- **Size the expert cache automatically** is on by default. Whallm then uses the memory that is free when the model loads, up to about 20 GiB, and leaves at least 7 GiB or 15% of your Mac's memory for macOS and other apps. Turn it off to pick a fixed size.
- **MTP** guesses the next few words ahead, then checks them. It is on by default and usually makes answers faster, but not for every prompt. The text can differ slightly from the text with MTP off.
- **Use 8-bit resident weights** stores the parts that stay in memory in a smaller format. It uses less memory and usually speeds up answers, most of all with MTP on. The text can differ slightly from the text with the setting off. It is on for new or reset settings; saved settings keep your choice.

### Images

- Both Qwen models accept still PNG, JPEG and WebP images in Chat, `/v1/chat/completions` and `/v1/responses`.
- Images work with MTP on or off. Requests with images do not use the prompt cache.
- Each request allows up to 8 images, 8 MiB per file and 32 MiB in total. Each image is shrunk to at most 1,048,576 pixels, and all images together can use up to 2,048 image tokens.
- New installs include the image weights. For an older install, select **Model → Verify and Repair**; it downloads only missing or damaged files. A full Qwen3.8 FP8 install is **126,189,355,659 bytes** (about **117.52 GiB**).
- Qwen does not accept video, audio or documents.
- On M2 Max, short text, Chat, Responses, streaming and images worked with both models. The text can differ from the old MLX engine. These checks do not prove quality or speed across all uses.

## DeepSeek V4.1

DeepSeek V4.1 also runs on its own Native engine instead of MLX. Your download, model name, API ID and Alias stay the same. Prompt caches saved by the old MLX engine are not reused.

- For checkpoint downloads and repairs, a local Hugging Face read token (`hf auth login`) enables native Xet file downloads. Whallm stages one source shard while prefetching the next, then repacks from those temporary files with 8 MiB resume receipts. This needs temporary space for up to two source shards in addition to the installed model. If that space is unavailable, it uses bounded Xet range transfers. On Macs with at least 64 GiB of RAM, it enables Xet high performance mode. Without a local token, it uses HTTP range requests.
- **Advanced Settings** covers generation, expert cache size, read workers, Prompt Cache, warmup and DSpark.
- **Size the expert cache automatically** is on by default. Whallm then uses the memory that is free when the model loads, up to about 72 GiB, and leaves at least 7 GiB or 15% of your Mac's memory for macOS and other apps. A fixed size must hold at least 96 experts.
- Settings that only worked with MLX are gone, such as approximate mode, ANE projection and the MLX memory guideline. Requests that ask for approximate mode are rejected.
- **DSpark** guesses several words ahead, then checks them. Its experts share the main expert cache, so it no longer has its own cache size. With greedy sampling, DSpark does not change the text. It helps most with predictable text such as code; on other text it can be a little slower than DSpark off.
- DSpark installation reads the existing model from disk before and after the download. During installation, the Install button shows the current stage and its header count or bytes processed. Click it again to stop; progress is kept for a retry. Disk checks can take time without network traffic. If Whallm closes during installation, it restores the main model on the next launch. The Model list shows whether DSpark is installed or active for a loaded model.
- On M5 and later chips, long inputs use the GPU's Neural Accelerators. This has not been measured on an M5 yet.
- See the [DeepSeek V4.1 observations](../BENCHMARK.md#deepseek-v41-native-observations) for measured performance and remaining validation limits.

## Features

Whallm keeps the parts every word needs in memory and reads only the experts it needs from your SSD. It also reads DeepSeek V4.1 Engram rows and Qwen N-gram rows only when they are needed.

| Model | How it speeds things up |
| --- | --- |
| DeepSeek V4 | Reads the input layer by layer, does expert math in batches, keeps a smaller (FP8) attention cache, and offers ANE projection and DSpark |
| DeepSeek V4.1 | Native engine: for long inputs, reads each expert once while the GPU works; when writing, starts with experts already in memory; DSpark checks guesses without redoing kept words |
| Qwen3.8 | Groups experts while reading the input, starts expert math as soon as each read finishes, compresses the QSA cache, reads the next layer ahead and uses MTP |

## API and privacy

The API streams text and supports tool calls through:

- `GET /healthz` and `GET /v1/models`
- `POST /v1/responses`
- `POST /v1/chat/completions` and `POST /v1/completions`
- `POST /api/models/load` and `POST /api/models/unload`

**Seed** (since v1.1.8): all three generation endpoints accept an optional `seed` from `0` to `4294967295`. Leave it out or send `null` to get a new random seed each time. In Chat, Seed applies only to the next message. The same seed repeats a result only with the same prompt, model, settings and version; a different cache state or speed-up setting can still change the text. `temperature=0` always picks the most likely token.

**Tools**: your client runs the tools and sends back the results. Whallm never runs MCP tools by itself. Since v1.1.9, for every model, `/v1/responses` accepts `function_call_output.output` as a string or as a list of `input_text` parts. The parts are joined in order with nothing between them. Include the matching `function_call` with the same `call_id` in the request history.

**MiMo (preview)** accepts still images and short PCM WAV audio in Chat, Responses and app attachments.

- JSON request bodies: up to **1 MiB**.
- `/api/assets` uploads (sign-in required): PNG, JPEG, WebP, PCM WAV and small PDF, DOCX, PPTX or XLSX files, up to **8 MiB** each.
- Audio: 24 kHz, 16-bit PCM WAV, mono or stereo, up to 30 seconds per clip and two clips per request.
- Not supported: audio output, video, `logprobs`, `response_format` and `stop`.

See the [MiMo contract and limits](mimo-development.md).

**Privacy**: models run on your Mac. Whallm uses the network only for downloads, updates and API connections. Clients you connect may send data elsewhere. **Debug** records settings and cache details, but not full prompts, tool results, images or API keys. You can also save the log to `~/.whallm/server.log` (10 MB at most; the oldest lines are removed first). The log can still contain local paths and network addresses, so check it before you share it.

## Validation and limits

- Packaging checks the app's signature and bundled files, and that it starts in English, Simplified Chinese and Traditional Chinese without access to the build folder. It checks both the app and the unzipped ZIP. Releases repeat these checks on the signed, notarized download.
- Tool-call tests use fixed model output. They are not a full Pi or Codex session.
- MiMo is a preview. It supports text, images, short WAV audio and some documents, from one fixed prepared copy of the model. Video, audio-video sync and the MCP Agent interface are not finished. See the [development status](mimo-development.md).
- Older MTP measurements were made before the current engine. MTP is not faster for every prompt.
- Some speed-ups have been tested only on small models or on single parts.
- Very long prompts need more cache memory.

## DeepSeek V4.1 Flash 1017

Select **DeepSeek-V4.1-Flash-1017** in the Model page to install the October
checkpoint alongside the September release. Both use the native DeepSeek engine.
The new API model ID is `deepseek-v4.1-flash-1017`; its default installation folder
is `~/.dsmodel/deepseek-v4.1-flash-1017.dsv4`. Existing September installations,
settings and Aliases keep their identities. Each checkpoint needs its own weights;
renaming an old installation or changing its manifest does not upgrade it.

The installer pins revision `1bae0e1088993b9b82de08f59de5be5a34e42170` and
calculates storage from the repack plan. Expect a roughly 500 GB installation;
DSpark is additional and must come from the same checkpoint. The existing 64 GiB
memory guidance and automatic expert cache apply. No 1017 M1 Max throughput result
is established by these metadata changes.

For metadata inspection before installing weights:

```sh
swift run -Xswiftc -DWHALLM_LOCAL_BUILD dsv4-repack inspect --model deepseek-v4.1-1017
```

This reads checkpoint metadata and safetensors headers, not the full weight payload.
The pinned 1017 configuration and tensor index match September, but its encoder
contains tool-message fixes and has a separate checksum. Metadata-only regression
checks can run on any host with Python 3.10 or newer:

```sh
python3 Scripts/check_v41_contract.py
```

On the supported macOS development environment, also run `make test`,
`make test-python` and `python3 Scripts/check_repack_cli.py .build/debug/dsv4-repack`.
Build the native engine with `Native/DeepSeekNative/build.sh`.
These checks do not replace numerical validation with the installed checkpoint.
`Native/DeepSeekNative/check.sh` deliberately requires the September weights because
its golden continuations were recorded from that checkpoint. For 1017, generate
an independent MLX reference with `Scripts/deepseek_v41_reference.py` using the
1017 installation and compare native results for the same tokens and settings;
do not overwrite September goldens with unverified native output.

## DeepSeek V4.1 Flash 1214

The Model page lists two December checkpoints alongside the September and
October releases. Both use the native DeepSeek text engine.

| Model | Checkpoint publisher | API model ID |
| --- | --- | --- |
| DeepSeek-V4.1-Flash-1214 | DeepSeek | `deepseek-v4.1-flash-1214` |
| DeepSeek-V4.1-Flash-1214-Uncensored | OpenUncensored | `deepseek-v4.1-flash-1214-uncensored` |

Each entry has its own pinned checkpoint, installation folder, settings, and
cache. Both use the 1214 prompt encoder. For chat, Whallm keeps the encoder's
control tokens separate from text in user messages and tool results.

Each installation requires roughly 500 GB of disk space, plus any temporary
shard staging and optional DSpark files. The installer can use Xet for both
checkpoints. DSpark files come from the selected checkpoint.
