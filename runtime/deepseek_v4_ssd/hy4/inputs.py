"""Hy4-flash image prompts: placeholder expansion and 3D M-RoPE positions.

An image becomes its start token, (h / 2) * (w / 2 + 1) pad tokens (each
merged row ends with a newline embedding) and its end token. Pad tokens take
vision positions (temporal = start, height = start + row, width = start +
column); the next token continues after the largest of them, as in
transformers HYV4FlashModel.get_rope_index.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
import hashlib
import json
import secrets

import numpy as np

from ..media import ImagePart, MediaError, MediaRequest, ModalSpan, PreparedPrompt, MAX_MEDIA_TOKENS
from .vision import MERGE, ImageInput, image_input

@dataclass(frozen=True)
class Hy4ImagePrompt(PreparedPrompt):
    positions: np.ndarray

    def validate(self, hidden_size):
        super().validate(hidden_size)
        if (self.positions.shape != (3, len(self.token_ids))
                or not np.array_equal(self.positions, prompt_positions(len(self.token_ids), self.spans))):
            raise MediaError("Hy4 image positions do not match the prompt.")


def prompt_positions(length: int, spans) -> np.ndarray:
    """[3, length] positions of a prompt whose image pad tokens are `spans`."""
    positions = np.zeros((3, length), dtype=np.int64)
    current, index = 0, 0
    for span in sorted(spans, key=lambda s: s.start):
        text = span.start - index
        positions[:, index:span.start] = np.arange(current, current + text)
        current += text
        _, h, w = span.grid
        rows, columns = h // MERGE, w // MERGE + 1
        if rows * columns != span.length:
            raise MediaError("Hy4 image span does not match its grid.")
        row, column = np.indices((rows, columns)).reshape(2, -1)
        positions[0, span.start:span.start + span.length] = current
        positions[1, span.start:span.start + span.length] = current + row
        positions[2, span.start:span.start + span.length] = current + column
        current += max(rows - 1, columns - 1) + 1
        index = span.start + span.length
    positions[:, index:] = np.arange(current, current + length - index)
    return positions


class PromptPositions:
    """Positions for any call: the prompt's own, then text continuing after them."""

    def __init__(self, positions: np.ndarray):
        self.positions = positions
        self.delta = int(positions.max()) + 1 - positions.shape[1]

    def __call__(self, offset: int, count: int) -> np.ndarray:
        end = offset + count
        known = self.positions[:, offset:min(end, self.positions.shape[1])]
        start = offset + known.shape[1]
        tail = np.broadcast_to(np.arange(start, end) + self.delta, (3, end - start))
        return np.concatenate([known, tail], axis=1)


class ImageGenerationModel:
    """The loaded model with one request's image positions."""

    def __init__(self, model, positions: np.ndarray):
        self._model = model
        self._positions = PromptPositions(positions)

    def __getattr__(self, name):
        return getattr(self._model, name)

    def __call__(self, tokens, cache=None, *, input_embeddings=None):
        return self._model(tokens, cache, input_embeddings=input_embeddings,
                           rope_positions=self._positions)


def generation_model(model, prepared):
    if not isinstance(prepared, Hy4ImagePrompt):
        raise MediaError("Hy4 image input requires prepared spatial positions.")
    return ImageGenerationModel(model, prepared.positions)


def validate_media(request: MediaRequest):
    messages = copy.deepcopy(list(request.messages))
    tokens = 0
    for message in messages:
        if not isinstance(message.get("content"), tuple):
            continue
        parts = []
        for part in message["content"]:
            if isinstance(part, ImagePart):
                if message.get("role") in {"system", "developer"}:
                    raise MediaError("System messages cannot contain images.")
                part = image_input(part)
                tokens += part.token_count
            elif not isinstance(part, str):
                raise MediaError("Hy4-flash accepts text and still images only.")
            if tokens > MAX_MEDIA_TOKENS:
                raise MediaError(f"Images exceed the {MAX_MEDIA_TOKENS} media-token request limit.")
            parts.append(part)
        message["content"] = tuple(parts)
    return replace(request, messages=tuple(messages))


def prepare(runtime, request: MediaRequest):
    import mlx.core as mx
    from ..cancellation import check_cancelled
    from ..model import _load_tensor_file
    from ..manifest import Tensor
    from .contract import VISION_FILE
    from .vision import VisionEncoder
    root = runtime.installed.root
    config = json.loads((root / "config.json").read_text())
    messages, images, markers = [], [], []
    for original in request.messages:
        message = dict(original)
        if isinstance(message.get("content"), tuple):
            content = []
            for part in message["content"]:
                if isinstance(part, ImageInput):
                    marker = "WHALLM_IMAGE_" + secrets.token_hex(24)
                    markers.append(marker)
                    images.append(part)
                    content.append(marker)
                elif isinstance(part, str):
                    content.append(part)
                else:
                    raise MediaError("Unprepared Hy4 image input.")
            message["content"] = "".join(content)
        messages.append(message)
    prompt = runtime._codec.encode(messages, request.thinking_mode, list(request.tools),
                                   request.tool_choice, request.reasoning_effort)
    # The request owns the vision weights; nothing stays resident between requests.
    encoder = VisionEncoder(config["vision_config"])
    weights = _load_vision_weights(root / VISION_FILE, _load_tensor_file, Tensor)
    encoder.load_weights([(name.removeprefix("vit."), value) for name, value in weights.items()],
                         strict=True)
    del weights
    start_id, end_id = config["image_start_token_id"], config["image_end_token_id"]
    pad_id = runtime.model.args.image_token_id
    if config.get("image_token_id", pad_id) != pad_id:
        raise MediaError("The installed Hy4 image token configuration is inconsistent.")
    tokens, spans, features = [], [], []
    for marker, image in zip(markers, images):
        check_cancelled()
        if prompt.count(marker) != 1:
            raise MediaError("Image placement was not preserved by the chat template.")
        before, prompt = prompt.split(marker, 1)
        tokens.extend(runtime.tokenizer.encode(before, add_special_tokens=False))
        feature = encoder(mx.array(image.patches), image.grid)
        mx.eval(feature)
        count = image.token_count
        if (feature.shape != (count, runtime.model.args.hidden_size)
                or not mx.all(mx.isfinite(feature)).item()):
            raise MediaError("The vision encoder produced invalid embeddings.")
        tokens.append(start_id)
        spans.append(ModalSpan(len(tokens), count, image.digest, image.grid))
        features.append(feature)
        tokens.extend([pad_id] * count)
        tokens.append(end_id)
    tokens.extend(runtime.tokenizer.encode(prompt, add_special_tokens=False))
    if len(tokens) >= runtime.installed.maximum_context:
        raise MediaError("The expanded image prompt exceeds the model context.")
    text = runtime.model.model.embed_tokens(mx.array(tokens))
    segments, end = [], 0
    for span, feature in zip(spans, features):
        segments.extend((text[end:span.start], feature.astype(text.dtype)))
        end = span.start + span.length
    segments.append(text[end:])
    embeddings = mx.concatenate(segments)
    mx.eval(embeddings)
    identity = hashlib.sha256(json.dumps({
        "version": 1, "revision": runtime.installed.revision, "tokens": tokens,
        "spans": [(s.start, s.length, s.digest, s.grid) for s in spans]}, sort_keys=True).encode()).hexdigest()
    result = Hy4ImagePrompt(tuple(tokens), embeddings, tuple(spans), identity,
                            prompt_positions(len(tokens), spans))
    result.validate(runtime.model.args.hidden_size)
    del encoder
    mx.clear_cache()
    return result


def _load_vision_weights(path, load, Tensor):
    """Read the installed vision safetensors file through the shared tensor loader."""
    with path.open("rb") as file:
        length = int.from_bytes(file.read(8), "little")
        header = json.loads(file.read(length))
    base = 8 + length
    tensors = tuple(
        Tensor(name, item["dtype"], tuple(item["shape"]), base + item["data_offsets"][0],
               item["data_offsets"][1] - item["data_offsets"][0])
        for name, item in header.items() if name != "__metadata__")
    if not tensors or any(not t.name.startswith("vit.") for t in tensors):
        raise MediaError("The installed Hy4 vision weights are invalid.")
    return load(path, tensors)
