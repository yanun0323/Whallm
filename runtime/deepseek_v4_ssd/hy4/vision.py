"""Hy4-flash image preprocessing and vision tower.

Equations: transformers PR #50903 at 48f7d0cadec76d64936a218bf2def615da3c7cf8
(HYV4VLImageProcessorPil, HYV4VLVisionModel and its patch merger), with the
nace-ai checkpoint's tensor names (vit.*). One image is encoded at a time.
Images are resized so that they fit Whallm's decoded-pixel budget; the
reference allows up to 2048 x 2048.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from ..cancellation import check_cancelled
from ..media import MAX_IMAGE_PIXELS, ImagePart, MediaError

PATCH = 16
MERGE = 2
MIN_PIXELS = 4096
# Attention scores held at once by one query chunk of the bidirectional ViT.
_QUERY_CHUNK = 1024


@dataclass(frozen=True)
class ImageInput:
    patches: np.ndarray  # [h * w, 3 * 16 * 16], row-major patches, channel-first pixels
    grid: tuple[int, int, int]  # (1, h, w) in patches
    digest: str

    @property
    def token_count(self) -> int:
        return image_token_count(self.grid)


def image_token_count(grid) -> int:
    """Merged rows, each with one trailing newline token."""
    _, h, w = grid
    return (h // MERGE) * (w // MERGE + 1)


def smart_resize(height: int, width: int, factor: int = PATCH * MERGE,
                 min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_IMAGE_PIXELS):
    if min(height, width) <= 0 or max(height, width) / min(height, width) > 200:
        raise MediaError("Invalid image dimensions or aspect ratio.")
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    if h <= 0 or w <= 0 or h * w > max_pixels:
        raise MediaError("Image aspect ratio cannot fit the processor budget.")
    return h, w


def image_input(part: ImagePart) -> ImageInput:
    try:
        with Image.open(io.BytesIO(part.data)) as image:
            expected = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}[part.mime]
            if image.format != expected:
                raise MediaError("Image bytes do not match the declared media type.")
            if getattr(image, "n_frames", 1) != 1:
                raise MediaError("Animated images are not supported; choose a still frame.")
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise MediaError("Image exceeds 1,048,576 decoded pixels; resize it before uploading.")
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            height, width = smart_resize(rgb.height, rgb.width)
            rgb = rgb.resize((width, height), Image.Resampling.BICUBIC)
            pixels = np.asarray(rgb, dtype=np.float32)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError, KeyError) as error:
        if isinstance(error, MediaError):
            raise
        raise MediaError("Cannot decode this image.") from error
    # rescale 1/255, normalize with mean 0.5 and std 0.5
    pixels = ((pixels / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)
    h, w = height // PATCH, width // PATCH
    patches = pixels.reshape(3, h, PATCH, w, PATCH).transpose(1, 3, 0, 2, 4).reshape(h * w, -1)
    return ImageInput(np.ascontiguousarray(patches, dtype=np.float32), (1, h, w), part.digest)


def interpolate_positions(table: np.ndarray, height: int, width: int) -> np.ndarray:
    """F.interpolate(bilinear, align_corners=False, scale_factor=((h + 0.1) / edge, (w + 0.1) / edge))."""
    edge = table.shape[0]

    def axis(size):
        scale = (size + 0.1) / edge
        source = np.maximum((np.arange(size, dtype=np.float64) + 0.5) / scale - 0.5, 0).astype(np.float32)
        low = np.minimum(source.astype(np.int64), edge - 1)
        high = np.minimum(low + 1, edge - 1)
        return low, high, (source - low).astype(np.float32)

    y0, y1, fy = axis(height)
    x0, x1, fx = axis(width)
    fy, fx = fy[:, None, None], fx[None, :, None]
    top = table[y0[:, None], x0[None, :]] * (1 - fx) + table[y0[:, None], x1[None, :]] * fx
    bottom = table[y1[:, None], x0[None, :]] * (1 - fx) + table[y1[:, None], x1[None, :]] * fx
    return (top * (1 - fy) + bottom * fy).reshape(height * width, -1)


class Conv(nn.Module):
    """A stride-equals-kernel convolution applied to flattened (C, kh, kw) blocks."""

    def __init__(self, out_channels: int, in_channels: int, kernel: int):
        super().__init__()
        self.weight = mx.zeros((out_channels, in_channels, kernel, kernel))
        self.bias = mx.zeros((out_channels,))

    def __call__(self, blocks: mx.array) -> mx.array:
        weight = self.weight.reshape(self.weight.shape[0], -1)
        return blocks.astype(weight.dtype) @ weight.T + self.bias


class Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = config["hidden_size"]
        self.edge = config["max_image_size"] // config["patch_size"]
        self.patch_embedding = Conv(hidden, config["num_channels"], config["patch_size"])
        self.position_embedding = nn.Embedding(self.edge ** 2 + 1, hidden)
        self._grid = None

    def __call__(self, patches: mx.array, grid) -> mx.array:
        _, h, w = grid
        embeddings = self.patch_embedding(patches)
        if self._grid is None:
            # Row 0 is the unused class token; the rest is the learned edge x edge grid.
            table = np.array(self.position_embedding.weight[1:].astype(mx.float32))
            self._grid = table.reshape(self.edge, self.edge, -1)
        positions = mx.array(interpolate_positions(self._grid, h, w)).astype(embeddings.dtype)
        return embeddings + positions


class VisionAttention(nn.Module):
    def __init__(self, hidden: int, heads: int):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.q_proj = nn.Linear(hidden, hidden)
        self.k_proj = nn.Linear(hidden, hidden)
        self.v_proj = nn.Linear(hidden, hidden)
        self.o_proj = nn.Linear(hidden, hidden)

    def __call__(self, x: mx.array) -> mx.array:
        n = x.shape[0]
        q, k, v = (proj(x).reshape(1, n, self.heads, self.head_dim).transpose(0, 2, 1, 3)
                   for proj in (self.q_proj, self.k_proj, self.v_proj))
        out = mx.concatenate([
            mx.fast.scaled_dot_product_attention(q[:, :, s:s + _QUERY_CHUNK], k, v,
                                                 scale=self.head_dim ** -0.5)
            for s in range(0, n, _QUERY_CHUNK)], axis=2)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(n, -1))


class VisionMLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.dense_h_to_4h = nn.Linear(hidden, intermediate)
        self.dense_4h_to_h = nn.Linear(intermediate, hidden)

    def __call__(self, x):
        return self.dense_4h_to_h(nn.gelu(self.dense_h_to_4h(x)))


class VisionBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = nn.LayerNorm(hidden, eps=eps)
        self.self_attn = VisionAttention(hidden, config["num_attention_heads"])
        self.post_attention_layernorm = nn.LayerNorm(hidden, eps=eps)
        self.mlp = VisionMLP(hidden, config["intermediate_size"])

    def __call__(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x):
        xf = x.astype(mx.float32)
        return self.weight * (xf * mx.rsqrt(mx.mean(xf * xf, -1, keepdims=True) + self.eps)).astype(x.dtype)


class Perceive(nn.Module):
    """RMSNorm, a 2x2 merge convolution, GELU, a 1x1 projection, then one newline per row."""

    def __init__(self, config):
        super().__init__()
        hidden, out, merge = config["hidden_size"], config["out_hidden_size"], config["spatial_merge_size"]
        self.merge = merge
        self.norm = RMSNorm(hidden, config["rms_norm_eps"])
        self.proj = [Conv(hidden * merge ** 2, hidden, merge), nn.GELU(), Conv(out, hidden * merge ** 2, 1)]
        self.image_newline = mx.zeros((out,))

    def __call__(self, x: mx.array, grid) -> mx.array:
        _, h, w = grid
        m = self.merge
        x = self.norm(x)
        blocks = x.reshape(h // m, m, w // m, m, -1).transpose(0, 2, 4, 1, 3).reshape(h // m, w // m, -1)
        for layer in self.proj:
            blocks = layer(blocks)
        newline = mx.broadcast_to(self.image_newline.astype(blocks.dtype), (h // m, 1, blocks.shape[-1]))
        return mx.concatenate([blocks, newline], axis=1).reshape(-1, blocks.shape[-1])


class VisionEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        if (config["patch_size"] != PATCH or config["spatial_merge_size"] != MERGE
                or config.get("temporal_patch_size", 1) != 1 or config.get("hidden_act") != "gelu"
                or config.get("interpolate_mode", "bilinear") != "bilinear"
                or config.get("projector_type") != "rmsnorm_mlp_adapter"):
            raise ValueError("unsupported Hy4-flash vision configuration")
        self.embeddings = Embeddings(config)
        self.layers = [VisionBlock(config) for _ in range(config["num_hidden_layers"])]
        self.perceive = Perceive(config)

    def __call__(self, patches: mx.array, grid) -> mx.array:
        """[h * w, 768] patches of one image -> [(h / 2) * (w / 2 + 1), text hidden] embeddings."""
        x = self.embeddings(patches, grid)
        for layer in self.layers:
            check_cancelled()
            x = layer(x)
        return self.perceive(x, grid)
