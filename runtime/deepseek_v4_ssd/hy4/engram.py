"""Hy4-flash Engram: n-gram hashing on the CPU and SSD-resident 4-bit tables.

Equations follow nace-ai/Hy4-flash-MLX-4bit at the pinned revision
(hy_v4_flash.py, EngramLayer.rows and _ngram_tokens). The hash multipliers and
head offsets are the precomputed values in config.json. Each table row is 96
affine 4-bit values in groups of 32; rows are read through the page cache.
"""
from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from ..io_metrics import request_rows
from .contract import ENGRAM_DIMENSION, ENGRAM_GROUP_SIZE, engram_parts, engram_path


class EngramHash:
    """Map (token, previous, ...) n-grams to rows of one layer's shared table."""

    def __init__(self, lookup_table: np.ndarray, multipliers, head_sizes, head_offsets,
                 heads_per_ngram: int, pad_id: int):
        self.table = np.asarray(lookup_table, dtype=np.int64)
        self.multipliers = np.asarray(multipliers, dtype=np.int64)
        self.head_sizes = np.asarray(head_sizes, dtype=np.int64)
        self.head_offsets = np.asarray(head_offsets, dtype=np.int64)
        self.heads_per_ngram = heads_per_ngram
        self.pad_id = pad_id
        self.max_ngram = len(self.multipliers)
        if (self.table.ndim != 1 or self.table.min() < 0
                or len(self.head_sizes) != (self.max_ngram - 1) * heads_per_ngram
                or len(self.head_offsets) != len(self.head_sizes)
                or not np.array_equal(self.head_offsets,
                                      np.concatenate([[0], np.cumsum(self.head_sizes)[:-1]]))):
            raise ValueError("invalid Hy4 Engram hash parameters")
        # comp * multiplier must stay inside int64 for every compressed token.
        if int(self.table.max()) * int(self.multipliers.max()) >= np.iinfo(np.int64).max:
            raise ValueError("Hy4 Engram hash multipliers overflow int64")

    @property
    def rows(self) -> int:
        return int(self.head_sizes.sum())

    def __call__(self, ngrams: np.ndarray) -> np.ndarray:
        """[..., max_ngram] token ids (current first) -> [..., heads] table rows."""
        n = self.table.shape[0]
        compressed = self.table[np.minimum(ngrams, n - 1)]
        compressed = np.where(ngrams < n, compressed, self.table[self.pad_id])
        mixed = compressed * self.multipliers
        ids = []
        for size in range(2, self.max_ngram + 1):
            mix = mixed[..., 0]
            for index in range(1, size):
                mix = np.bitwise_xor(mix, mixed[..., index])
            start = (size - 2) * self.heads_per_ngram
            ids.append(mix[..., None] % self.head_sizes[start:start + self.heads_per_ngram])
        return np.concatenate(ids, axis=-1) + self.head_offsets


def ngram_tokens(history: np.ndarray, tokens: np.ndarray, size: int, pad_id: int) -> np.ndarray:
    """[B, T] new ids after [B, H] earlier ids -> [B, T, size]: token, previous, ...

    Positions before the start of the sequence are the pad id.
    """
    full = np.concatenate([history, tokens], axis=1).astype(np.int64)
    base = history.shape[1]
    batch, count = tokens.shape
    out = np.full((batch, count, size), pad_id, dtype=np.int64)
    for back in range(size):
        start = max(0, back - base)
        if start < count:
            out[:, start:, back] = full[:, base + start - back:base + count - back]
    return out


class EngramTable:
    """One layer's installed table: U32 packed weights, BF16 scales and biases."""

    def __init__(self, root: Path, layer: int, rows: int):
        self.rows = rows
        self._maps = {}
        for part, dtype, shape in engram_parts(rows):
            self._maps[part] = np.memmap(root / engram_path(layer, part), mode="r",
                                         dtype=np.dtype(dtype), shape=shape)

    def __call__(self, row_ids: np.ndarray) -> mx.array:
        """[..., heads] row ids -> [..., heads, 96] BF16 embeddings."""
        flat = np.asarray(row_ids, dtype=np.int64).reshape(-1)
        if flat.size and (flat.min() < 0 or flat.max() >= self.rows):
            raise ValueError("Hy4 Engram row is outside the installed table")
        for mapped in self._maps.values():
            request_rows(mapped._mmap, flat, mapped.shape[1] * mapped.dtype.itemsize)
        weight = mx.array(np.ascontiguousarray(self._maps["weight"][flat]))
        scales = mx.array(np.ascontiguousarray(self._maps["scales"][flat])).view(mx.bfloat16)
        biases = mx.array(np.ascontiguousarray(self._maps["biases"][flat])).view(mx.bfloat16)
        values = mx.dequantize(weight, scales, biases, group_size=ENGRAM_GROUP_SIZE, bits=4)
        return values.reshape(*np.shape(row_ids), ENGRAM_DIMENSION)

    def close(self) -> None:
        for mapped in self._maps.values():
            mapped._mmap.close()
        self._maps = {}
