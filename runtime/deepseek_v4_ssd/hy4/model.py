"""Hy4-flash text backbone for the installed nace-ai affine 4-bit artifact.

Source equations: nace-ai/Hy4-flash-MLX-4bit at
5f41b03efbd7b2c8ac82ae31834424770bb44d51 (hy_v4_flash.py, an mlx-lm port of
transformers HYV4Flash) and transformers PR #50903 at
48f7d0cadec76d64936a218bf2def615da3c7cf8 for 3D M-RoPE positions.

Deliberate differences from that reference:
- Attention is absorbed MLA: queries move into the 512-wide latent space and
  the cache keeps one latent row per token, never expanded per head.
- Routed experts stream from SSD through ExpertCache; Engram rows come from
  SSD tables. Their equations are unchanged.
- Engram embeddings are not FP8 round-tripped: tencent/Hy4-flash sets
  engram_fp8_embedding to false after the revision nace-ai converted.
- No DFly2 drafting.
"""
from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort

from ..cancellation import check_cancelled
from .engram import EngramHash, ngram_tokens

# torch.nn.RMSNorm(eps=None) on BF16 inputs, as the Engram layers use it.
TORCH_RMS_EPS = float(np.finfo(np.float32).eps)
# Attention score bytes allowed per query chunk (BF16 scores plus FP32 softmax).
_SCORE_BUDGET = 512 << 20
# Queries per sliding-window attention call in prefill. Each block scores at most
# window + 63 keys instead of the whole chunk (M5 Pro: 64 was the fastest of 32-256).
_SLIDING_QUERY_BLOCK = 64


@dataclass(frozen=True)
class Hy4Args:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    swa_num_attention_heads: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    q_lora_rank: int
    kv_lora_rank: int
    rms_norm_eps: float
    n_routed_experts: int
    num_experts_per_tok: int
    routed_scaling_factor: float
    routed_expert_hidden_size: int
    swiglu_limit: float
    hc_mult: int
    hc_magnitude: float
    hc_eps: float
    sliding_window: int
    sliding: tuple[bool, ...]
    sliding_rope_theta: float
    indexed_rope_theta: float
    mrope_section: tuple[int, int, int]
    indexer_ratio: int
    indexer_heads: int
    indexer_head_dim: int
    indexer_group_topk: int
    engram_layers: tuple[int, ...]
    engram_max_ngram: int
    engram_heads_per_ngram: int
    engram_head_dim: int
    engram_pad_id: int
    engram_lookup_table_size: int
    engram_head_sizes: tuple[tuple[int, ...], ...]
    engram_head_offsets: tuple[tuple[int, ...], ...]
    engram_multipliers: tuple[tuple[int, ...], ...]
    image_token_id: int
    video_token_id: int

    @property
    def candidate_keys(self) -> int:
        """Indexed layers attend densely while they see at most this many keys."""
        return self.indexer_group_topk * self.indexer_ratio

    @classmethod
    def from_config(cls, config: dict) -> Hy4Args:
        text = config["text_config"]
        # Reject equations this backbone does not implement.
        fixed = {
            "model_type": "hy_v4_flash", "n_group": 1, "topk_group": 1, "norm_topk_prob": True,
            "moe_router_use_sigmoid": True, "moe_router_enable_expert_bias": True,
            "n_shared_experts": 1, "first_k_dense_replace": 1, "use_mla": True, "gated_mla": True,
            "learnable_sink": True, "enable_lm_head_fp32": True, "tie_word_embeddings": False,
            "compressed_indexer_key_pooling": "gated", "use_compressed_indexer": True,
            "hidden_act": "silu", "hc_mult": 4, "sandwich_norm": True, "attention_bias": False,
            "swa_qk_nope_head_dim": text["qk_nope_head_dim"],
            "swa_qk_rope_head_dim": text["qk_rope_head_dim"],
            "swa_v_head_dim": text["v_head_dim"],
        }
        for name, expected in fixed.items():
            if text.get(name) != expected:
                raise ValueError(f"unsupported Hy4-flash equation setting: {name}")
        layers = text["num_hidden_layers"]
        if text["mlp_layer_types"] != ["dense"] + ["sparse"] * (layers - 1):
            raise ValueError("unsupported Hy4-flash MLP layer pattern")
        kinds = text["layer_types"]
        if len(kinds) != layers or not set(kinds) <= {"sliding_attention", "deepseek_sparse_attention"}:
            raise ValueError("unsupported Hy4-flash attention layer types")
        rope = text["rope_parameters"]
        sections = {tuple(value["mrope_section"]) for value in rope.values()}
        if (set(rope) != {"sliding_attention", "deepseek_sparse_attention"} or len(sections) != 1
                or any(value.get("rope_type") != "default" or value.get("mrope_interleaved") is not True
                       for value in rope.values())):
            raise ValueError("unsupported Hy4-flash rotary settings")
        section = sections.pop()
        if len(section) != 3 or sum(section) != text["qk_rope_head_dim"] // 2:
            raise ValueError("Hy4-flash M-RoPE sections do not cover the rotary channels")
        engram_ids = tuple(int(i) for i in text["engram_layer_ids"])
        keys = [str(i) for i in engram_ids]
        per_ngram = text["engram_n_head_per_ngram"]
        head_dim = text["engram_n_embed_per_ngram"] // per_ngram
        return cls(
            vocab_size=text["vocab_size"], hidden_size=text["hidden_size"],
            intermediate_size=text["intermediate_size"],
            moe_intermediate_size=text["moe_intermediate_size"], num_hidden_layers=layers,
            num_attention_heads=text["num_attention_heads"],
            swa_num_attention_heads=text["swa_num_attention_heads"],
            qk_nope_head_dim=text["qk_nope_head_dim"], qk_rope_head_dim=text["qk_rope_head_dim"],
            v_head_dim=text["v_head_dim"], q_lora_rank=text["q_lora_rank"],
            kv_lora_rank=text["kv_lora_rank"], rms_norm_eps=text["rms_norm_eps"],
            n_routed_experts=text["n_routed_experts"], num_experts_per_tok=text["num_experts_per_tok"],
            routed_scaling_factor=text["routed_scaling_factor"],
            routed_expert_hidden_size=text["routed_expert_hidden_size"],
            swiglu_limit=text["swiglu_limit"], hc_mult=text["hc_mult"],
            hc_magnitude=text["hc_magnitude"], hc_eps=text["hc_eps"],
            sliding_window=text["sliding_window"],
            sliding=tuple(kind == "sliding_attention" for kind in kinds),
            sliding_rope_theta=float(rope["sliding_attention"]["rope_theta"]),
            indexed_rope_theta=float(rope["deepseek_sparse_attention"]["rope_theta"]),
            mrope_section=section,
            indexer_ratio=text["compressed_indexer_compress_ratio"],
            indexer_heads=text["compressed_indexer_num_attention_heads"],
            indexer_head_dim=text["compressed_indexer_head_dim"],
            indexer_group_topk=text["compressed_indexer_group_topk"],
            engram_layers=tuple(i - 1 for i in engram_ids),
            engram_max_ngram=text["engram_max_ngram_size"], engram_heads_per_ngram=per_ngram,
            engram_head_dim=head_dim, engram_pad_id=text["engram_pad_id"],
            engram_lookup_table_size=text.get("engram_lookup_table_size", 120_818),
            engram_head_sizes=tuple(tuple(s for order in text["engram_layer_head_vocab_sizes"][k]
                                          for s in order) for k in keys),
            engram_head_offsets=tuple(tuple(text["engram_head_offsets"][k]) for k in keys),
            engram_multipliers=tuple(tuple(text["engram_hash_multipliers"][k]) for k in keys),
            image_token_id=config["image_token_id"], video_token_id=config["video_token_id"],
        )


def rms_norm_like_torch(x: mx.array, weight: mx.array | None, eps: float) -> mx.array:
    """HYV4FlashRMSNorm: normalize in FP32, round to the input dtype, then scale."""
    xf = x.astype(mx.float32)
    y = (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)).astype(x.dtype)
    return y if weight is None else weight * y


def torch_rms_norm(x: mx.array, weight: mx.array | None) -> mx.array:
    """torch.nn.RMSNorm(eps=None): the weight multiplies in FP32 before one rounding."""
    xf = x.astype(mx.float32)
    y = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + TORCH_RMS_EPS)
    if weight is not None:
        y = y * weight.astype(mx.float32)
    return y.astype(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x):
        return rms_norm_like_torch(x, self.weight, self.eps)


class TorchRMSNorm(nn.Module):
    def __init__(self, dims: int):
        super().__init__()
        self.weight = mx.ones((dims,))

    def __call__(self, x):
        return torch_rms_norm(x, self.weight)


def _inverse_frequencies(theta: float, dims: int) -> mx.array:
    return 1.0 / (theta ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims))


class Rotary:
    """Interleaved-pair 3D M-RoPE tables for one call's positions.

    positions is [3, T] (temporal, height, width). Rotary pair j uses the
    height axis when j % 3 == 1 and j < 3 * section[1], the width axis when
    j % 3 == 2 and j < 3 * section[2], else the temporal axis. Text positions
    are equal on all axes, which is ordinary 1D RoPE.
    """

    def __init__(self, positions: mx.array, theta: float, dims: int, section):
        inverse = _inverse_frequencies(theta, dims)
        pairs = dims // 2
        axis = np.zeros(pairs, dtype=np.int32)
        index = np.arange(pairs)
        axis[(index % 3 == 1) & (index < 3 * section[1])] = 1
        axis[(index % 3 == 2) & (index < 3 * section[2])] = 2
        chosen = positions.astype(mx.float32)[mx.array(axis)]  # [pairs, T]
        frequencies = chosen.T * inverse[None, :]  # [T, pairs]
        # transformers keeps cos/sin in FP32 and rotates in FP32.
        self.cos = mx.cos(frequencies)
        self.sin = mx.sin(frequencies)

    def slice(self, start: int, end: int) -> Rotary:
        part = object.__new__(Rotary)
        part.cos, part.sin = self.cos[start:end], self.sin[start:end]
        return part

    def __call__(self, x: mx.array) -> mx.array:
        """Rotate [..., T, dims] at this call's positions."""
        xf = x.astype(mx.float32)
        shape = xf.shape
        pairs = xf.reshape(*shape[:-1], shape[-1] // 2, 2)
        x0, x1 = pairs[..., 0], pairs[..., 1]
        out = mx.stack([x0 * self.cos - x1 * self.sin, x1 * self.cos + x0 * self.sin], axis=-1)
        return out.reshape(shape).astype(x.dtype)


def rotary_tail(x: mx.array, rotary: Rotary, dims: int) -> mx.array:
    return mx.concatenate([x[..., :-dims], rotary(x[..., -dims:])], axis=-1)


class LatentCache:
    """One layer's MLA rows: normalized latent then roped key, [B, 1, S, 576].

    A sliding layer keeps only the rows later queries can still see. An
    indexed layer keeps every row, plus the indexer's token keys and the
    pooled keys of its complete groups.
    """

    step = 256

    def __init__(self, window: int | None = None):
        self.window = window
        self.keys = None
        self.offset = 0
        self.index_keys = None
        self.group_keys = None
        self.groups = 0

    @property
    def start(self) -> int:
        """Absolute slot of the first retained row."""
        if self.keys is None:
            return self.offset
        return self.offset - self.keys.shape[2] if self.window is not None else 0

    def update(self, rows: mx.array) -> tuple[mx.array, int]:
        """Append [B, 1, T, D] rows. Returns every visible row and its first slot."""
        count = rows.shape[2]
        if self.window is not None:
            start = self.start
            keys = rows if self.keys is None else mx.concatenate([self.keys, rows], axis=2)
            self.keys = keys[:, :, -(self.window - 1):] if keys.shape[2] >= self.window else keys
            self.offset += count
            return keys, start
        end = self.offset + count
        if self.keys is None or end > self.keys.shape[2]:
            capacity = (end + self.step - 1) // self.step * self.step
            grown = mx.zeros((*rows.shape[:2], capacity, rows.shape[3]), rows.dtype)
            if self.keys is not None and self.offset:
                grown[:, :, :self.offset] = self.keys[:, :, :self.offset]
            self.keys = grown
        self.keys[:, :, self.offset:end] = rows
        self.offset = end
        return self.keys[:, :, :end], 0

    def update_index_keys(self, keys: mx.array) -> mx.array:
        """Write [B, T, d] token keys at the rows just appended. Returns all of them."""
        end = self.offset
        begin = end - keys.shape[1]
        if self.index_keys is None or end > self.index_keys.shape[1]:
            capacity = self.keys.shape[2]
            grown = mx.zeros((keys.shape[0], capacity, keys.shape[2]), keys.dtype)
            if self.index_keys is not None and begin:
                grown[:, :begin] = self.index_keys[:, :begin]
            self.index_keys = grown
        self.index_keys[:, begin:end] = keys
        return self.index_keys[:, :end]

    @property
    def state(self):
        arrays = []
        if self.keys is not None:
            arrays.append(self.keys if self.window is not None else self.keys[:, :, :self.offset])
        if self.index_keys is not None:
            arrays.append(self.index_keys[:, :self.offset])
        if self.group_keys is not None:
            arrays.append(self.group_keys[:, :self.groups])
        return arrays

    @property
    def nbytes(self) -> int:
        """Bytes held, including the unused rows of preallocated buffers."""
        return sum(int(array.nbytes) for array in (self.keys, self.index_keys, self.group_keys)
                   if array is not None)

    def snapshot(self) -> dict:
        """The rows later calls can read, without spare capacity."""
        return {"window": self.window, "offset": self.offset, "groups": self.groups,
                "keys": self.state[0] if self.keys is not None else None,
                "index_keys": self.index_keys[:, :self.offset] if self.index_keys is not None else None,
                "group_keys": self.group_keys[:, :self.groups] if self.group_keys is not None else None}

    def restore(self, state: dict) -> None:
        if state["window"] != self.window:
            raise ValueError("Hy4 prompt cache layer kind does not match")
        self.offset, self.groups = int(state["offset"]), int(state["groups"])
        self.keys, self.index_keys, self.group_keys = state["keys"], state["index_keys"], state["group_keys"]


class Hy4Cache(list):
    """Per-layer caches plus the token and position history every layer shares."""

    def __init__(self, layers):
        super().__init__(layers)
        self.tokens = np.zeros((1, 0), dtype=np.int64)
        self.positions = np.zeros((3, 0), dtype=np.int64)

    @property
    def offset(self) -> int:
        return self[0].offset

    @property
    def state(self):
        return [array for layer in self for array in layer.state]

    def snapshot(self) -> dict:
        """A prompt-cache state: arrays, integers and None only."""
        return {"format": "hy4-latent-v1", "tokens": mx.array(self.tokens),
                "positions": mx.array(self.positions), "layers": [layer.snapshot() for layer in self]}

    def restore(self, state: dict) -> None:
        if state.get("format") != "hy4-latent-v1" or len(state["layers"]) != len(self):
            raise ValueError("Hy4 prompt cache state does not match this model")
        for layer, saved in zip(self, state["layers"]):
            layer.restore(saved)
        self.tokens = np.array(state["tokens"], dtype=np.int64).reshape(1, -1)
        self.positions = np.array(state["positions"], dtype=np.int64).reshape(3, -1)
        if self.tokens.shape[1] != self.offset or self.positions.shape[1] != self.offset:
            raise ValueError("Hy4 prompt cache history does not match its rows")


class HyperConnection(nn.Module):
    """hc_pre of one sublayer: [2N, N*D] mixing, FP32."""

    def __init__(self, a: Hy4Args):
        super().__init__()
        n = a.hc_mult
        self.hc_fn = mx.zeros((2 * n, n * a.hidden_size), dtype=mx.float32)
        self.hc_base = mx.zeros((2 * n,), dtype=mx.float32)
        self.hc_scale = mx.zeros((2,), dtype=mx.float32)
        self.n, self.eps, self.hc_eps, self.magnitude = n, a.rms_norm_eps, a.hc_eps, a.hc_magnitude

    def __call__(self, streams: mx.array):
        B, T, N, D = streams.shape
        flat = streams.reshape(B, T, N * D).astype(mx.float32)
        scale = mx.rsqrt(mx.mean(flat * flat, axis=-1, keepdims=True) + self.eps)
        mixes = (flat @ self.hc_fn.T) * scale
        pre = mx.sigmoid(mixes[..., :self.n] * self.hc_scale[0] + self.hc_base[:self.n]) + self.hc_eps
        post = self.magnitude * mx.sigmoid(mixes[..., self.n:] * self.hc_scale[1]
                                           + self.hc_base[self.n:]) + self.hc_eps
        out = mx.sum(pre[..., None] * streams.astype(mx.float32), axis=2)
        return post, out.astype(streams.dtype)


class HCWrap(nn.Module):
    def __init__(self, a: Hy4Args):
        super().__init__()
        self.hc_pre = HyperConnection(a)


class HyperHead(nn.Module):
    def __init__(self, a: Hy4Args):
        super().__init__()
        n = a.hc_mult
        self.hc_head_fn = mx.zeros((n, n * a.hidden_size), dtype=mx.float32)
        self.hc_head_base = mx.zeros((n,), dtype=mx.float32)
        self.hc_head_scale = mx.zeros((1,), dtype=mx.float32)
        self.eps, self.hc_eps = a.rms_norm_eps, a.hc_eps

    def __call__(self, x: mx.array) -> mx.array:
        B, T, N, D = x.shape
        flat = x.reshape(B, T, N * D).astype(mx.float32)
        scale = mx.rsqrt(mx.mean(flat * flat, axis=-1, keepdims=True) + self.eps)
        mixes = (flat @ self.hc_head_fn.T) * scale
        pre = mx.sigmoid(mixes * self.hc_head_scale + self.hc_head_base) + self.hc_eps
        return mx.sum(pre[..., None] * x.astype(mx.float32), axis=2).astype(x.dtype)


class CompressedIndexer(nn.Module):
    """Pick the key groups an indexed-layer query attends to.

    Every `ratio` token keys pool into one roped group key. A query recalls
    its own group and the group_topk - 1 highest-scoring complete earlier
    groups. Only used once a layer sees more than candidate_keys keys; below
    that every earlier group is recalled and attention is dense.
    """

    def __init__(self, a: Hy4Args):
        super().__init__()
        h, d = a.indexer_heads, a.indexer_head_dim
        self.query_projection = nn.Linear(a.q_lora_rank, h * d, bias=False)
        self.head_weight_projection = nn.Linear(a.hidden_size, h, bias=False)
        self.token_key_projection = nn.Linear(a.hidden_size, d, bias=False)
        self.token_key_norm = RMSNorm(d, a.rms_norm_eps)
        self.key_value_projection = nn.Linear(d, d, bias=False)
        self.key_gate_projection = nn.Linear(d, d, bias=False)
        self.key_norm = RMSNorm(d, a.rms_norm_eps)
        self.intra_group_ape = mx.zeros((a.indexer_ratio, d), dtype=mx.float32)
        self.ratio, self.heads, self.head_dim = a.indexer_ratio, h, d
        self.group_topk = a.indexer_group_topk
        self.rope = a.qk_rope_head_dim

    def pool(self, token_keys: mx.array, rotary: Rotary) -> mx.array:
        """[B, G * ratio, d] token keys -> [B, G, d] group keys roped at each group's first token."""
        B, n, d = token_keys.shape
        groups = n // self.ratio
        x = token_keys.reshape(B, groups, self.ratio, d).astype(mx.float32)
        gates = mx.softmax(self.key_gate_projection(x) + self.intra_group_ape, axis=2)
        pooled = mx.sum(self.key_value_projection(x) * gates, axis=2)
        keys = self.key_norm(pooled).astype(token_keys.dtype)
        return rotary_tail(keys, rotary, self.rope)

    def recall(self, x, q_resid, group_keys, rotary: Rotary, slots: mx.array, key_count: int):
        """[B, T, key_count] bool: the key slots each query recalled."""
        B, T, _ = x.shape
        H, d, r = self.heads, self.head_dim, self.ratio
        q = self.query_projection(q_resid).reshape(B, T, H, d).transpose(0, 2, 1, 3)
        q = rotary_tail(q, rotary, self.rope).astype(mx.float32)
        weights = self.head_weight_projection(x).astype(mx.float32) * (H ** -0.5 * d ** -0.5)
        scores = mx.maximum(q @ group_keys.astype(mx.float32)[:, None].transpose(0, 1, 3, 2), 0.0)
        logits = (weights[:, :, None, :] @ scores.transpose(0, 2, 1, 3)).squeeze(-2)  # [B, T, G]
        groups = group_keys.shape[1]
        own = slots // r
        logits = mx.where(mx.arange(groups)[None, :] >= own[:, None], -mx.inf, logits)
        count = min(self.group_topk - 1, groups)
        picked = mx.argpartition(-logits, count - 1, axis=-1)[..., :count]
        total = (key_count + r - 1) // r
        selected = mx.put_along_axis(mx.zeros((B, T, total), dtype=mx.bool_), picked,
                                     mx.array(True), axis=-1)
        selected = selected | (mx.arange(total)[None, :] == own[:, None])
        return mx.take(selected, mx.arange(key_count) // r, axis=-1)


class _Context:
    """One forward call: its slots and rotary tables, shared by every layer."""

    def __init__(self, offset: int, count: int, positions: np.ndarray, a: Hy4Args, cache: Hy4Cache | None):
        self.offset, self.count = offset, count
        self.slots = mx.arange(offset, offset + count)
        rope = a.qk_rope_head_dim
        values = mx.array(positions)
        self.rotary = {True: Rotary(values, a.sliding_rope_theta, rope, a.mrope_section),
                       False: Rotary(values, a.indexed_rope_theta, rope, a.mrope_section)}
        # Every position so far, this call's included; group keys rope at their first token.
        self._args = a
        self._history = cache.positions if cache is not None else positions

    def slice(self, start: int, end: int) -> _Context:
        """The context of rows start..end-1 of this call, for chunked layer-major prefill."""
        part = object.__new__(_Context)
        part.offset, part.count = self.offset + start, end - start
        part.slots = self.slots[start:end]
        part.rotary = {key: value.slice(start, end) for key, value in self.rotary.items()}
        part._args, part._history = self._args, self._history
        return part

    def group_rotary(self, first: int, last: int) -> Rotary:
        """Indexed rotary tables at the first token of groups first..last-1."""
        r = self._args.indexer_ratio
        positions = mx.array(self._history[:, first * r:last * r:r])
        return Rotary(positions, self._args.indexed_rope_theta, self._args.qk_rope_head_dim,
                      self._args.mrope_section)


class Attention(nn.Module):
    def __init__(self, a: Hy4Args, sliding: bool):
        super().__init__()
        self.sliding = sliding
        self.heads = H = a.swa_num_attention_heads if sliding else a.num_attention_heads
        self.nope, self.rope, self.v_dim = a.qk_nope_head_dim, a.qk_rope_head_dim, a.v_head_dim
        self.rank = a.kv_lora_rank
        self.scale = (self.nope + self.rope) ** -0.5
        self.window = a.sliding_window
        self.candidate_keys = a.candidate_keys
        self.q_a_proj = nn.Linear(a.hidden_size, a.q_lora_rank, bias=False)
        self.q_a_layernorm = RMSNorm(a.q_lora_rank, a.rms_norm_eps)
        self.q_b_proj = nn.Linear(a.q_lora_rank, H * (self.nope + self.rope), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(a.hidden_size, self.rank + self.rope, bias=False)
        self.kv_a_layernorm = RMSNorm(self.rank, a.rms_norm_eps)
        self.kv_b_proj = nn.Linear(self.rank, H * (self.nope + self.v_dim), bias=False)
        self.linear_gate = nn.Linear(a.hidden_size, H * self.v_dim, bias=False)
        self.o_proj = nn.Linear(H * self.v_dim, a.hidden_size, bias=False)
        self.post_proj_norm = RMSNorm(a.hidden_size, a.rms_norm_eps)
        self.learnable_sink_param = mx.zeros((H,), dtype=mx.float32)
        if not sliding:
            self.compressed_indexer = CompressedIndexer(a)

    def __call__(self, x: mx.array, context: _Context, cache: LatentCache | None, *, cache_only=False):
        B, T, _ = x.shape
        H = self.heads
        rotary = context.rotary[self.sliding]
        q_resid = self.q_a_layernorm(self.q_a_proj(x))
        ckv = self.kv_a_proj_with_mqa(x)
        latent = self.kv_a_layernorm(ckv[..., :self.rank])
        rows = mx.concatenate([latent, rotary(ckv[..., self.rank:])], axis=-1)[:, None]
        if cache is None:
            keys, start = rows, context.offset
        else:
            keys, start = cache.update(rows)
        recall = None
        if not self.sliding:
            recall = self._indexer(x, q_resid, context, cache, keys.shape[2])
        if cache_only:
            return None

        q = self.q_b_proj(q_resid).reshape(B, T, H, self.nope + self.rope).transpose(0, 2, 1, 3)
        weight = self.kv_b_proj.weight.reshape(H, self.nope + self.v_dim, self.rank)
        # q_nope . (W_k latent) == (q_nope W_k) . latent: score in latent space.
        queries = mx.concatenate([q[..., :self.nope] @ weight[:, :self.nope],
                                  rotary(q[..., self.nope:])], axis=-1)
        values = keys[..., :self.rank]
        sinks = self.learnable_sink_param.astype(queries.dtype)
        S = keys.shape[2]
        # Sliding queries score only the keys their block can see.
        chunk = (_SLIDING_QUERY_BLOCK if self.sliding and T > 1
                 else max(1, min(T, _SCORE_BUDGET // max(1, 6 * H * S))))
        outputs = []
        for begin in range(0, T, chunk):
            end = min(T, begin + chunk)
            first, last = 0, S
            if self.sliding and T > 1:
                first = max(0, context.offset + begin - self.window + 1 - start)
                last = context.offset + end - start
            kpos = mx.arange(start + first, start + last)[None, :]
            mask = None
            if T > 1:
                # One decode query sees exactly its window or every key.
                qpos = context.slots[begin:end, None]
                mask = kpos <= qpos
                if self.sliding:
                    mask = mask & (kpos > qpos - self.window)
            if recall is not None:
                part = recall(begin, end)
                mask = part if mask is None else mask[None] & part
                mask = mask[:, None]
            outputs.append(mx.fast.scaled_dot_product_attention(
                queries[:, :, begin:end], keys[:, :, first:last], values[:, :, first:last],
                scale=self.scale, mask=mask, sinks=sinks))
        out = outputs[0] if len(outputs) == 1 else mx.concatenate(outputs, axis=2)
        out = out @ weight[:, self.nope:].swapaxes(-1, -2)  # latent -> per-head values
        gate = self.linear_gate(x).reshape(B, T, H, self.v_dim)
        out = out.transpose(0, 2, 1, 3) * mx.sigmoid(gate)
        return self.post_proj_norm(self.o_proj(out.reshape(B, T, H * self.v_dim)))

    def _indexer(self, x, q_resid, context: _Context, cache: LatentCache | None, key_count: int):
        """A recall function over query rows once the layer sees more than candidate_keys keys."""
        indexer = self.compressed_indexer
        r = indexer.ratio
        token_keys = indexer.token_key_projection(x)
        token_keys = indexer.token_key_norm(token_keys)
        if cache is not None:
            token_keys = cache.update_index_keys(token_keys)
        if key_count <= self.candidate_keys:
            return None
        groups = key_count // r
        if cache is None:
            group_keys = indexer.pool(token_keys[:, :groups * r], context.group_rotary(0, groups))
        else:
            valid = min(cache.groups, (cache.offset - x.shape[1]) // r)
            if cache.group_keys is None or cache.group_keys.shape[1] < groups:
                capacity = cache.index_keys.shape[1] // r
                grown = mx.zeros((x.shape[0], capacity, token_keys.shape[-1]), token_keys.dtype)
                if valid:
                    grown[:, :valid] = cache.group_keys[:, :valid]
                cache.group_keys = grown
            if groups > valid:
                cache.group_keys[:, valid:groups] = indexer.pool(
                    token_keys[:, valid * r:groups * r], context.group_rotary(valid, groups))
            cache.groups = groups
            group_keys = cache.group_keys[:, :groups]
        rotary = context.rotary[False]

        def recall(begin: int, end: int) -> mx.array:
            return indexer.recall(x[:, begin:end], q_resid[:, begin:end], group_keys,
                                  rotary.slice(begin, end), context.slots[begin:end], key_count)
        return recall


class MLP(nn.Module):
    def __init__(self, a: Hy4Args, intermediate: int, post_norm: bool):
        super().__init__()
        self.gate_proj = nn.Linear(a.hidden_size, intermediate, bias=False)
        self.up_proj = nn.Linear(a.hidden_size, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, a.hidden_size, bias=False)
        if post_norm:
            self.post_fc2_norm = RMSNorm(a.hidden_size, a.rms_norm_eps)

    def __call__(self, x):
        y = self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))
        return self.post_fc2_norm(y) if "post_fc2_norm" in self else y


class Router(nn.Module):
    def __init__(self, a: Hy4Args):
        super().__init__()
        self.weight = mx.zeros((a.n_routed_experts, a.hidden_size))
        self.e_score_correction_bias = mx.zeros((a.n_routed_experts,), dtype=mx.float32)
        self.top_k = a.num_experts_per_tok
        self.scaling = a.routed_scaling_factor

    def __call__(self, x):
        scores = mx.sigmoid(x.astype(mx.float32) @ self.weight.astype(mx.float32).T)
        choice = scores + self.e_score_correction_bias
        indices = mx.argpartition(-choice, self.top_k - 1, axis=-1)[..., :self.top_k]
        weights = mx.take_along_axis(scores, indices, axis=-1)
        weights = weights / (mx.sum(weights, axis=-1, keepdims=True) + 1e-20)
        return indices, weights * self.scaling


def _clamped_swiglu(gate_up: mx.array, limit: float) -> mx.array:
    gate, up = mx.split(gate_up, 2, axis=-1)
    return nn.silu(mx.minimum(gate, limit)) * mx.clip(up, -limit, limit)


class StreamingAffineExperts(nn.Module):
    """Routed experts read from ExpertCache: fused gate/up, clamped SwiGLU, down."""

    def __init__(self, layer: int, cache, limit: float, group_size: int, bits: int):
        super().__init__()
        self.layer, self.cache = layer, cache
        self.limit, self.group_size, self.bits = limit, group_size, bits

    def _matmul(self, x, weight, scales, biases):
        return mx.quantized_matmul(x, weight, scales, biases, transpose=True,
                                   group_size=self.group_size, bits=self.bits)

    def _expert(self, x, weights):
        hidden = _clamped_swiglu(self._matmul(x, weights.gate_up, weights.gate_up_scales,
                                              weights.gate_up_biases), self.limit)
        return self._matmul(hidden, weights.down, weights.down_scales, weights.down_biases)

    def _gather_qmm(self, x: mx.array, indices: mx.array, batched) -> mx.array:
        """Every routed expert of a layer-major batch in two gather_qmm calls."""
        source = mx.expand_dims(x, (-2, -3))
        do_sort = indices.size >= 64
        selected, inverse = indices, None
        if do_sort:
            source, selected, inverse = _gather_sort(source, indices)
        hidden = mx.gather_qmm(source, batched.gate_up, batched.gate_up_scales, batched.gate_up_biases,
                               rhs_indices=selected, transpose=True, group_size=self.group_size,
                               bits=self.bits, sorted_indices=do_sort)
        hidden = _clamped_swiglu(hidden, self.limit)
        out = mx.gather_qmm(hidden, batched.down, batched.down_scales, batched.down_biases,
                            rhs_indices=selected, transpose=True, group_size=self.group_size,
                            bits=self.bits, sorted_indices=do_sort)
        if do_sort:
            out = _scatter_unsort(out, inverse, indices.shape)
        return out.squeeze(-2)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        """[B, T, latent] inputs and [B, T, k] experts -> [B, T, k, latent]."""
        tracing = getattr(self.cache, "route_trace_enabled", False)
        current = getattr(self.cache, "current_batched", None)
        batched = current(self.layer) if callable(current) else None
        if batched is not None:
            if tracing:
                self.cache.record_routes(self.layer, np.asarray(indices, dtype=np.int32))
            return self._gather_qmm(x, indices, batched)
        selected = np.asarray(indices, dtype=np.int32)
        if tracing:
            self.cache.record_routes(self.layer, selected)
        flat_selected = selected.reshape(-1)
        if x.shape[0] * x.shape[1] == 1:
            if getattr(self.cache, "ready_expert_decode", False):
                outputs = {}
                for expert, weights in self.cache.iter_ready(self.layer, flat_selected.tolist()):
                    output = self._expert(x, weights)
                    mx.async_eval(output)
                    outputs[expert] = output
                ordered = [outputs[int(expert)] for expert in flat_selected]
            else:
                resident = self.cache.get_many(self.layer, flat_selected.tolist())
                ordered = [self._expert(x, resident.individual_weights[resident.slots[int(expert)]])
                           for expert in flat_selected]
            return mx.stack(ordered, axis=-2)
        resident = self.cache.get_many(self.layer, flat_selected.tolist())
        order = np.argsort(flat_selected, kind="stable")
        boundaries = np.flatnonzero(np.diff(flat_selected[order])) + 1
        flat_x = x.reshape(-1, x.shape[-1])
        outputs = []
        for positions in np.split(order, boundaries):
            expert = int(flat_selected[positions[0]])
            weights = resident.individual_weights[resident.slots[expert]]
            source = mx.take(flat_x, mx.array(positions // selected.shape[-1]), axis=0)
            outputs.append(self._expert(source, weights))
        grouped = mx.concatenate(outputs, axis=0)
        restored = mx.take(grouped, mx.array(np.argsort(order)), axis=0)
        return restored.reshape(*selected.shape, -1)


class MoE(nn.Module):
    """LatentMoE: routed experts run in a 1536-wide latent space beside one shared expert."""

    def __init__(self, a: Hy4Args, expert_layer: int, expert_cache, group_size: int, bits: int):
        super().__init__()
        self.gate = Router(a)
        latent = a.routed_expert_hidden_size
        self.switch_mlp = StreamingAffineExperts(expert_layer, expert_cache, a.swiglu_limit,
                                                 group_size, bits)
        self.shared_experts = MLP(a, a.moe_intermediate_size, post_norm=False)
        self.routed_expert_down_proj = nn.Linear(a.hidden_size, latent, bias=False)
        self.routed_expert_up_proj = nn.Linear(latent, a.hidden_size, bias=False)
        self.combine_output_norm = RMSNorm(a.hidden_size, a.rms_norm_eps)

    def __call__(self, x):
        indices, weights = self.gate(x)
        routed = self.switch_mlp(self.routed_expert_down_proj(x), indices)
        routed = mx.sum(routed * weights[..., None], axis=-2).astype(x.dtype)
        return self.combine_output_norm(self.routed_expert_up_proj(routed) + self.shared_experts(x))


class EngramLayer(nn.Module):
    def __init__(self, a: Hy4Args, ordinal: int):
        super().__init__()
        heads = len(a.engram_head_sizes[ordinal])
        size = (a.engram_max_ngram - 1) * a.engram_heads_per_ngram * a.engram_head_dim
        D = a.hidden_size
        self.hidden, self.hc_mult = D, a.hc_mult
        self.lookup_table = mx.zeros((a.engram_lookup_table_size,), dtype=mx.int32)
        self.lookup_per_head_norms = [TorchRMSNorm(a.engram_head_dim) for _ in range(heads)]
        self.value_proj = nn.Linear(size, D)
        self.key_projs = [nn.Linear(size, D) for _ in range(a.hc_mult)]
        self.norm_key = [TorchRMSNorm(D) for _ in range(a.hc_mult)]
        self.norm_query = [TorchRMSNorm(D) for _ in range(a.hc_mult)]
        self.unified_pre_gamma = mx.ones((D,))
        self.unified_per_hc_scales = [mx.zeros((D,)) for _ in range(a.hc_mult)]

    def __call__(self, h: mx.array, embeddings: mx.array, keep: mx.array) -> mx.array:
        B, T = embeddings.shape[:2]
        norms = mx.stack([norm.weight for norm in self.lookup_per_head_norms])
        emb = torch_rms_norm(embeddings.astype(h.dtype), norms).reshape(B, T, -1)
        gates = []
        for c in range(self.hc_mult):
            key = self.norm_key[c](self.key_projs[c](emb))
            query = self.norm_query[c](h[:, :, c])
            g = mx.sum((key * query).astype(mx.float32), axis=-1).astype(h.dtype)
            g = (g.astype(mx.float32) * (self.hidden ** -0.5)).astype(h.dtype)
            g = mx.sqrt(mx.maximum(mx.abs(g), mx.array(1e-6, g.dtype))) * mx.sign(g)
            gates.append(mx.sigmoid(g))
        gates = mx.stack(gates, axis=2)[..., None]
        main = self.unified_pre_gamma * torch_rms_norm(self.value_proj(emb), None)
        branch = mx.stack([scale * main for scale in self.unified_per_hc_scales], axis=2)
        out = gates * main[:, :, None, :] + branch
        return mx.where(keep[:, :, None, None], out, mx.zeros_like(out))


class DecoderLayer(nn.Module):
    def __init__(self, a: Hy4Args, index: int, expert_cache, group_size: int, bits: int):
        super().__init__()
        self.sliding = a.sliding[index]
        self.self_attn = Attention(a, self.sliding)
        self.mlp = (MLP(a, a.intermediate_size, post_norm=True) if index == 0
                    else MoE(a, index - 1, expert_cache, group_size, bits))
        self.input_layernorm = RMSNorm(a.hidden_size, a.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(a.hidden_size, a.rms_norm_eps)
        self.hc_attn_layer = HCWrap(a)
        self.hc_mlp_layer = HCWrap(a)
        self.engram_ordinal = a.engram_layers.index(index) if index in a.engram_layers else None
        if self.engram_ordinal is not None:
            self.engram_layer = EngramLayer(a, self.engram_ordinal)

    def attention_block(self, h, context, cache, engram=None, *, cache_only=False):
        """Engram, then the attention sublayer. With cache_only, fill the cache and return None."""
        check_cancelled()
        dtype = h.dtype
        if engram is not None:
            h = h + self.engram_layer(h, *engram)
        post, x = self.hc_attn_layer.hc_pre(h)
        x = self.self_attn(self.input_layernorm(x), context, cache, cache_only=cache_only)
        if cache_only:
            return None
        return (post[..., None] * x.astype(mx.float32)[:, :, None, :] + h.astype(mx.float32)).astype(dtype)

    def mlp_block(self, h):
        """The MLP or MoE sublayer; independent per token."""
        post, x = self.hc_mlp_layer.hc_pre(h)
        x = self.mlp(self.post_attention_layernorm(x))
        return (post[..., None] * x.astype(mx.float32)[:, :, None, :] + h.astype(mx.float32)).astype(h.dtype)

    def __call__(self, h, context, cache, engram=None, *, cache_only=False):
        h = self.attention_block(h, context, cache, engram, cache_only=cache_only)
        return None if cache_only else self.mlp_block(h)


class Backbone(nn.Module):
    def __init__(self, a: Hy4Args, expert_cache, group_size: int, bits: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(a.vocab_size, a.hidden_size)
        self.layers = [DecoderLayer(a, i, expert_cache, group_size, bits)
                       for i in range(a.num_hidden_layers)]
        self.norm = RMSNorm(a.hidden_size, a.rms_norm_eps)
        self.hc_head = HyperHead(a)


class _EngramInputs:
    """One call's Engram rows, read from the tables only when their layer runs."""

    def __init__(self, ngrams, keep, tables):
        self._ngrams, self._keep, self._tables = ngrams, keep, tables

    def get(self, layer):
        entry = self._tables.get(layer)
        if entry is None:
            return None
        table, hashing = entry
        return table(hashing(self._ngrams)), self._keep


class Model(nn.Module):
    def __init__(self, args: Hy4Args, expert_cache, engram_tables=(), *, group_size=64, bits=4):
        super().__init__()
        self.args = args
        self.model = Backbone(args, expert_cache, group_size, bits)
        self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)
        # SSD tables are not module parameters; they are owned and closed by the support.
        self._engram_tables = tuple(engram_tables)
        self._engram_hashes = None
        self._skip_ids = np.array([args.image_token_id, args.video_token_id, args.engram_pad_id])

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self) -> Hy4Cache:
        return Hy4Cache([LatentCache(self.args.sliding_window if layer.sliding else None)
                         for layer in self.layers])

    def engram_hashes(self) -> tuple[EngramHash, ...]:
        if self._engram_hashes is None:
            a = self.args
            self._engram_hashes = tuple(
                EngramHash(np.array(self.layers[layer].engram_layer.lookup_table), a.engram_multipliers[i],
                           a.engram_head_sizes[i], a.engram_head_offsets[i],
                           a.engram_heads_per_ngram, a.engram_pad_id)
                for i, layer in enumerate(a.engram_layers))
        return self._engram_hashes

    def begin(self, tokens: mx.array, cache: Hy4Cache | None, rope_positions=None):
        """Record one call's tokens and positions. Returns its context and Engram inputs."""
        a = self.args
        if tokens.ndim != 2:
            raise ValueError("Hy4-flash expects a batch of token IDs")
        B, T = tokens.shape
        offset = cache.offset if cache is not None else 0
        if rope_positions is not None:
            positions = rope_positions(offset, T)
        else:
            positions = np.broadcast_to(np.arange(offset, offset + T), (3, T))
        ids = np.array(tokens.astype(mx.int64), dtype=np.int64)
        history = np.zeros((B, 0), dtype=np.int64)
        if cache is not None:
            if cache.tokens.shape[1] != offset or cache.positions.shape[1] != offset:
                raise ValueError("Hy4 cache history does not match its offset")
            history = cache.tokens
            cache.tokens = np.concatenate([cache.tokens, ids], axis=1)
            cache.positions = np.concatenate([cache.positions, positions], axis=1)
        context = _Context(offset, T, np.ascontiguousarray(positions), a, cache)
        if not self._engram_tables:
            return context, _EngramInputs(None, None, {})
        ngrams = ngram_tokens(history, ids, a.engram_max_ngram, a.engram_pad_id)
        keep = mx.array(~np.isin(ids, self._skip_ids))
        tables = dict(zip(a.engram_layers, zip(self._engram_tables, self.engram_hashes())))
        return context, _EngramInputs(ngrams, keep, tables)

    def __call__(self, tokens, cache=None, *, input_embeddings=None, rope_positions=None):
        a = self.args
        if cache is not None and len(cache) != len(self.layers):
            raise ValueError("Hy4 cache layer count mismatch")
        if input_embeddings is not None and input_embeddings.shape != (*tokens.shape, a.hidden_size):
            raise ValueError("Hy4 embeddings must align with every prompt token")
        context, engram = self.begin(tokens, cache, rope_positions)
        x = self.model.embed_tokens(tokens) if input_embeddings is None else input_embeddings
        h = mx.broadcast_to(x[:, :, None, :], (*x.shape[:2], a.hc_mult, a.hidden_size))
        for index, layer in enumerate(self.layers):
            h = layer(h, context, cache[index] if cache is not None else None, engram.get(index))
        return self.logits(h)

    def prepare_head(self) -> None:
        """Keep FP32 copies of the quantized head's scales and biases (enable_lm_head_fp32)."""
        head = self.lm_head
        if isinstance(head, nn.QuantizedLinear):
            self._head_fp32 = (head.scales.astype(mx.float32), head.biases.astype(mx.float32))
            mx.eval(*self._head_fp32)

    def logits(self, h: mx.array) -> mx.array:
        """Hyper head, final norm and the FP32 language-model head."""
        h = self.model.norm(self.model.hc_head(h)).astype(mx.float32)
        head = self.lm_head
        if isinstance(head, nn.QuantizedLinear):
            scales, biases = getattr(self, "_head_fp32", None) or (
                head.scales.astype(mx.float32), head.biases.astype(mx.float32))
            return mx.quantized_matmul(h, head.weight, scales, biases, transpose=True,
                                       group_size=head.group_size, bits=head.bits, mode=head.mode)
        return h @ head.weight.astype(mx.float32).T
