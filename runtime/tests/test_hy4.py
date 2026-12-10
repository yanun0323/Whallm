"""Hy4-flash runtime: equations against an independent reference of the nace-ai port.

The reference below follows nace-ai/Hy4-flash-MLX-4bit hy_v4_flash.py at the
pinned revision: expanded (not absorbed) MLA, dense masks, a per-query
indexer, the n-gram loop and dense dequantized experts. It runs on a small
random model in FP32 and shares only the module weights with the runtime.
"""
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

from deepseek_v4_ssd.expert_cache import (AffineBatchedExperts, AffineExpertWeights, ResidentExperts,
                                          _SlotPool)
from deepseek_v4_ssd.expert_layout import AffineGateUpLayout, batched_layer_layout
from deepseek_v4_ssd.hy4 import contract
from deepseek_v4_ssd.hy4 import engram as engram_module
from deepseek_v4_ssd.hy4 import model as hy4_model
from deepseek_v4_ssd.hy4.codec import (Hy4Codec, Hy4ToolStreamParser, escape_text, split_output,
                                       unescape_text)
from deepseek_v4_ssd.hy4.engram import EngramHash, EngramTable, ngram_tokens
from deepseek_v4_ssd.hy4.model import Hy4Args, Model, Rotary
from deepseek_v4_ssd.manifest import Tensor
from deepseek_v4_ssd.model_support import get_support
from deepseek_v4_ssd.tool_codec import ToolChoice

LAYERS = 5
SLIDING = [False, False, True, True, False]
ENGRAM_HEAD_SIZES = [[11, 13], [17, 19]]


def tiny_config():
    sizes = [s for order in ENGRAM_HEAD_SIZES for s in order]
    offsets = [0, *np.cumsum(sizes)[:-1].tolist()]
    text = {
        "model_type": "hy_v4_flash", "vocab_size": 96, "hidden_size": 64, "intermediate_size": 48,
        "moe_intermediate_size": 32, "num_hidden_layers": LAYERS, "num_attention_heads": 2,
        "swa_num_attention_heads": 4, "qk_nope_head_dim": 8, "qk_rope_head_dim": 8,
        "v_head_dim": 8, "swa_qk_nope_head_dim": 8, "swa_qk_rope_head_dim": 8,
        "swa_v_head_dim": 8, "q_lora_rank": 32, "kv_lora_rank": 16, "rms_norm_eps": 1e-5,
        "n_routed_experts": 8, "num_experts_per_tok": 2, "routed_scaling_factor": 2.5,
        "routed_expert_hidden_size": 32, "swiglu_limit": 1.5, "hc_mult": 4, "hc_magnitude": 2.0,
        "hc_eps": 1e-6, "sliding_window": 6,
        "layer_types": ["sliding_attention" if s else "deepseek_sparse_attention" for s in SLIDING],
        "mlp_layer_types": ["dense"] + ["sparse"] * (LAYERS - 1),
        "rope_parameters": {
            "sliding_attention": {"mrope_interleaved": True, "mrope_section": [2, 1, 1],
                                  "rope_theta": 10000, "rope_type": "default"},
            "deepseek_sparse_attention": {"mrope_interleaved": True, "mrope_section": [2, 1, 1],
                                          "rope_theta": 1000000, "rope_type": "default"}},
        "compressed_indexer_compress_ratio": 4, "compressed_indexer_num_attention_heads": 8,
        "compressed_indexer_head_dim": 16, "compressed_indexer_group_topk": 3,
        "compressed_indexer_key_pooling": "gated", "use_compressed_indexer": True,
        "engram_layer_ids": [2], "engram_max_ngram_size": 3, "engram_n_head_per_ngram": 2,
        "engram_n_embed_per_ngram": 16, "engram_pad_id": 2, "engram_lookup_table_size": 90,
        "engram_layer_head_vocab_sizes": {"2": ENGRAM_HEAD_SIZES},
        "engram_head_offsets": {"2": offsets},
        "engram_hash_multipliers": {"2": [12345, 6789, 1011]},
        "n_group": 1, "topk_group": 1, "norm_topk_prob": True, "moe_router_use_sigmoid": True,
        "moe_router_enable_expert_bias": True, "n_shared_experts": 1, "first_k_dense_replace": 1,
        "use_mla": True, "gated_mla": True, "learnable_sink": True, "enable_lm_head_fp32": True,
        "tie_word_embeddings": False, "hidden_act": "silu", "sandwich_norm": True,
        "attention_bias": False,
    }
    return {"text_config": text, "image_token_id": 90, "video_token_id": 91}


class FakeTable:
    """An in-memory Engram table with the installed call shape."""

    def __init__(self, rows, dim, seed):
        self.values = mx.random.normal((rows, dim), key=mx.random.key(seed)) * 0.5

    def __call__(self, row_ids):
        return self.values[mx.array(np.asarray(row_ids))]


class FakeExperts:
    ready_expert_decode = False

    def __init__(self, args, seed=3):
        key = mx.random.key(seed)
        latent, inner = args.routed_expert_hidden_size, args.moe_intermediate_size
        self.weights, self.dense = {}, {}
        for layer in range(args.num_hidden_layers - 1):
            for expert in range(args.n_routed_experts):
                key, a, b = mx.random.split(key, 3)
                gate_up = mx.random.normal((2 * inner, latent), key=a) * 0.3
                down = mx.random.normal((latent, inner), key=b) * 0.3
                q_gate_up = mx.quantize(gate_up, group_size=32, bits=4)
                q_down = mx.quantize(down, group_size=32, bits=4)
                self.weights[layer, expert] = AffineExpertWeights(*q_gate_up, *q_down)
                self.dense[layer, expert] = (mx.dequantize(*q_gate_up, group_size=32, bits=4),
                                             mx.dequantize(*q_down, group_size=32, bits=4))
        self.layers_used = set()

    def get_many(self, layer, experts):
        unique = sorted(set(experts))
        self.layers_used.add(layer)
        return ResidentExperts(tuple(self.weights[layer, e] for e in unique),
                               {e: i for i, e in enumerate(unique)})

    def pin_layer(self, layer):
        return nullcontext()


class BatchedFakeExperts(FakeExperts):
    """FakeExperts with the ExpertCache layer-major batching interface."""

    def __init__(self, args, seed=3):
        super().__init__(args, seed)
        self.experts = args.n_routed_experts
        self.current, self.prefetched, self.batched_layers, self.events = None, set(), [], []

    def release_prefill_slots(self):
        self.events.append("release")

    @contextmanager
    def reuse_layer_buffers(self):
        self.events.append("reuse")
        yield
        self.prefetched.clear()

    def prefetch_layer(self, layer, experts=None):
        self.prefetched.add(layer)

    @contextmanager
    def batched_layer(self, layer, enabled=True, experts=None):
        if layer not in self.prefetched:
            raise AssertionError(f"layer {layer} was not prefetched")
        self.prefetched.discard(layer)
        parts = [self.weights[layer, e] for e in range(self.experts)]
        stacked = AffineBatchedExperts(*(mx.stack([getattr(w, f) for w in parts])
                                         for f in AffineBatchedExperts.__dataclass_fields__))
        self.current = (layer, stacked)
        self.batched_layers.append(layer)
        try:
            yield stacked
        finally:
            self.current = None

    def current_batched(self, layer):
        return self.current[1] if self.current is not None and self.current[0] == layer else None


def tiny_model(seed=0):
    args = Hy4Args.from_config(tiny_config())
    experts = FakeExperts(args)
    tables = [FakeTable(sum(sum(o) for o in ENGRAM_HEAD_SIZES), args.engram_head_dim, 7)]
    model = Model(args, experts, tables, group_size=32, bits=4)
    key = mx.random.key(seed)
    params = []
    for name, value in tree_flatten(model.parameters()):
        key, sub = mx.random.split(key)
        if name.endswith("lookup_table"):
            value = mx.random.randint(0, 40, value.shape, key=sub).astype(mx.int32)
        elif name.endswith(("norm.weight", "layernorm.weight")) or ".norm_" in name or "lookup_per_head" in name:
            value = 1 + 0.1 * mx.random.normal(value.shape, key=sub)
        else:
            value = 0.2 * mx.random.normal(value.shape, key=sub)
        params.append((name, value.astype(mx.int32 if name.endswith("lookup_table") else mx.float32)))
    model.update(tree_unflatten(params))
    mx.eval(model.parameters())
    return model, experts


# ---- reference (nace-ai hy_v4_flash.py equations, no cache) ----

def ref_rope(x, positions, theta):
    dims = x.shape[-1]
    inverse = 1.0 / (theta ** (np.arange(0, dims, 2) / dims))
    angles = mx.array(np.asarray(positions)[:, None] * inverse[None, :], dtype=mx.float32)
    pairs = x.reshape(*x.shape[:-1], dims // 2, 2)
    x0, x1 = pairs[..., 0], pairs[..., 1]
    return mx.stack([x0 * mx.cos(angles) - x1 * mx.sin(angles),
                     x1 * mx.cos(angles) + x0 * mx.sin(angles)], axis=-1).reshape(x.shape)


def ref_recall(attn, x, q_resid, positions, args):
    """Per query: its own group plus the group_topk - 1 best complete earlier groups."""
    indexer = attn.compressed_indexer
    L, r = x.shape[1], indexer.ratio
    tk = indexer.token_key_norm(indexer.token_key_projection(x))[0]
    groups = []
    for g in range(L // r):
        rows = tk[g * r:(g + 1) * r]
        gates = mx.softmax(indexer.key_gate_projection(rows) + indexer.intra_group_ape, axis=0)
        key = indexer.key_norm(mx.sum(indexer.key_value_projection(rows) * gates, axis=0))
        key = mx.concatenate([key[:-args.qk_rope_head_dim],
                              ref_rope(key[None, -args.qk_rope_head_dim:], [g * r], args.indexed_rope_theta)[0]])
        groups.append(key)
    H, d = indexer.heads, indexer.head_dim
    q = indexer.query_projection(q_resid)[0].reshape(L, H, d)
    q = mx.concatenate([q[..., :-args.qk_rope_head_dim],
                        ref_rope(q[..., -args.qk_rope_head_dim:].transpose(1, 0, 2), positions,
                                 args.indexed_rope_theta).transpose(1, 0, 2)], axis=-1)
    w = indexer.head_weight_projection(x)[0] * (H ** -0.5 * d ** -0.5)
    mask = np.zeros((L, L), dtype=bool)
    for t in range(L):
        own = t // r
        if t + 1 <= args.candidate_keys:
            mask[t, :t + 1] = True
            continue
        scores = [float(mx.sum(w[t] * mx.maximum(q[t] @ groups[g], 0))) for g in range(own)]
        picked = set(np.argsort(scores)[::-1][:min(indexer.group_topk - 1, own)].tolist()) | {own}
        for s in range(t + 1):
            mask[t, s] = s // r in picked
    return mx.array(mask)


def ref_attention(attn, x, positions, args):
    B, L, _ = x.shape
    H, nope, rope, v = attn.heads, attn.nope, attn.rope, attn.v_dim
    theta = args.sliding_rope_theta if attn.sliding else args.indexed_rope_theta
    q_resid = attn.q_a_layernorm(attn.q_a_proj(x))
    q = attn.q_b_proj(q_resid).reshape(L, H, nope + rope).transpose(1, 0, 2)
    q = mx.concatenate([q[..., :nope], ref_rope(q[..., nope:], positions, theta)], axis=-1)
    ckv = attn.kv_a_proj_with_mqa(x)[0]
    latent = attn.kv_a_layernorm(ckv[:, :attn.rank])
    k_rot = ref_rope(ckv[:, attn.rank:], positions, theta)
    kv = attn.kv_b_proj(latent).reshape(L, H, nope + v).transpose(1, 0, 2)
    keys = mx.concatenate([kv[..., :nope], mx.broadcast_to(k_rot[None], (H, L, rope))], axis=-1)
    scores = (q @ keys.transpose(0, 2, 1)) * attn.scale
    t = np.arange(L)
    mask = t[None, :] <= t[:, None]
    if attn.sliding:
        mask &= t[None, :] > t[:, None] - attn.window
    mask = mx.array(mask)
    if not attn.sliding and L > args.candidate_keys:
        mask = mask & ref_recall(attn, x, q_resid, positions, args)
    scores = mx.where(mask, scores, -mx.inf)
    sinks = mx.broadcast_to(attn.learnable_sink_param[:, None, None], (H, L, 1))
    probs = mx.softmax(mx.concatenate([scores, sinks], axis=-1), axis=-1)[..., :L]
    out = (probs @ kv[..., nope:]).transpose(1, 0, 2)[None]
    out = out * mx.sigmoid(attn.linear_gate(x).reshape(B, L, H, v))
    return attn.post_proj_norm(attn.o_proj(out.reshape(B, L, H * v)))


def ref_moe(moe, x, layer, experts, args):
    indices, weights = moe.gate(x)
    latent = moe.routed_expert_down_proj(x)[0]
    rows = []
    for t in range(x.shape[1]):
        total = 0
        for k in range(indices.shape[-1]):
            gate_up, down = experts.dense[layer, int(indices[0, t, k])]
            hidden = gate_up @ latent[t]
            gate, up = hidden[:args.moe_intermediate_size], hidden[args.moe_intermediate_size:]
            act = nn.silu(mx.minimum(gate, args.swiglu_limit)) * mx.clip(up, -args.swiglu_limit, args.swiglu_limit)
            total = total + weights[0, t, k] * (down @ act)
        rows.append(total)
    routed = mx.stack(rows)[None]
    return moe.combine_output_norm(moe.routed_expert_up_proj(routed) + moe.shared_experts(x))


def ref_engram_rows(model, tokens, layer_ordinal, args):
    """The nace n-gram loop and EngramLayer.rows hash."""
    L = len(tokens)
    ngrams = np.full((L, args.engram_max_ngram), args.engram_pad_id, dtype=np.int64)
    for o in range(args.engram_max_ngram):
        for t in range(L):
            if t - o >= 0:
                ngrams[t, o] = tokens[t - o]
    layer = model.layers[args.engram_layers[layer_ordinal]].engram_layer
    table = np.array(layer.lookup_table).astype(np.int64)
    n = len(table)
    comp = np.where(ngrams < n, table[np.minimum(ngrams, n - 1)], table[args.engram_pad_id])
    mixed = comp * np.array(args.engram_multipliers[layer_ordinal])
    sizes = np.array(args.engram_head_sizes[layer_ordinal])
    ids = []
    for size in range(2, args.engram_max_ngram + 1):
        mix = mixed[:, 0]
        for off in range(1, size):
            mix = np.bitwise_xor(mix, mixed[:, off])
        start = (size - 2) * args.engram_heads_per_ngram
        ids.append(mix[:, None] % sizes[start:start + args.engram_heads_per_ngram])
    return np.concatenate(ids, axis=-1) + np.array(args.engram_head_offsets[layer_ordinal])


def ref_logits(model, experts, tokens):
    a = model.args
    L = len(tokens)
    positions = np.arange(L)
    x = model.model.embed_tokens(mx.array([tokens]))
    h = mx.broadcast_to(x[:, :, None, :], (1, L, a.hc_mult, a.hidden_size))
    keep = mx.array([[t not in (a.image_token_id, a.video_token_id, a.engram_pad_id) for t in tokens]])
    for index, layer in enumerate(model.layers):
        if layer.engram_ordinal is not None:
            rows = ref_engram_rows(model, tokens, layer.engram_ordinal, a)
            embeddings = model._engram_tables[layer.engram_ordinal](rows[None])
            h = h + layer.engram_layer(h, embeddings, keep)
        post, y = layer.hc_attn_layer.hc_pre(h)
        y = ref_attention(layer.self_attn, layer.input_layernorm(y), positions, a)
        h = post[..., None] * y[:, :, None, :] + h
        post, y = layer.hc_mlp_layer.hc_pre(h)
        y = layer.post_attention_layernorm(y)
        y = layer.mlp(y) if index == 0 else ref_moe(layer.mlp, y, index - 1, experts, a)
        h = post[..., None] * y[:, :, None, :] + h
    return model.logits(h)


class Hy4ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.experts = tiny_model()
        cls.tokens = np.random.default_rng(5).integers(3, 96, size=40).tolist()
        cls.tokens[9] = 90  # an image placeholder: Engram is masked there
        cls.tokens[17] = 95  # outside the Engram lookup table: hashed as the pad token
        cls.expected = ref_logits(cls.model, cls.experts, cls.tokens)
        mx.eval(cls.expected)

    def assert_close(self, actual, expected):
        error = float(mx.max(mx.abs(actual - expected)))
        scale = float(mx.max(mx.abs(expected)))
        self.assertLess(error, 2e-3 * max(1.0, scale), (error, scale))

    def test_full_forward_matches_reference(self):
        logits = self.model(mx.array([self.tokens]))
        self.assert_close(logits[0], self.expected[0])

    def test_cached_prefill_and_decode_match_reference(self):
        # Chunks cross the dense/sparse indexer threshold (12 keys) and the window.
        cache = self.model.make_cache()
        pieces, start = [], 0
        for size in (7, 1, 9, 1, 1, 13):
            logits = self.model(mx.array([self.tokens[start:start + size]]), cache)
            pieces.append(logits[0])
            start += size
        while start < len(self.tokens):
            pieces.append(self.model(mx.array([[self.tokens[start]]]), cache)[0])
            start += 1
        self.assert_close(mx.concatenate(pieces), self.expected[0])
        self.assertEqual(cache.offset, len(self.tokens))
        self.assertEqual(cache[2].keys.shape[2], 5)  # sliding: window - 1 rows kept
        self.assertEqual(cache[4].groups, len(self.tokens) // 4)

    def test_sliding_query_blocks_match_reference(self):
        # Blocks shorter than the window and the chunks each score only their visible keys.
        with mock.patch.object(hy4_model, "_SLIDING_QUERY_BLOCK", 4):
            self.assert_close(self.model(mx.array([self.tokens]))[0], self.expected[0])
            cache = self.model.make_cache()
            pieces = [self.model(mx.array([self.tokens[start:start + 13]]), cache)[0]
                      for start in (0, 13, 26, 39)]
            self.assert_close(mx.concatenate(pieces), self.expected[0])

    def test_prompt_cache_clone_is_independent_and_continues(self):
        support = get_support("hy4-flash")
        self.assertTrue(support.descriptor.supports("promptCache"))
        cache = support.new_cache(self.model)
        head = self.model(mx.array([self.tokens[:23]]), cache)[0]
        support.evaluate_cache(cache)
        clone = support.clone_cache(cache)
        # Growing the original must not change the clone (sparse layers write in place).
        self.model(mx.array([self.tokens[23:31]]), cache)
        tail = self.model(mx.array([self.tokens[23:]]), clone)[0]
        self.assert_close(mx.concatenate([head, tail]), self.expected[0])
        self.assertEqual(sum(layer.nbytes for layer in clone),
                         sum(int(a.nbytes) for layer in clone
                             for a in (layer.keys, layer.index_keys, layer.group_keys) if a is not None))

    def test_prompt_cache_snapshot_round_trips_through_disk_encoding(self):
        from deepseek_v4_ssd.model_support.state import (_cache_state_arrays, _clone_cache_state,
                                                          _decode_cache_state, _encode_cache_state)
        support = get_support("hy4-flash")
        for start in (0, 23):  # empty and filled, past the window and the sparse threshold
            cache = support.new_cache(self.model)
            pieces = [self.model(mx.array([self.tokens[:start]]), cache)[0]] if start else []
            state = _clone_cache_state(support.snapshot_cache(cache))
            mx.eval(*_cache_state_arrays(state))
            arrays = {}
            encoded = json.loads(json.dumps(_encode_cache_state(state, arrays)))
            restored = support.new_cache(self.model)
            support.restore_cache(restored, _decode_cache_state(encoded, arrays))
            self.assertEqual(restored.offset, start)
            pieces.append(self.model(mx.array([self.tokens[start:]]), restored)[0])
            self.assert_close(mx.concatenate(pieces), self.expected[0])
        with self.assertRaises(ValueError):
            support.restore_cache(support.new_cache(self.model), {"format": "other", "layers": []})

    def test_layer_major_prefill_starts_at_the_descriptor_threshold(self):
        # Fixed by the descriptor; the measured crossover is in docs/hy4-development.md.
        support = get_support("hy4-flash")
        config = SimpleNamespace(layer_major_prefill=True, layer_major_prefill_threshold=1_024)
        self.assertFalse(support.uses_layer_major_prefill(config, 159))
        self.assertTrue(support.uses_layer_major_prefill(config, 160))
        config.layer_major_prefill = False
        self.assertFalse(support.uses_layer_major_prefill(config, 4_096))

    def test_layer_major_prefill_matches_reference(self):
        support = get_support("hy4-flash")
        cache = support.new_cache(self.model)
        support.prefill(self.model, self.tokens[:-1], cache, 5, self.experts, None)
        support.evaluate_cache(cache)
        logits = self.model(mx.array([self.tokens[-1:]]), cache)
        self.assert_close(logits[0, -1], self.expected[0, -1])

    def test_batched_layer_major_prefill_matches_reference(self):
        # The same weights served as whole-layer gather_qmm batches.
        batched = BatchedFakeExperts(self.model.args)
        for layer in self.model.layers[1:]:
            layer.mlp.switch_mlp.cache = batched
        try:
            support = get_support("hy4-flash")
            cache = support.new_cache(self.model)
            support.prefill(self.model, self.tokens[:-1], cache, 5, batched, None)
            self.assertEqual(batched.events, ["release", "reuse"])
            # Every expert layer but the cache-only last layer's, in order.
            self.assertEqual(batched.batched_layers, list(range(LAYERS - 2)))
            logits = self.model(mx.array([self.tokens[-1:]]), cache)
            self.assert_close(logits[0, -1], self.expected[0, -1])
        finally:
            for layer in self.model.layers[1:]:
                layer.mlp.switch_mlp.cache = self.experts

    def test_equal_axes_rotary_is_ordinary_rope_and_axes_follow_sections(self):
        x = mx.random.normal((3, 5, 8), key=mx.random.key(1))
        positions = np.arange(5)
        text = Rotary(mx.array(np.stack([positions] * 3)), 1e4, 8, (2, 1, 1))
        self.assertLess(float(mx.max(mx.abs(text(x) - ref_rope(x, positions, 1e4)))), 1e-5)
        # Pair 1 follows the height axis and pair 2 the width axis; pairs 0 and 3 are temporal.
        spatial = np.stack([positions, positions + 10, positions + 20])
        rotated = Rotary(mx.array(spatial), 1e4, 8, (2, 1, 1))(x)
        for pair, axis in enumerate((0, 1, 2, 0)):
            expected = ref_rope(x, spatial[axis], 1e4)[..., 2 * pair:2 * pair + 2]
            self.assertLess(float(mx.max(mx.abs(rotated[..., 2 * pair:2 * pair + 2] - expected))), 1e-5)


class Hy4EngramTests(unittest.TestCase):
    def test_hash_and_ngrams_match_reference_loops(self):
        rng = np.random.default_rng(0)
        table = rng.integers(0, 1000, size=500)
        sizes, mult = [101, 103, 107, 109], [2 * int(m) + 1 for m in rng.integers(0, 2 ** 40, size=3)]
        hashing = EngramHash(table, mult, sizes, [0, 101, 204, 311], 2, 7)
        history, tokens = rng.integers(0, 600, size=(1, 3)), rng.integers(0, 600, size=(1, 6))
        ngrams = ngram_tokens(history, tokens, 3, 7)
        full = np.concatenate([history, tokens], axis=1)[0]
        for t in range(6):
            self.assertEqual(ngrams[0, t].tolist(), [full[3 + t - o] for o in range(3)])
        self.assertEqual(ngram_tokens(np.zeros((1, 0), int), tokens[:, :2], 3, 7)[0, 0].tolist(),
                         [tokens[0, 0], 7, 7])
        rows = hashing(ngrams)
        comp = np.where(ngrams < 500, table[np.minimum(ngrams, 499)], table[7]) * np.array(mult)
        two, three = comp[..., 0] ^ comp[..., 1], comp[..., 0] ^ comp[..., 1] ^ comp[..., 2]
        expected = np.stack([two % 101, two % 103 + 101, three % 107 + 204, three % 109 + 311], -1)
        np.testing.assert_array_equal(rows, expected)

    def test_hash_rejects_inconsistent_offsets(self):
        with self.assertRaises(ValueError):
            EngramHash(np.arange(10), [1, 3, 5], [5, 5, 5, 5], [0, 5, 10, 16], 2, 0)

    def test_installed_table_dequantizes_requested_rows(self):
        rows, dim = 37, contract.ENGRAM_DIMENSION
        values = mx.random.normal((rows, dim), key=mx.random.key(2)).astype(mx.bfloat16)
        weight, scales, biases = mx.quantize(values, group_size=contract.ENGRAM_GROUP_SIZE, bits=4)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "engram").mkdir()
            for part, array in (("weight", weight), ("scales", scales), ("biases", biases)):
                data = np.array(array.view(mx.uint16) if array.dtype == mx.bfloat16 else array)
                data.tofile(root / contract.engram_path(11, part))
            table = EngramTable(root, 11, rows)
            ids = np.array([[3, 36, 0], [3, 5, 9]])
            actual = table(ids)
            expected = mx.dequantize(weight, scales, biases, group_size=32, bits=4)[mx.array(ids)]
            self.assertEqual(actual.shape, (2, 3, dim))
            self.assertTrue(mx.array_equal(actual, expected))
            with self.assertRaises(ValueError):
                table(np.array([rows]))
            # Large calls gather their unique rows on threads; values and order are unchanged.
            many = np.random.default_rng(4).integers(0, rows, size=(3, 50, 4))
            with mock.patch.object(engram_module, "PARALLEL_GATHER_ROWS", 8):
                parallel = table(many)
            self.assertIsNotNone(table._pool)
            self.assertTrue(mx.array_equal(parallel, mx.dequantize(
                weight, scales, biases, group_size=32, bits=4)[mx.array(many)]))
            table.close()
            self.assertIsNone(table._pool)


class Hy4ExpertLayoutTests(unittest.TestCase):
    def installed(self):
        regions = tuple(Tensor(*region) for region in contract.EXPERT_REGIONS)
        return SimpleNamespace(model_kind="hy4-flash", expert_regions=regions,
                               expert_blob_size=contract.EXPERT_BLOB_SIZE, expert_count=4)

    def test_fused_gate_up_views_partition_the_slot(self):
        model = self.installed()
        regions = AffineGateUpLayout.regions(model)
        self.assertEqual(regions["gate_up.weight"].shape, (3072, 192))
        self.assertEqual(regions["gate_up.scales"].offset, regions["gate_proj.scales"].offset)
        layout = batched_layer_layout(regions, AffineGateUpLayout.batched_regions,
                                      model.expert_blob_size, model.expert_count)
        self.assertEqual(layout["up_proj.biases"][2], regions["gate_proj.biases"].length)

    def test_slot_pool_views_bf16_scales_and_biases(self):
        model = self.installed()
        pool = _SlotPool(model, 2)
        rng = np.random.default_rng(1)
        blob = bytearray(rng.integers(0, 256, contract.EXPERT_BLOB_SIZE, dtype=np.uint8).tobytes())
        regions = {r[0]: r for r in contract.EXPERT_REGIONS}
        _, _, shape, offset, length = regions["down_proj.scales"]
        scales = rng.standard_normal(shape).astype(np.float32)
        bf16 = np.array(mx.array(scales).astype(mx.bfloat16).view(mx.uint16))
        blob[offset:offset + length] = bf16.tobytes()
        pool.store([1], [bytes(blob)])
        weights = pool.select_individual([1])[0]
        self.assertIsInstance(weights, AffineExpertWeights)
        self.assertEqual(weights.down_scales.dtype, mx.bfloat16)
        self.assertEqual(weights.gate_up.shape, (3072, 192))
        self.assertTrue(mx.array_equal(weights.down_scales, mx.array(scales).astype(mx.bfloat16)))
        packed = mx.array(np.frombuffer(bytes(blob) * 4, dtype=np.uint32))
        batched = pool.batched(packed)
        self.assertEqual(batched.gate_up_biases.shape, (4, 3072, 24))
        self.assertEqual(batched.gate_up_biases.dtype, mx.bfloat16)
        self.assertTrue(mx.array_equal(batched.down_scales[2], weights.down_scales))

    def test_layer_buffer_views_match_each_experts_slot(self):
        # The layer-major prefill buffer: region-major, written through layer_write_views.
        model = self.installed()
        pool = _SlotPool(model, 1)
        rng = np.random.default_rng(2)
        blobs = [rng.integers(0, 256, contract.EXPERT_BLOB_SIZE, dtype=np.uint8).tobytes() for _ in range(4)]
        packed = mx.zeros((4 * contract.EXPERT_BLOB_SIZE // 4,), dtype=mx.uint32)
        mx.eval(packed)
        view = memoryview(packed).cast("B")
        for expert, blob in enumerate(blobs):
            offset = 0
            for part, region in zip(pool.layer_write_views(view, expert), model.expert_regions):
                part[:] = blob[region.offset:region.offset + region.length]
                offset += region.length
        view.release()
        layer = pool.batched_layer(packed)
        for expert, blob in enumerate(blobs):
            pool.store([expert % 1], [blob])
            single = pool.select_individual([0])[0]
            for name in ("gate_up", "gate_up_scales", "gate_up_biases", "down", "down_scales", "down_biases"):
                self.assertTrue(mx.array_equal(getattr(layer, name)[expert], getattr(single, name), equal_nan=True), name)


class Hy4CodecTests(unittest.TestCase):
    CALL = ("<tool_calls:opensource><tool_call:opensource>run<arg_key:opensource>cmd</arg_key:opensource>"
            "<arg_value:opensource>ls &lt;tool_call:opensource></arg_value:opensource>"
            "<arg_key:opensource>n</arg_key:opensource><arg_value:opensource>[1, 2]</arg_value:opensource>"
            "</tool_call:opensource></tool_calls:opensource>")

    def test_split_and_stream_agree(self):
        text = "plan</think:opensource>\nok" + self.CALL
        turn = split_output(text, "thinking")
        self.assertEqual((turn.reasoning_content, turn.content), ("plan", "ok"))
        self.assertEqual(json.loads(turn.tool_calls[0].arguments),
                         {"cmd": "ls <tool_call:opensource>", "n": [1, 2]})
        parser = Hy4ToolStreamParser("thinking")
        deltas = []
        for i in range(0, len(text), 5):
            deltas.extend(parser.feed(text[i:i + 5]))
        deltas.extend(parser.finish())
        self.assertTrue(parser.matches(turn.tool_calls))
        self.assertEqual("".join(d.reasoning_content for d in deltas), "plan")
        self.assertEqual("".join(d.content for d in deltas), "ok")

    def test_invalid_markup_is_rejected(self):
        with self.assertRaises(ValueError):
            split_output("hi<tool_call:opensource>x</tool_call:opensource>", "chat")
        parser = Hy4ToolStreamParser("chat")
        parser.feed("<tool_calls:opensource>oops")
        parser.finish()
        self.assertTrue(parser.failed)

    def test_markers_escape_round_trip(self):
        text = "a <｜hy_end:opensource｜> &lt;think:opensource> b"
        self.assertNotIn("<｜hy_end", escape_text(text))
        self.assertEqual(unescape_text(escape_text(text)), text)

    def test_encode_maps_thinking_to_template_effort(self):
        seen = {}

        class Tokenizer:
            def apply_chat_template(self, messages, **options):
                seen.update(options, messages=messages)
                return ""

        codec = Hy4Codec(Tokenizer())
        codec.encode([{"role": "developer", "content": "x"},
                      {"role": "assistant", "content": "", "tool_calls": [
                          {"function": {"name": "f", "arguments": "{\"a\": 1}"}}]}],
                     "thinking", [{"type": "function", "function": {"name": "f"}}], ToolChoice())
        self.assertEqual(seen["reasoning_effort"], "high")
        self.assertEqual(seen["messages"][0]["role"], "system")
        self.assertEqual(seen["messages"][1]["tool_calls"][0]["function"]["arguments"], {"a": 1})
        codec.encode([{"role": "user", "content": "x"}], "chat")
        self.assertEqual(seen["reasoning_effort"], "no_think")
        support = get_support("hy4-flash")
        self.assertEqual(support.reasoning_settings(None, "max"), ("thinking", "high"))
        self.assertEqual(support.reasoning_settings(None, "none")[0], "chat")


# ---- vision: transformers HYV4VL processor, vision tower and get_rope_index equations ----

def tiny_vision_config():
    return {"patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 1, "hidden_act": "gelu",
            "interpolate_mode": "bilinear", "projector_type": "rmsnorm_mlp_adapter", "hidden_size": 8,
            "num_attention_heads": 2, "intermediate_size": 12, "num_hidden_layers": 2,
            "out_hidden_size": 64, "max_image_size": 64, "num_channels": 3, "rms_norm_eps": 1e-5}


def png(width, height, seed=0):
    from PIL import Image
    import io
    pixels = np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue(), pixels


def tiny_encoder(seed=1):
    from deepseek_v4_ssd.hy4.vision import VisionEncoder
    encoder = VisionEncoder(tiny_vision_config())
    key = mx.random.key(seed)
    params = []
    for name, value in tree_flatten(encoder.parameters()):
        key, sub = mx.random.split(key)
        scale = 1.0 if name.endswith("position_embedding.weight") else 0.3
        value = (1 + 0.1 * mx.random.normal(value.shape, key=sub)) if name.endswith("norm.weight") or (
            "layernorm.weight" in name) else scale * mx.random.normal(value.shape, key=sub)
        params.append((name, value.astype(mx.float32)))
    encoder.update(tree_unflatten(params))
    mx.eval(encoder.parameters())
    return encoder


def ref_bilinear(table, height, width):
    """torch.nn.functional.interpolate(bilinear, align_corners=False, scale_factor=(size + 0.1) / edge), by loops."""
    edge = table.shape[0]
    out = np.zeros((height, width, table.shape[2]))
    def source(index, size):
        value = max((index + 0.5) * edge / (size + 0.1) - 0.5, 0.0)
        low = min(int(value), edge - 1)
        return low, low + (low < edge - 1), value - low
    for y in range(height):
        y0, y1, fy = source(y, height)
        for x in range(width):
            x0, x1, fx = source(x, width)
            out[y, x] = ((1 - fy) * ((1 - fx) * table[y0, x0] + fx * table[y0, x1])
                         + fy * ((1 - fx) * table[y1, x0] + fx * table[y1, x1]))
    return out.reshape(height * width, -1)


def ref_vision(encoder, pixels, grid):
    """Float64 HYV4VLVisionModel on [3, H, W] normalized pixels."""
    from math import erf
    p = {k: np.array(v, dtype=np.float64) for k, v in tree_flatten(encoder.parameters())}
    gelu = np.vectorize(lambda v: 0.5 * v * (1 + erf(v / np.sqrt(2))))
    def layer_norm(x, w, b):
        mean = x.mean(-1, keepdims=True)
        return (x - mean) / np.sqrt(((x - mean) ** 2).mean(-1, keepdims=True) + 1e-5) * w + b
    _, h, w = grid
    weight = p["embeddings.patch_embedding.weight"]
    x = np.stack([np.einsum("ocij,cij->o", weight, pixels[:, 16 * r:16 * r + 16, 16 * c:16 * c + 16])
                  for r in range(h) for c in range(w)]) + p["embeddings.patch_embedding.bias"]
    edge = 4
    x = x + ref_bilinear(p["embeddings.position_embedding.weight"][1:].reshape(edge, edge, -1), h, w)
    heads = 2
    for i in range(2):
        pre = f"layers.{i}."
        y = layer_norm(x, p[pre + "input_layernorm.weight"], p[pre + "input_layernorm.bias"])
        q, k, v = (y @ p[pre + f"self_attn.{n}.weight"].T + p[pre + f"self_attn.{n}.bias"]
                   for n in ("q_proj", "k_proj", "v_proj"))
        out = []
        for head in range(heads):
            s = slice(head * 4, head * 4 + 4)
            scores = q[:, s] @ k[:, s].T / 2.0
            scores = np.exp(scores - scores.max(-1, keepdims=True))
            out.append((scores / scores.sum(-1, keepdims=True)) @ v[:, s])
        x = x + np.concatenate(out, -1) @ p[pre + "self_attn.o_proj.weight"].T + p[pre + "self_attn.o_proj.bias"]
        y = layer_norm(x, p[pre + "post_attention_layernorm.weight"], p[pre + "post_attention_layernorm.bias"])
        y = gelu(y @ p[pre + "mlp.dense_h_to_4h.weight"].T + p[pre + "mlp.dense_h_to_4h.bias"])
        x = x + y @ p[pre + "mlp.dense_4h_to_h.weight"].T + p[pre + "mlp.dense_4h_to_h.bias"]
    x = x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5) * p["perceive.norm.weight"]
    grid_x = x.reshape(h, w, -1)
    rows = []
    for r in range(h // 2):
        for c in range(w // 2):
            block = grid_x[2 * r:2 * r + 2, 2 * c:2 * c + 2].transpose(2, 0, 1)  # (C, kh, kw)
            merged = gelu(np.einsum("ocij,cij->o", p["perceive.proj.0.weight"], block) + p["perceive.proj.0.bias"])
            rows.append(p["perceive.proj.2.weight"][:, :, 0, 0] @ merged + p["perceive.proj.2.bias"])
        rows.append(p["perceive.image_newline"])
    return np.stack(rows)


class Hy4VisionTests(unittest.TestCase):
    def test_processor_patches_are_row_major_channel_first(self):
        from deepseek_v4_ssd.hy4.vision import image_input
        from deepseek_v4_ssd.media import ImagePart
        data, pixels = png(96, 64)
        image = image_input(ImagePart.from_bytes(data, "image/png"))
        self.assertEqual(image.grid, (1, 4, 6))
        self.assertEqual(image.token_count, 2 * (3 + 1))
        normalized = (pixels.astype(np.float64) / 255 - 0.5) / 0.5
        for r in range(4):
            for c in range(6):
                block = normalized[16 * r:16 * r + 16, 16 * c:16 * c + 16].transpose(2, 0, 1).reshape(-1)
                np.testing.assert_allclose(image.patches[r * 6 + c], block, atol=1e-6)

    def test_smart_resize_matches_reference_budget(self):
        from deepseek_v4_ssd.hy4.vision import smart_resize
        from deepseek_v4_ssd.media import MediaError
        self.assertEqual(smart_resize(1000, 1000), (992, 992))
        self.assertEqual(smart_resize(2000, 1000), (1440, 704))
        self.assertEqual(smart_resize(10, 10), (64, 64))
        self.assertEqual(smart_resize(1000, 1000, max_pixels=4194304), (992, 992))
        with self.assertRaises(MediaError):
            smart_resize(1, 300)

    def test_position_interpolation_matches_torch_formula(self):
        from deepseek_v4_ssd.hy4.vision import interpolate_positions
        table = np.random.default_rng(0).normal(size=(8, 8, 3)).astype(np.float32)
        for h, w in ((8, 8), (3, 11), (16, 5), (1, 1)):
            np.testing.assert_allclose(interpolate_positions(table, h, w), ref_bilinear(table, h, w),
                                       atol=1e-5)

    def test_encoder_matches_reference(self):
        from deepseek_v4_ssd.hy4 import vision
        from deepseek_v4_ssd.media import ImagePart
        encoder = tiny_encoder()
        data, pixels = png(96, 64, seed=3)
        image = vision.image_input(ImagePart.from_bytes(data, "image/png"))
        expected = ref_vision(encoder, ((pixels / 255 - 0.5) / 0.5).transpose(2, 0, 1), image.grid)
        chunk = vision._QUERY_CHUNK
        try:
            vision._QUERY_CHUNK = 5  # bidirectional attention split into uneven query chunks
            actual = encoder(mx.array(image.patches), image.grid)
        finally:
            vision._QUERY_CHUNK = chunk
        self.assertEqual(actual.shape, (image.token_count, 64))
        np.testing.assert_allclose(np.array(actual), expected, rtol=1e-4, atol=1e-4)

    def test_rope_index_matches_documented_layout(self):
        from deepseek_v4_ssd.hy4.inputs import PromptPositions, prompt_positions
        from deepseek_v4_ssd.media import ModalSpan
        # text x3, image start, 2 x 3 merged block (a newline ends each row), image end, text x2
        positions = prompt_positions(12, (ModalSpan(4, 6, "d", (1, 4, 4)),))
        np.testing.assert_array_equal(positions, [
            [0, 1, 2, 3, 4, 4, 4, 4, 4, 4, 7, 8],
            [0, 1, 2, 3, 4, 4, 4, 5, 5, 5, 7, 8],
            [0, 1, 2, 3, 4, 5, 6, 4, 5, 6, 7, 8]])
        plan = PromptPositions(positions)
        np.testing.assert_array_equal(plan(10, 4), [[7, 8, 9, 10]] * 3)
        np.testing.assert_array_equal(plan(5, 2), positions[:, 5:7])
        np.testing.assert_array_equal(plan(12, 1), [[9]] * 3)

    def test_validate_media_limits(self):
        from deepseek_v4_ssd.hy4.inputs import validate_media
        from deepseek_v4_ssd.hy4.vision import ImageInput
        from deepseek_v4_ssd.media import AudioPart, ImagePart, MediaError, MediaRequest
        part = ImagePart.from_bytes(png(96, 64)[0], "image/png")
        request = lambda role, *content: MediaRequest(
            ({"role": role, "content": tuple(content)},), "chat", (), None, "none")
        checked = validate_media(request("user", "look", part))
        self.assertIsInstance(checked.messages[0]["content"][1], ImageInput)
        with self.assertRaisesRegex(MediaError, "System"):
            validate_media(request("system", part))
        with self.assertRaisesRegex(MediaError, "still images"):
            validate_media(request("user", AudioPart(b"RIFF", "audio/wav", "x")))
        large = ImagePart.from_bytes(png(1024, 1024)[0], "image/png")  # 32 * 33 = 1056 tokens
        validate_media(request("user", large))
        with self.assertRaisesRegex(MediaError, "media-token"):
            validate_media(request("user", large, large))

    def test_prepared_prompt_generation_matches_full_forward(self):
        from deepseek_v4_ssd.hy4.inputs import PromptPositions, generation_model, prepare, validate_media
        from deepseek_v4_ssd.media import ImagePart, MediaRequest
        model, _ = tiny_model()
        encoder = tiny_encoder()
        data, _ = png(96, 64, seed=4)
        encode = lambda text, add_special_tokens: [3 + ord(c) % 80 for c in text]
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "vision").mkdir()
            mx.save_safetensors(str(root / "vision/model.safetensors"),
                                {f"vit.{k}": v for k, v in tree_flatten(encoder.parameters())})
            (root / "config.json").write_text(json.dumps({
                "image_start_token_id": 88, "image_end_token_id": 89, "image_token_id": 90,
                "vision_config": tiny_vision_config()}))
            runtime = SimpleNamespace(
                installed=SimpleNamespace(root=root, maximum_context=1 << 20, revision="r"),
                _codec=SimpleNamespace(encode=lambda messages, *rest: "".join(m["content"] for m in messages)),
                tokenizer=SimpleNamespace(encode=encode), model=model)
            request = validate_media(MediaRequest(
                ({"role": "user", "content": ("Look: ", ImagePart.from_bytes(data, "image/png"), " now")},),
                "chat", (), None, "none"))
            prepared = prepare(runtime, request)
        image = request.messages[0]["content"][1]
        head = encode("Look: ", False)
        self.assertEqual(list(prepared.token_ids), [*head, 88, *[90] * 8, 89, *encode(" now", False)])
        span = prepared.spans[0]
        self.assertEqual((span.start, span.length, span.grid), (len(head) + 1, 8, (1, 4, 6)))
        features = encoder(mx.array(image.patches), image.grid)
        embeddings = prepared.input_embeddings
        self.assertTrue(mx.allclose(embeddings[span.start:span.start + 8], features, atol=1e-5).item())
        tokens = mx.array([prepared.token_ids])
        self.assertTrue(mx.allclose(embeddings[:span.start], model.model.embed_tokens(tokens[0, :span.start])).item())

        plan = PromptPositions(prepared.positions)
        expected = model(tokens, input_embeddings=embeddings[None], rope_positions=plan)
        wrapped = generation_model(model, prepared)
        cache = wrapped.make_cache()
        split = span.start + 3  # a chunk boundary inside the image
        pieces = [wrapped(tokens[:, :split], cache, input_embeddings=embeddings[None, :split]),
                  wrapped(tokens[:, split:], cache, input_embeddings=embeddings[None, split:])]
        self.assertTrue(mx.allclose(mx.concatenate(pieces, axis=1), expected, atol=2e-3).item())
        step = wrapped(mx.array([[7]]), cache)
        full = model(mx.concatenate([tokens, mx.array([[7]])], axis=1),
                     input_embeddings=mx.concatenate([embeddings, model.model.embed_tokens(mx.array([7]))])[None],
                     rope_positions=plan)
        self.assertTrue(mx.allclose(step[0, -1], full[0, -1], atol=2e-3).item())
        np.testing.assert_array_equal(cache.positions[:, -1], [prepared.positions.max() + 1] * 3)

        # The runtime's media path: mlx-lm chunked prefill with embeddings, then greedy decode.
        from mlx_lm.generate import generate_step
        greedy = lambda logits: mx.argmax(logits, axis=-1)
        produced = [token for (token, _), _ in zip(generate_step(
            mx.array(prepared.token_ids), generation_model(model, prepared), max_tokens=3, sampler=greedy,
            prompt_cache=model.make_cache(), prefill_step_size=5,
            input_embeddings=prepared.input_embeddings), range(3))]
        self.assertEqual(produced[0], int(mx.argmax(expected[0, -1])))
        self.assertEqual(len(produced), 3)


@unittest.skipUnless(os.environ.get("WHALLM_HY4_MODEL"), "set WHALLM_HY4_MODEL to an installed Hy4-flash")
class Hy4InstalledTests(unittest.TestCase):
    def test_manifest_and_hash_multipliers(self):
        from deepseek_v4_ssd.manifest import InstalledModel
        from deepseek_v4_ssd.model import _load_common_weights
        installed = InstalledModel.open(os.environ["WHALLM_HY4_MODEL"])
        self.assertEqual(installed.model_kind, "hy4-flash")
        config = json.loads((installed.root / "config.json").read_text())["text_config"]
        tables = {t.name: t for t in installed.common_tensors if t.name.endswith("lookup_table")}
        weights = _load_common_weights(SimpleNamespace(root=installed.root, common_tensors=tuple(tables.values())))
        for layer in config["engram_layer_ids"]:
            # transformers derives the multipliers from the table; config.json stores them.
            table = np.array(weights[f"model.layers.{layer - 1}.engram_layer.lookup_table"]).astype(np.int64)
            vocab = int(table.max()) + 1
            bound = max(1, np.iinfo(np.int64).max // vocab // 2)
            drawn = np.random.default_rng(config["engram_seed"] + 10007 * layer).integers(
                0, bound, size=3, dtype=np.int64)
            self.assertEqual((drawn * 2 + 1).tolist(), config["engram_hash_multipliers"][str(layer)])


if __name__ == "__main__":
    unittest.main()
