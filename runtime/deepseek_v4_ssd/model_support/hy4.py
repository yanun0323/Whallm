from __future__ import annotations

from contextlib import nullcontext

from ..expert_layout import AffineGateUpLayout
from .base import ModelSupport


def quantize_like_checkpoint(model, weights, quantization) -> None:
    """Quantize exactly the modules the checkpoint stores quantized, with their settings."""
    import mlx.nn as nn
    default = {"group_size": quantization["group_size"], "bits": quantization["bits"],
               "mode": quantization.get("mode", "affine")}

    def predicate(path, module):
        if f"{path}.scales" not in weights:
            return False
        spec = quantization.get(path, default)
        if not isinstance(spec, dict):
            raise ValueError(f"Hy4 checkpoint quantizes {path} against its configuration")
        return {"group_size": spec["group_size"], "bits": spec["bits"],
                "mode": spec.get("mode", "affine")}

    nn.quantize(model, class_predicate=predicate)


class Hy4Support(ModelSupport):
    expert_layout = AffineGateUpLayout()
    # The template takes no_think or high; Whallm never sends its max effort.
    thinking_levels = ("none", "high")

    def manifest_contract(self, raw):
        from ..hy4.contract import contract
        return contract(raw)

    def load(self, installed, config, raw_config, weights, read_limiter):
        import mlx.core as mx
        from ..expert_cache import ExpertCache
        from ..hy4.contract import ENGRAM_LAYERS, ENGRAM_ROWS, GROUP_SIZE
        from ..hy4.engram import EngramTable
        from ..hy4.model import Hy4Args, Model
        cache = ExpertCache(installed, config.slots, config.read_workers, config.prefetch_read_workers,
                            ready_expert_decode=config.ready_expert_decode, read_limiter=read_limiter,
                            eviction_policy=config.expert_eviction_policy,
                            route_trace_path=config.expert_route_trace,
                            file_cache_policy=config.expert_file_cache_policy,
                            separate_prefill_io=config.separate_prefill_io)
        tables = []
        try:
            args = Hy4Args.from_config(raw_config)
            if args.engram_layers != ENGRAM_LAYERS:
                raise ValueError("Hy4 config Engram layers do not match the installed tables")
            tables = [EngramTable(installed.root, layer, rows)
                      for layer, rows in zip(ENGRAM_LAYERS, ENGRAM_ROWS)]
            model = Model(args, cache, tables, group_size=GROUP_SIZE, bits=4)
            quantize_like_checkpoint(model, weights, raw_config["quantization"])
            model.load_weights(list(weights.items()), strict=True)
            mx.eval(model.parameters())
            model.prepare_head()
            for hashing, rows in zip(model.engram_hashes(), ENGRAM_ROWS):
                if hashing.rows != rows:
                    raise ValueError("Hy4 Engram head sizes do not match the installed tables")
            return model, cache
        except BaseException:
            for table in tables:
                table.close()
            cache.close()
            raise

    def validate_media(self, request):
        from ..hy4.inputs import validate_media
        return validate_media(request)

    def prepare_input(self, runtime, request):
        from ..hy4.inputs import prepare
        return prepare(runtime, request)

    def model_for_prompt(self, model, prepared):
        from ..hy4.inputs import generation_model
        return generation_model(model, prepared)

    def new_cache(self, model):
        return model.make_cache()

    def evaluate_cache(self, cache):
        import mlx.core as mx
        arrays = cache.state
        mx.eval(*arrays)
        return len(arrays), sum(array.nbytes for array in arrays)

    def prefill(self, model, tokens, cache, step_size, expert_cache, config):
        """Run each layer over a block before the next, reusing that layer's experts.

        Blocks hold up to 4096 tokens (or one larger chunk). Within a layer the
        chunks keep the token-major chunk shapes; the last layer only fills its cache.
        """
        import mlx.core as mx
        from ..cancellation import check_cancelled
        from ..model import _clear_memory_cache

        if step_size < 1:
            raise ValueError("Hy4 prefill step size must be positive")
        if len(cache) != len(model.layers):
            raise ValueError("Hy4 cache layer count mismatch")
        a = model.args
        block_size = max(1, 4096 // step_size) * step_size
        last = len(model.layers) - 1
        for block in range(0, len(tokens), block_size):
            check_cancelled()
            ids = mx.array([tokens[block:block + block_size]])
            context, engram = model.begin(ids, cache)
            hidden = model.model.embed_tokens(ids)
            hidden = mx.broadcast_to(hidden[:, :, None, :], (*hidden.shape[:2], a.hc_mult, a.hidden_size))
            mx.eval(hidden)
            count = ids.shape[1]
            for index, (layer, state) in enumerate(zip(model.layers, cache)):
                outputs = []
                with expert_cache.pin_layer(index - 1) if index else nullcontext():
                    for start in range(0, count, step_size):
                        check_cancelled()
                        end = min(count, start + step_size)
                        inputs = engram.get(index)
                        if inputs is not None:
                            inputs = (inputs[0][:, start:end], inputs[1][:, start:end])
                        output = layer(hidden[:, start:end], context.slice(start, end), state, inputs,
                                       cache_only=index == last)
                        # Drain each chunk before a later one can evict its experts.
                        mx.eval(*([] if output is None else [output]), *state.state)
                        if output is not None:
                            outputs.append(output)
                if outputs:
                    hidden = mx.concatenate(outputs, axis=1) if len(outputs) > 1 else outputs[0]
                    mx.eval(hidden)
                _clear_memory_cache()

    def reasoning_settings(self, thinking_mode, effort):
        mode = thinking_mode or ("chat" if effort in {None, "none"} else "thinking")
        return mode, "high" if mode == "thinking" else "none"

    def open_codec(self, root, tokenizer):
        from ..hy4.codec import Hy4Codec
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer")
        return Hy4Codec(tokenizer)

    def make_tool_stream_parser(self, thinking_mode):
        from ..hy4.codec import Hy4ToolStreamParser
        return Hy4ToolStreamParser(thinking_mode)

    def close(self, model, expert_cache):
        error = None
        for table in getattr(model, "_engram_tables", ()) if model is not None else ():
            try:
                table.close()
            except Exception as cause:
                error = error or cause
        super().close(model, expert_cache)
        if error is not None:
            raise error
