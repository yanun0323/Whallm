"""The installed Hy4-flash layout; the Swift installer writes the same contract."""
from __future__ import annotations

KIND = "hy4-flash"
MODEL_ID = "nace-ai/Hy4-flash-MLX-4bit"
REVISION = "5f41b03efbd7b2c8ac82ae31834424770bb44d51"
FORMAT_VERSION = 5
BACKBONE_LAYERS = 42
# Backbone layer 0 is dense; expert-cache layer i is backbone layer i + 1.
EXPERT_LAYERS = 41
EXPERT_COUNT = 512
SELECTED_EXPERTS = 16
LATENT = 1536
MAXIMUM_CONTEXT = 1_048_576
GROUP_SIZE = 64
QUANTIZATION = {"mode": "affine", "bits": 4, "groupSize": GROUP_SIZE, "conversionVersion": 0}

# Zero-based backbone layers; config.json lists them one-based.
ENGRAM_LAYERS = (1, 11, 21, 31)
ENGRAM_ROWS = (164_994_380, 164_999_008, 165_004_086, 165_008_942)
ENGRAM_DIMENSION = 96
ENGRAM_GROUP_SIZE = 32
VISION_FILE = "vision/model.safetensors"

COMPANIONS = (
    "config.json", "generation_config.json", "processor_config.json",
    "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json",
    "tokenizer/chat_template.jinja", "LICENSE", "MODIFICATIONS.md",
)


def _expert_regions():
    regions, offset = [], 0
    for part, dtype, columns, size in (("weight", "U32", LATENT * 4 // 32, 4),
                                       ("scales", "BF16", LATENT // GROUP_SIZE, 2),
                                       ("biases", "BF16", LATENT // GROUP_SIZE, 2)):
        for projection in ("gate_proj", "up_proj", "down_proj"):
            length = LATENT * columns * size
            regions.append((f"{projection}.{part}", dtype, (LATENT, columns), offset, length))
            offset += length
    return tuple(regions), offset


EXPERT_REGIONS, EXPERT_BLOB_SIZE = _expert_regions()


def engram_path(layer: int, part: str) -> str:
    return f"engram/layer_{layer:02d}.{part}.bin"


def engram_parts(rows: int):
    """(part, numpy dtype name, shape) of one installed Engram table."""
    groups = ENGRAM_DIMENSION // ENGRAM_GROUP_SIZE
    return (("weight", "uint32", (rows, ENGRAM_DIMENSION * 4 // 32)),
            ("scales", "uint16", (rows, groups)), ("biases", "uint16", (rows, groups)))


def required_paths() -> set[str]:
    return {
        "common.bin", VISION_FILE, *COMPANIONS,
        *(f"experts/layer_{layer:02d}.bin" for layer in range(EXPERT_LAYERS)),
        *(engram_path(layer, part) for layer in ENGRAM_LAYERS for part in ("weight", "scales", "biases")),
    }


def contract(raw: dict) -> dict:
    from ..manifest import ExpertQuantization
    expected = {"modelKind": KIND, "modelID": MODEL_ID, "revision": REVISION,
                "formatVersion": FORMAT_VERSION, "layerCount": EXPERT_LAYERS,
                "expertCount": EXPERT_COUNT, "selectedExpertCount": SELECTED_EXPERTS,
                "expertBlobSize": EXPERT_BLOB_SIZE, "maximumContext": MAXIMUM_CONTEXT,
                "expertQuantization": QUANTIZATION}
    if (any(raw.get(key) != value for key, value in expected.items())
            or any(raw.get(key) is not None for key in ("mtp", "dspark", "ngram", "engram"))):
        raise ValueError("installed model does not match the pinned Hy4-flash contract")
    files = {item["path"]: item["size"] for item in raw.get("files", [])}
    for layer, rows in zip(ENGRAM_LAYERS, ENGRAM_ROWS):
        for part, dtype, shape in engram_parts(rows):
            size = shape[0] * shape[1] * (4 if dtype == "uint32" else 2)
            if files.get(engram_path(layer, part)) != size:
                raise ValueError(f"installed Hy4 Engram table has an invalid size: layer {layer} {part}")
    for tensor in raw.get("commonTensors", []):
        name = tensor["name"]
        if (".mlp.switch_mlp." in name or ".multi_head_embedding." in name
                or name.startswith(("vit.", "model.dfly_layers."))):
            raise ValueError("Hy4 common weights contain a streamed or uninstalled tensor")
    paths = required_paths()
    return {"required": paths, "allowed": paths, "model_kind": KIND,
            "layer_count": EXPERT_LAYERS, "expert_count": EXPERT_COUNT,
            "selected_expert_count": SELECTED_EXPERTS, "expert_blob_size": EXPERT_BLOB_SIZE,
            "maximum_context": MAXIMUM_CONTEXT, "expert_regions": EXPERT_REGIONS,
            "expert_quantization": ExpertQuantization("affine", 4, GROUP_SIZE, 0)}
