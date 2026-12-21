#!/usr/bin/env python
"""T3: mixed-precision sharded export of OLMo-1B-0724-hf.

Cast exactly the 112 attention/MLP projection matrices to bfloat16, leave
everything else float32 and bit-identical, and write out/T3 as a sharded
safetensors checkpoint with a 256 MiB shard budget and an index file.

Tools: safetensors (load/save), torch (cast), huggingface_hub
`split_torch_state_dict_into_shards` (the same splitter `save_pretrained`
uses, so the shard budget and the "oversized tensor gets its own shard"
rule are the library's, not hand-rolled).
"""

from __future__ import annotations

import json
import os
import shutil
import sys

import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors import safe_open
from safetensors.torch import save_file

IN_DIR = "inputs/base"
OUT_DIR = "out/T3"
MAX_SHARD_BYTES = 256 * 1024 * 1024  # 268,435,456
FILENAME_PATTERN = "model{suffix}.safetensors"
INDEX_NAME = "model.safetensors.index.json"

N_LAYERS = 16
# Exactly the projection matrices named in the task, nothing else. Built by
# enumeration rather than by regex so `.*weight` style overreach onto
# embed_tokens / lm_head / norms is impossible by construction.
PROJ_LEAVES = [
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.o_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "mlp.down_proj.weight",
]
CAST_TO_BF16 = {
    f"model.layers.{i}.{leaf}" for i in range(N_LAYERS) for leaf in PROJ_LEAVES
}

EXPECTED_TOTAL = 114
EXPECTED_BF16 = 112
EXPECTED_SHAPES = {
    "self_attn.q_proj.weight": (2048, 2048),
    "self_attn.k_proj.weight": (2048, 2048),
    "self_attn.v_proj.weight": (2048, 2048),
    "self_attn.o_proj.weight": (2048, 2048),
    "mlp.gate_proj.weight": (8192, 2048),
    "mlp.up_proj.weight": (8192, 2048),
    "mlp.down_proj.weight": (2048, 8192),
}


class CheckFailed(RuntimeError):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


def load_state_dict() -> dict[str, torch.Tensor]:
    """Read every input tensor, preserving the input index's key order."""
    with open(os.path.join(IN_DIR, INDEX_NAME)) as fh:
        weight_map = json.load(fh)["weight_map"]

    check(
        len(weight_map) == EXPECTED_TOTAL,
        f"input index lists {len(weight_map)} tensors, expected {EXPECTED_TOTAL}",
    )

    handles = {
        shard: safe_open(os.path.join(IN_DIR, shard), framework="pt")
        for shard in sorted(set(weight_map.values()))
    }
    state_dict: dict[str, torch.Tensor] = {}
    for name, shard in weight_map.items():
        tensor = handles[shard].get_tensor(name)
        check(
            tensor.dtype is torch.float32,
            f"{name}: input dtype is {tensor.dtype}, expected float32",
        )
        if name in CAST_TO_BF16:
            tensor = tensor.to(torch.bfloat16)
        state_dict[name] = tensor.contiguous()
    return state_dict


def check_state_dict(state_dict: dict[str, torch.Tensor]) -> None:
    """Required checks. Every one of these fires before anything is written."""
    # The set of tensors we meant to cast must be exactly the set present.
    missing = CAST_TO_BF16 - state_dict.keys()
    check(not missing, f"projection matrices missing from the input: {sorted(missing)}")

    bf16 = {n for n, t in state_dict.items() if t.dtype is torch.bfloat16}
    check(
        len(bf16) == EXPECTED_BF16,
        f"{len(bf16)} tensors are bfloat16, expected {EXPECTED_BF16}",
    )
    check(
        bf16 == CAST_TO_BF16,
        f"bfloat16 set is not the intended projection set; "
        f"unexpected={sorted(bf16 - CAST_TO_BF16)} "
        f"absent={sorted(CAST_TO_BF16 - bf16)}",
    )
    check(
        state_dict["model.layers.0.self_attn.q_proj.weight"].dtype is torch.bfloat16,
        "model.layers.0.self_attn.q_proj.weight is not bfloat16",
    )
    check(
        state_dict["model.embed_tokens.weight"].dtype is torch.float32,
        "model.embed_tokens.weight is not float32",
    )
    check(
        state_dict["lm_head.weight"].dtype is torch.float32,
        "lm_head.weight is not float32",
    )
    check(
        len(state_dict) == EXPECTED_TOTAL,
        f"output has {len(state_dict)} tensors, expected {EXPECTED_TOTAL}",
    )

    # Nothing outside the projection set may have moved off float32.
    for name, tensor in state_dict.items():
        if name not in CAST_TO_BF16:
            check(
                tensor.dtype is torch.float32,
                f"{name}: dtype is {tensor.dtype}, expected float32",
            )

    # Shapes of the cast matrices are the ones the task names.
    for i in range(N_LAYERS):
        for leaf, shape in EXPECTED_SHAPES.items():
            name = f"model.layers.{i}.{leaf}"
            got = tuple(state_dict[name].shape)
            check(got == shape, f"{name}: shape {got}, expected {shape}")


def check_split(split, state_dict: dict[str, torch.Tensor]) -> None:
    """Shard-layout checks: budget respected, oversized tensors isolated."""
    mapped = set(split.tensor_to_filename)
    check(
        mapped == state_dict.keys(),
        f"weight_map does not cover every tensor; "
        f"unmapped={sorted(state_dict.keys() - mapped)}",
    )
    for filename, names in split.filename_to_tensors.items():
        size = sum(state_dict[n].numel() * state_dict[n].element_size() for n in names)
        if size > MAX_SHARD_BYTES:
            check(
                len(names) == 1,
                f"{filename}: {size} bytes over the {MAX_SHARD_BYTES} byte budget "
                f"with {len(names)} tensors",
            )


def main() -> int:
    state_dict = load_state_dict()
    check_state_dict(state_dict)

    split = split_torch_state_dict_into_shards(
        state_dict,
        filename_pattern=FILENAME_PATTERN,
        max_shard_size=MAX_SHARD_BYTES,
    )
    check_split(split, state_dict)

    # Only now do we touch the output directory.
    if os.path.isdir(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    os.makedirs(OUT_DIR)

    for filename, names in split.filename_to_tensors.items():
        save_file(
            {n: state_dict[n] for n in names},
            os.path.join(OUT_DIR, filename),
            metadata={"format": "pt"},
        )

    check(split.is_sharded, "expected a sharded output but the splitter returned one file")
    with open(os.path.join(OUT_DIR, INDEX_NAME), "w") as fh:
        json.dump(
            {"metadata": split.metadata, "weight_map": split.tensor_to_filename},
            fh,
            indent=2,
            sort_keys=True,
        )

    print(
        f"wrote {len(state_dict)} tensors "
        f"({EXPECTED_BF16} bfloat16, {len(state_dict) - EXPECTED_BF16} float32) "
        f"into {len(split.filename_to_tensors)} shards under {OUT_DIR}/"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CheckFailed as exc:
        print(f"CHECK FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
