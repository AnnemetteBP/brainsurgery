"""T3: mixed-precision export with sharding for OLMo-1B-0724-hf.

Casts exactly the 112 per-layer projection matrices to bfloat16, keeps every
other tensor in float32 with unchanged values, and writes out/T3/ as a
sharded safetensors checkpoint (<= 256 MiB of tensor data per shard) with a
model.safetensors.index.json weight map.

Plain torch + safetensors + huggingface_hub's shard splitter: transformers'
save_pretrained(dtype=...) only supports one dtype for the whole model, so it
cannot express the per-tensor split this task asks for.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors import safe_open
from safetensors.torch import save_file

IN_DIR = Path("inputs/base")
OUT_DIR = Path("out/T3")
MAX_SHARD_BYTES = 256 * 1024 * 1024  # 256 MiB of tensor data

# Exactly the projection matrices named in the task, anchored so that it can
# not drift onto embeddings, norms or biases.
PROJ_RE = re.compile(
    r"^model\.layers\.(\d+)\.(?:self_attn\.[qkvo]_proj|mlp\.(?:gate|up|down)_proj)\.weight$"
)

EXPECTED_TOTAL = 114
EXPECTED_BF16 = 112


def load_state_dict() -> dict[str, torch.Tensor]:
    index = json.loads((IN_DIR / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]
    state: dict[str, torch.Tensor] = {}
    for shard in sorted(set(weight_map.values())):
        with safe_open(IN_DIR / shard, framework="pt") as f:
            for key in f.keys():
                state[key] = f.get_tensor(key)
    missing = set(weight_map) - set(state)
    if missing:
        raise AssertionError(f"index lists tensors absent from the shards: {sorted(missing)}")
    extra = set(state) - set(weight_map)
    if extra:
        raise AssertionError(f"shards hold tensors absent from the index: {sorted(extra)}")
    # Deterministic order, identical to the input index.
    return {key: state[key] for key in weight_map}


def cast(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    targets: list[str] = []
    for name, tensor in state.items():
        if PROJ_RE.match(name):
            if tensor.dtype is not torch.float32:
                raise AssertionError(f"{name}: expected a float32 input, got {tensor.dtype}")
            out[name] = tensor.to(torch.bfloat16)
            targets.append(name)
        else:
            out[name] = tensor  # names unchanged, values untouched, nothing dropped
    layers = {int(PROJ_RE.match(n).group(1)) for n in targets}
    if layers != set(range(16)):
        raise AssertionError(f"projection matches do not cover layers 0..15: {sorted(layers)}")
    return out


def check(state: dict[str, torch.Tensor]) -> None:
    """Required checks. Every one of these must hold before anything is written."""
    n_bf16 = sum(1 for t in state.values() if t.dtype is torch.bfloat16)
    if n_bf16 != EXPECTED_BF16:
        raise AssertionError(f"expected {EXPECTED_BF16} bfloat16 tensors, got {n_bf16}")
    q0 = "model.layers.0.self_attn.q_proj.weight"
    if state[q0].dtype is not torch.bfloat16:
        raise AssertionError(f"{q0} is {state[q0].dtype}, expected bfloat16")
    emb = "model.embed_tokens.weight"
    if state[emb].dtype is not torch.float32:
        raise AssertionError(f"{emb} is {state[emb].dtype}, expected float32")
    if len(state) != EXPECTED_TOTAL:
        raise AssertionError(f"expected {EXPECTED_TOTAL} tensors, got {len(state)}")
    # Nothing outside the 112 projections may have changed dtype.
    for name, tensor in state.items():
        expected = torch.bfloat16 if PROJ_RE.match(name) else torch.float32
        if tensor.dtype is not expected:
            raise AssertionError(f"{name}: dtype {tensor.dtype}, expected {expected}")


def write(state: dict[str, torch.Tensor]) -> None:
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)
    split = split_torch_state_dict_into_shards(
        state,
        filename_pattern="model{suffix}.safetensors",
        max_shard_size=MAX_SHARD_BYTES,
    )
    for filename, keys in split.filename_to_tensors.items():
        shard = {key: state[key].contiguous() for key in keys}
        save_file(shard, OUT_DIR / filename, metadata={"format": "pt"})
    index = {
        "metadata": split.metadata,
        "weight_map": split.tensor_to_filename,
    }
    (OUT_DIR / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")


def verify() -> None:
    """Re-read what was written and re-run the checks against the files on disk."""
    index = json.loads((OUT_DIR / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]
    state: dict[str, torch.Tensor] = {}
    for shard in sorted(set(weight_map.values())):
        with safe_open(OUT_DIR / shard, framework="pt") as f:
            for key in f.keys():
                state[key] = f.get_tensor(key)
    if set(state) != set(weight_map):
        raise AssertionError("weight_map does not match the tensors actually stored")
    check(state)

    original = load_state_dict()
    if set(original) != set(state):
        raise AssertionError("output key set differs from the input key set")
    for name, tensor in original.items():
        want = tensor.to(torch.bfloat16) if PROJ_RE.match(name) else tensor
        got = state[name]
        if got.shape != want.shape:
            raise AssertionError(f"{name}: shape {got.shape}, expected {want.shape}")
        if not torch.equal(got, want):
            raise AssertionError(f"{name}: values are not bit-exact")

    # Sharding budget: tensor data only, header excluded.
    per_shard: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        per_shard.setdefault(shard, []).append(name)
    for shard, names in sorted(per_shard.items()):
        total = sum(state[n].numel() * state[n].element_size() for n in names)
        if total > MAX_SHARD_BYTES and len(names) != 1:
            raise AssertionError(
                f"{shard}: {total} bytes over the {MAX_SHARD_BYTES} budget with {len(names)} tensors"
            )
        print(f"  {shard}: {len(names):3d} tensors, {total / 2**20:8.2f} MiB")


def main() -> None:
    state = cast(load_state_dict())
    check(state)  # fail loudly before writing anything
    write(state)
    verify()  # and again against the files on disk
    print(f"OK: {len(state)} tensors, {EXPECTED_BF16} bfloat16, written to {OUT_DIR}/")


if __name__ == "__main__":
    main()
