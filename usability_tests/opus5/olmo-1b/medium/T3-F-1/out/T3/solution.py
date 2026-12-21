"""T3: mixed-precision export with sharding for OLMo-1B-0724-hf.

Reads the sharded float32 checkpoint in inputs/base/, casts exactly the 112
projection matrices to bfloat16, leaves every other tensor untouched, and
writes a sharded safetensors checkpoint (256 MiB budget) with an index file
to out/T3/.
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

PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
N_LAYERS = 16

# Exact, literal target set -- no regex, so nothing can over-match onto
# embeddings, norms or biases.
TARGETS = frozenset(
    f"model.layers.{i}.{p}.weight" for i in range(N_LAYERS) for p in PROJECTIONS
)

EXPECTED_BF16 = 112
EXPECTED_TOTAL = 114


def die(msg: str) -> None:
    raise SystemExit(f"FAIL: {msg}")


def load_state_dict() -> dict[str, torch.Tensor]:
    index_path = os.path.join(IN_DIR, "model.safetensors.index.json")
    with open(index_path) as fh:
        weight_map = json.load(fh)["weight_map"]

    state: dict[str, torch.Tensor] = {}
    by_file: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        by_file.setdefault(shard, []).append(name)

    for shard, names in by_file.items():
        with safe_open(os.path.join(IN_DIR, shard), framework="pt") as fh:
            for name in names:
                state[name] = fh.get_tensor(name)

    # Preserve the input index ordering for a deterministic shard layout.
    return {name: state[name] for name in weight_map}


def main() -> None:
    state = load_state_dict()

    missing = TARGETS - state.keys()
    if missing:
        die(f"{len(missing)} expected projection matrices absent, e.g. {sorted(missing)[:3]}")

    for name in TARGETS:
        state[name] = state[name].to(torch.bfloat16)

    # ---- required checks, before anything is written -------------------
    bf16 = [n for n, t in state.items() if t.dtype is torch.bfloat16]
    if len(bf16) != EXPECTED_BF16:
        die(f"expected {EXPECTED_BF16} bfloat16 tensors, found {len(bf16)}: {sorted(bf16)[:5]}")

    probe = "model.layers.0.self_attn.q_proj.weight"
    if state[probe].dtype is not torch.bfloat16:
        die(f"{probe} is {state[probe].dtype}, expected bfloat16")

    emb = "model.embed_tokens.weight"
    if state[emb].dtype is not torch.float32:
        die(f"{emb} is {state[emb].dtype}, expected float32")

    if len(state) != EXPECTED_TOTAL:
        die(f"expected {EXPECTED_TOTAL} tensors, found {len(state)}")

    non_bf16 = [n for n, t in state.items() if t.dtype is not torch.bfloat16]
    bad = [n for n in non_bf16 if state[n].dtype is not torch.float32]
    if bad:
        die(f"non-target tensors are not float32: {bad[:5]}")
    # ---------------------------------------------------------------------

    split = split_torch_state_dict_into_shards(
        state,
        max_shard_size=MAX_SHARD_BYTES,
        filename_pattern="model{suffix}.safetensors",
    )

    # Sharding invariant: a shard is either a single oversized tensor or fits
    # the budget.
    for filename, names in split.filename_to_tensors.items():
        total = sum(state[n].numel() * state[n].element_size() for n in names)
        if total > MAX_SHARD_BYTES and len(names) != 1:
            die(f"{filename} holds {len(names)} tensors totalling {total} bytes > budget")

    if os.path.isdir(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    os.makedirs(OUT_DIR)

    for filename, names in split.filename_to_tensors.items():
        shard = {n: state[n].contiguous() for n in names}
        save_file(shard, os.path.join(OUT_DIR, filename), metadata={"format": "pt"})

    if split.is_sharded:
        index = {"metadata": split.metadata, "weight_map": split.tensor_to_filename}
    else:
        index = {
            "metadata": split.metadata,
            "weight_map": {n: "model.safetensors" for n in state},
        }
    with open(os.path.join(OUT_DIR, "model.safetensors.index.json"), "w") as fh:
        json.dump(index, fh, indent=2, sort_keys=True)
        fh.write("\n")

    # ---- verify what actually landed on disk ----------------------------
    written: dict[str, torch.dtype] = {}
    for filename in sorted(set(index["weight_map"].values())):
        with safe_open(os.path.join(OUT_DIR, filename), framework="pt") as fh:
            for name in fh.keys():
                if name in written:
                    die(f"{name} written to more than one shard")
                written[name] = fh.get_slice(name).get_dtype()

    if len(written) != EXPECTED_TOTAL:
        die(f"wrote {len(written)} tensors, expected {EXPECTED_TOTAL}")
    n_bf16 = sum(1 for d in written.values() if d == "BF16")
    if n_bf16 != EXPECTED_BF16:
        die(f"wrote {n_bf16} bfloat16 tensors, expected {EXPECTED_BF16}")
    if written[probe] != "BF16":
        die(f"on disk {probe} is {written[probe]}")
    if written[emb] != "F32":
        die(f"on disk {emb} is {written[emb]}")
    if written.keys() != index["weight_map"].keys():
        die("index weight_map does not match the tensors on disk")

    print(
        f"OK: {len(written)} tensors, {n_bf16} bfloat16, "
        f"{len(set(index['weight_map'].values()))} shards in {OUT_DIR}"
    )


if __name__ == "__main__":
    sys.exit(main())
