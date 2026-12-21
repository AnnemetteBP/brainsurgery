"""T3: mixed-precision export with sharding for Pythia-1B.

Reads inputs/base/model.safetensors, casts exactly the 64 projection matrices
to bfloat16, upcasts everything else to float32, drops the 48 non-parameter
buffers, and writes a sharded safetensors checkpoint (<=256 MiB of tensor data
per shard) with a weight_map index to out/T3/.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors.torch import load_file, save_file

IN = Path("inputs/base/model.safetensors")
OUT = Path("out/T3")
MAX_SHARD_BYTES = 256 * 1024 * 1024  # 268,435,456

N_LAYERS = 16
PROJ_SUFFIXES = (
    "attention.query_key_value.weight",
    "attention.dense.weight",
    "mlp.dense_h_to_4h.weight",
    "mlp.dense_4h_to_h.weight",
)
BUFFER_SUFFIXES = (
    "attention.bias",
    "attention.masked_bias",
    "attention.rotary_emb.inv_freq",
)

# Exact name sets, built literally: no regex, so nothing can over-match
# embeddings, layer norms or the projection *biases*.
PROJ_KEYS = {
    f"gpt_neox.layers.{i}.{s}" for i in range(N_LAYERS) for s in PROJ_SUFFIXES
}
BUFFER_KEYS = {
    f"gpt_neox.layers.{i}.{s}" for i in range(N_LAYERS) for s in BUFFER_SUFFIXES
}
assert len(PROJ_KEYS) == 64 and len(BUFFER_KEYS) == 48


def main() -> None:
    src = load_file(str(IN))
    missing = (PROJ_KEYS | BUFFER_KEYS) - set(src)
    if missing:
        raise SystemExit(f"input is missing expected tensors: {sorted(missing)}")

    out: dict[str, torch.Tensor] = {}
    for name, t in src.items():
        if name in BUFFER_KEYS:
            continue
        target = torch.bfloat16 if name in PROJ_KEYS else torch.float32
        out[name] = t.to(torch.float32).to(target).contiguous()

    # --- required checks: fail loudly before writing anything ------------
    n_bf16 = sum(1 for t in out.values() if t.dtype is torch.bfloat16)
    if n_bf16 != 64:
        raise SystemExit(f"expected exactly 64 bfloat16 tensors, got {n_bf16}")
    qkv = "gpt_neox.layers.0.attention.query_key_value.weight"
    if out[qkv].dtype is not torch.bfloat16:
        raise SystemExit(f"{qkv} is {out[qkv].dtype}, expected bfloat16")
    emb = "gpt_neox.embed_in.weight"
    if out[emb].dtype is not torch.float32:
        raise SystemExit(f"{emb} is {out[emb].dtype}, expected float32")
    if len(out) != 196:
        raise SystemExit(f"expected 196 output tensors, got {len(out)}")
    non_bf16 = {t.dtype for n, t in out.items() if n not in PROJ_KEYS}
    if non_bf16 != {torch.float32}:
        raise SystemExit(f"non-projection tensors have dtypes {non_bf16}")
    for name in out:
        if not re.fullmatch(r"[A-Za-z0-9_.]+", name):
            raise SystemExit(f"unexpected tensor name {name!r}")

    # --- sharded write ---------------------------------------------------
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    split = split_torch_state_dict_into_shards(
        out,
        filename_pattern="model{suffix}.safetensors",
        max_shard_size=MAX_SHARD_BYTES,
    )
    for filename, keys in split.filename_to_tensors.items():
        shard = {k: out[k] for k in keys}
        payload = sum(t.numel() * t.element_size() for t in shard.values())
        if payload > MAX_SHARD_BYTES and len(shard) > 1:
            raise SystemExit(f"{filename}: {payload} bytes over budget with {len(shard)} tensors")
        save_file(shard, str(OUT / filename), metadata={"format": "pt"})

    if not split.is_sharded:
        raise SystemExit("output was not sharded; expected multiple shards")
    index = {"metadata": split.metadata, "weight_map": split.tensor_to_filename}
    if set(index["weight_map"]) != set(out):
        raise SystemExit("weight_map does not cover every tensor")
    (OUT / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")

    print(f"wrote {len(out)} tensors ({n_bf16} bf16) into "
          f"{len(split.filename_to_tensors)} shards under {OUT}")


if __name__ == "__main__":
    main()
