"""T3: mixed-precision sharded export of GPT-2 (124M).

Reads inputs/base/model.safetensors, casts exactly the 48 projection matrices
to bfloat16, drops the 12 causal-mask buffers, keeps everything else float32
bit-for-bit, and writes a sharded safetensors checkpoint with an index to
out/T3/.

Tools: safetensors (load/save), torch (cast), huggingface_hub's
split_torch_state_dict_into_shards (the same splitter transformers uses for
sharded exports).  Every required check is an assertion that raises before a
single output file is written; the output is re-read and re-verified after.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors import safe_open
from safetensors.torch import load_file, save_file

SRC = Path("inputs/base/model.safetensors")
DST = Path("out/T3")
MAX_SHARD_BYTES = 64 * 1024 * 1024  # 67_108_864
N_LAYERS = 12

# The projection matrices to cast, with their expected shapes.  Named
# explicitly rather than matched by regex: `.*weight` would also hit the
# embeddings and the layer norms.
CAST_SHAPES = {
    "attn.c_attn.weight": (768, 2304),
    "attn.c_proj.weight": (768, 768),
    "mlp.c_fc.weight": (768, 3072),
    "mlp.c_proj.weight": (3072, 768),
}
CAST_KEYS = {
    f"h.{i}.{suffix}": shape
    for i in range(N_LAYERS)
    for suffix, shape in CAST_SHAPES.items()
}
# Non-parameter buffers to delete (the causal masks), named explicitly so a
# real parameter can never be dropped by accident.
DROP_KEYS = {f"h.{i}.attn.bias": (1, 1, 1024, 1024) for i in range(N_LAYERS)}

EXPECTED_IN = 160
EXPECTED_CAST = 48
EXPECTED_OUT = 148


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"CHECK FAILED: {message}")


def bits(t: torch.Tensor) -> torch.Tensor:
    """Bit pattern of a tensor, for exact comparison (no float equality)."""
    n = t.element_size()
    dtype = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[n]
    return t.contiguous().view(dtype)


def main() -> None:
    check(SRC.is_file(), f"input {SRC} not found")
    src = load_file(str(SRC))

    # Preserve the order in which the keys appear in the source file: shard
    # packing is order-dependent.
    with safe_open(str(SRC), framework="pt") as f:
        order = list(f.keys())
    check(sorted(order) == sorted(src), "key order listing disagrees with loaded keys")

    check(len(src) == EXPECTED_IN, f"expected {EXPECTED_IN} input tensors, got {len(src)}")
    check(
        all(t.dtype is torch.float32 for t in src.values()),
        "every input tensor was expected to be float32",
    )

    # The named keys must all exist, with the documented shapes.
    for name, shape in {**CAST_KEYS, **DROP_KEYS}.items():
        check(name in src, f"expected tensor {name!r} is missing from the input")
        check(
            tuple(src[name].shape) == shape,
            f"{name}: expected shape {shape}, got {tuple(src[name].shape)}",
        )
    check(len(CAST_KEYS) == EXPECTED_CAST, f"cast list has {len(CAST_KEYS)} keys, expected {EXPECTED_CAST}")
    check(len(DROP_KEYS) == N_LAYERS, f"drop list has {len(DROP_KEYS)} keys, expected {N_LAYERS}")
    check(not (CAST_KEYS.keys() & DROP_KEYS.keys()), "a key is both cast and dropped")

    out: dict[str, torch.Tensor] = {}
    for name in order:
        if name in DROP_KEYS:
            continue
        t = src[name]
        out[name] = t.to(torch.bfloat16) if name in CAST_KEYS else t.clone()

    # ---- Required checks, before anything is written -------------------
    n_bf16 = sum(1 for t in out.values() if t.dtype is torch.bfloat16)
    check(n_bf16 == EXPECTED_CAST, f"expected exactly {EXPECTED_CAST} bfloat16 tensors, got {n_bf16}")
    check(
        out["h.0.attn.c_attn.weight"].dtype is torch.bfloat16,
        "h.0.attn.c_attn.weight is not bfloat16",
    )
    check(out["wte.weight"].dtype is torch.float32, "wte.weight is not float32")
    check(len(out) == EXPECTED_OUT, f"expected exactly {EXPECTED_OUT} output tensors, got {len(out)}")

    # ---- Further invariants -------------------------------------------
    check(set(out) == set(src) - set(DROP_KEYS), "output key set is not the input minus the buffers")
    check(
        {k for k, t in out.items() if t.dtype is torch.bfloat16} == set(CAST_KEYS),
        "the set of bfloat16 tensors is not exactly the 48 projection matrices",
    )
    for name, t in out.items():
        check(tuple(t.shape) == tuple(src[name].shape), f"{name}: shape changed")
        if name in CAST_KEYS:
            check(
                torch.equal(bits(t), bits(src[name].to(torch.bfloat16))),
                f"{name}: bfloat16 cast is not round-to-nearest-even of the input",
            )
        else:
            check(t.dtype is torch.float32, f"{name}: expected float32, got {t.dtype}")
            check(torch.equal(bits(t), bits(src[name])), f"{name}: value changed")

    # ---- Shard ---------------------------------------------------------
    split = split_torch_state_dict_into_shards(
        out, filename_pattern="model{suffix}.safetensors", max_shard_size=MAX_SHARD_BYTES
    )
    for filename, keys in split.filename_to_tensors.items():
        size = sum(out[k].numel() * out[k].element_size() for k in keys)
        if size > MAX_SHARD_BYTES:
            check(
                len(keys) == 1,
                f"{filename}: {size} bytes of tensor data exceeds {MAX_SHARD_BYTES} "
                f"and holds {len(keys)} tensors, not a single oversized one",
            )
    check(
        sum(len(k) for k in split.filename_to_tensors.values()) == EXPECTED_OUT,
        "the shards do not hold every output tensor exactly once",
    )
    check(len(split.tensor_to_filename) == EXPECTED_OUT, "weight_map does not cover every tensor")

    # ---- Write ---------------------------------------------------------
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    for filename, keys in split.filename_to_tensors.items():
        save_file({k: out[k] for k in keys}, str(DST / filename), metadata={"format": "pt"})
    index = {
        "metadata": {"total_size": sum(t.numel() * t.element_size() for t in out.values())},
        "weight_map": split.tensor_to_filename,
    }
    (DST / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")

    # ---- Verify what landed on disk ------------------------------------
    written = json.loads((DST / "model.safetensors.index.json").read_text())
    reloaded: dict[str, torch.Tensor] = {}
    for filename in sorted(set(written["weight_map"].values())):
        shard = load_file(str(DST / filename))
        check(not (shard.keys() & reloaded.keys()), f"{filename}: duplicate tensor across shards")
        reloaded.update(shard)
    check(set(reloaded) == set(written["weight_map"]), "weight_map and shard contents disagree")
    check(len(reloaded) == EXPECTED_OUT, f"reloaded {len(reloaded)} tensors, expected {EXPECTED_OUT}")
    check(
        sum(1 for t in reloaded.values() if t.dtype is torch.bfloat16) == EXPECTED_CAST,
        "reloaded checkpoint does not hold exactly 48 bfloat16 tensors",
    )
    check(reloaded["h.0.attn.c_attn.weight"].dtype is torch.bfloat16, "reloaded h.0.attn.c_attn.weight is not bfloat16")
    check(reloaded["wte.weight"].dtype is torch.float32, "reloaded wte.weight is not float32")
    for name, t in reloaded.items():
        check(t.dtype is out[name].dtype, f"{name}: dtype changed on disk")
        check(torch.equal(bits(t), bits(out[name])), f"{name}: value changed on disk")
    files = {p.name for p in DST.iterdir()}
    check(
        files == set(written["weight_map"].values()) | {"model.safetensors.index.json"},
        f"unexpected files in {DST}: {sorted(files)}",
    )

    n_shards = len(set(written["weight_map"].values()))
    print(f"OK: {len(reloaded)} tensors ({EXPECTED_CAST} bfloat16) in {n_shards} shards -> {DST}")
    for filename in sorted(set(written["weight_map"].values())):
        keys = [k for k, v in written["weight_map"].items() if v == filename]
        size = sum(reloaded[k].numel() * reloaded[k].element_size() for k in keys)
        print(f"  {filename}: {len(keys):3d} tensors, {size:>10,} bytes")


if __name__ == "__main__":
    sys.exit(main())
