"""T3: mixed-precision sharded export of GPT-2 (124M).

Casts exactly the 48 projection matrices to bfloat16, keeps everything else
float32 bit-for-bit, drops the 12 causal-mask buffers, and writes a sharded
safetensors checkpoint with a 64 MiB shard budget plus an index file.

Tools: safetensors (0.5.3) for I/O, torch (2.14.0) for the dtype cast,
huggingface_hub's split_torch_state_dict_into_shards for the canonical
HF sharding/index layout.
"""

import json
import re
import shutil
import sys
from pathlib import Path

import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors.torch import load_file, save_file

SRC = Path("inputs/base/model.safetensors")
DST = Path("out/T3")
MAX_SHARD_BYTES = 64 * 1024 * 1024  # 67,108,864

# Exactly the four projection matrices per block. Anchored, dots escaped, and
# the numeric layer index bounded so nothing else can match.
PROJ = re.compile(
    r"^h\.\d+\.(?:attn\.(?:c_attn|c_proj)|mlp\.(?:c_fc|c_proj))\.weight$"
)
# Non-parameter buffer: the causal mask. `attn.bias` is a buffer, whereas
# `attn.c_attn.bias` / `attn.c_proj.bias` are real parameters.
BUFFER = re.compile(r"^h\.\d+\.attn\.bias$")


def fail(msg: str) -> None:
    raise SystemExit(f"CHECK FAILED: {msg}")


def main() -> None:
    src = load_file(str(SRC))
    print(f"loaded {len(src)} tensors from {SRC}")

    out: dict[str, torch.Tensor] = {}
    cast, dropped = [], []
    for name, t in src.items():
        if BUFFER.match(name):
            dropped.append(name)
            continue
        if PROJ.match(name):
            out[name] = t.to(torch.bfloat16)
            cast.append(name)
        else:
            # Everything else must be float32 with unchanged values.
            if t.dtype != torch.float32:
                fail(f"{name} is {t.dtype} in the input, expected float32")
            out[name] = t

    # ---- Required checks: fail loudly before writing anything. ----
    n_bf16 = sum(1 for t in out.values() if t.dtype == torch.bfloat16)
    if n_bf16 != 48:
        fail(f"expected exactly 48 bfloat16 tensors, got {n_bf16}")
    if out["h.0.attn.c_attn.weight"].dtype != torch.bfloat16:
        fail("h.0.attn.c_attn.weight is not bfloat16")
    if out["wte.weight"].dtype != torch.float32:
        fail("wte.weight is not float32")
    if len(out) != 148:
        fail(f"expected exactly 148 output tensors, got {len(out)}")

    # Extra guards on the hazards this task is about.
    if len(dropped) != 12:
        fail(f"expected to drop 12 mask buffers, dropped {len(dropped)}")
    if sorted(cast) != sorted(
        f"h.{i}.{p}.weight"
        for i in range(12)
        for p in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")
    ):
        fail("the set of bfloat16-cast tensors is not the intended 48 matrices")
    for name in ("wpe.weight", "ln_f.weight", "ln_f.bias"):
        if out[name].dtype != torch.float32:
            fail(f"{name} is not float32")
    for name, t in out.items():
        if t.dtype is torch.float32 and not torch.equal(t, src[name]):
            fail(f"{name} values changed")
    print(f"checks passed: {len(cast)} cast, {len(dropped)} buffers dropped, "
          f"{len(out)} tensors out")

    # ---- Write the sharded checkpoint. ----
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)

    split = split_torch_state_dict_into_shards(
        out,
        filename_pattern="model{suffix}.safetensors",
        max_shard_size=MAX_SHARD_BYTES,
    )
    for filename, keys in split.filename_to_tensors.items():
        shard = {k: out[k].contiguous() for k in keys}
        save_file(shard, str(DST / filename), metadata={"format": "pt"})

    index = {"metadata": split.metadata, "weight_map": split.tensor_to_filename}
    (DST / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n"
    )

    # ---- Verify what actually landed on disk. ----
    seen: dict[str, torch.Tensor] = {}
    for filename in sorted(set(index["weight_map"].values())):
        shard = load_file(str(DST / filename))
        payload = sum(t.numel() * t.element_size() for t in shard.values())
        if payload > MAX_SHARD_BYTES and len(shard) > 1:
            fail(f"{filename} holds {payload} bytes across {len(shard)} tensors")
        print(f"  {filename}: {len(shard)} tensors, {payload} bytes")
        seen.update(shard)
    if set(seen) != set(index["weight_map"]):
        fail("index weight_map does not match the tensors on disk")
    if len(seen) != 148:
        fail(f"wrote {len(seen)} tensors, expected 148")
    if sum(1 for t in seen.values() if t.dtype == torch.bfloat16) != 48:
        fail("re-read checkpoint does not have exactly 48 bfloat16 tensors")
    for name, t in seen.items():
        ref = src[name].to(torch.bfloat16) if PROJ.match(name) else src[name]
        if t.dtype != ref.dtype or not torch.equal(t, ref):
            fail(f"{name} differs from the expected tensor after the round trip")
    print(f"OK: wrote {DST} ({len(set(index['weight_map'].values()))} shards)")


if __name__ == "__main__":
    sys.exit(main())
