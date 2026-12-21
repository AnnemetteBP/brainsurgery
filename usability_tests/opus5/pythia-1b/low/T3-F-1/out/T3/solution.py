"""T3: mixed-precision sharded export of Pythia-1B.

Plain script on torch + safetensors + huggingface_hub's standard shard splitter.
"""

import json
import re
import shutil
from pathlib import Path

import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors.torch import load_file, save_file

SRC = Path("inputs/base/model.safetensors")
DST = Path("out/T3")
MAX_SHARD_BYTES = 256 * 1024 * 1024

# Exactly the four projection matrices per layer -> bfloat16.
BF16 = re.compile(
    r"^gpt_neox\.layers\.\d+\."
    r"(attention\.(query_key_value|dense)|mlp\.(dense_h_to_4h|dense_4h_to_h))"
    r"\.weight$"
)
# Non-parameter buffers -> dropped.
DROP = re.compile(
    r"^gpt_neox\.layers\.\d+\.attention\.(bias|masked_bias|rotary_emb\.inv_freq)$"
)

src = load_file(str(SRC))
print(f"loaded {len(src)} tensors from {SRC}")

out: dict[str, torch.Tensor] = {}
for name, t in src.items():
    if DROP.match(name):
        continue
    if BF16.match(name):
        out[name] = t.to(torch.float32).to(torch.bfloat16).contiguous()
    else:
        out[name] = t.to(torch.float32).contiguous()

# ---- required checks: fail loudly before writing ----
n_bf16 = sum(1 for t in out.values() if t.dtype is torch.bfloat16)
assert n_bf16 == 64, f"expected 64 bfloat16 tensors, got {n_bf16}"
qkv = "gpt_neox.layers.0.attention.query_key_value.weight"
assert out[qkv].dtype is torch.bfloat16, f"{qkv} is {out[qkv].dtype}"
emb = "gpt_neox.embed_in.weight"
assert out[emb].dtype is torch.float32, f"{emb} is {out[emb].dtype}"
assert len(out) == 196, f"expected 196 tensors, got {len(out)}"
assert len(src) - len(out) == 48, "expected exactly 48 dropped buffers"
assert not any(DROP.match(k) for k in out), "a buffer survived"
assert all(
    t.dtype in (torch.float32, torch.bfloat16) for t in out.values()
), "unexpected dtype in output"
assert set(out) | {k for k in src if DROP.match(k)} == set(src), "names changed"
print(f"checks passed: {len(out)} tensors, {n_bf16} bfloat16")

# ---- sharded write ----
split = split_torch_state_dict_into_shards(
    out, filename_pattern="model{suffix}.safetensors", max_shard_size=MAX_SHARD_BYTES
)
for fname, keys in split.filename_to_tensors.items():
    total = sum(out[k].numel() * out[k].element_size() for k in keys)
    assert total <= MAX_SHARD_BYTES or len(keys) == 1, f"{fname} over budget: {total}"

if DST.exists():
    shutil.rmtree(DST)
DST.mkdir(parents=True)
for fname, keys in split.filename_to_tensors.items():
    save_file({k: out[k] for k in keys}, str(DST / fname), metadata={"format": "pt"})
    print(f"wrote {fname}: {len(keys)} tensors")

index = {"metadata": split.metadata, "weight_map": split.tensor_to_filename}
(DST / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")

# ---- verify what landed on disk ----
seen: dict[str, torch.Tensor] = {}
for fname in sorted(set(split.tensor_to_filename.values())):
    seen.update(load_file(str(DST / fname)))
assert set(seen) == set(out) == set(index["weight_map"]), "index/disk key mismatch"
assert sum(1 for t in seen.values() if t.dtype is torch.bfloat16) == 64
assert len(seen) == 196
print(f"OK: {len(seen)} tensors across {len(set(split.tensor_to_filename.values()))} shards")
