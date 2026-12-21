#!/usr/bin/env python
"""T3: mixed-precision sharded export of Pythia-1B.

Route: plain script on safetensors + torch for the tensor edits, and
huggingface_hub's `split_torch_state_dict_into_shards` (the helper that backs
`transformers`' `save_pretrained`) for the sharded layout + index file.
"""
from __future__ import annotations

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
MAX_SHARD_BYTES = 256 * 1024 * 1024  # 268,435,456

# Exactly the four projection matrices per layer -> bfloat16.
PROJ = re.compile(
    r"^gpt_neox\.layers\.\d+\."
    r"(attention\.(query_key_value|dense)|mlp\.dense_(h_to_4h|4h_to_h))"
    r"\.weight$"
)
# Non-parameter buffers -> dropped.
BUFFER = re.compile(
    r"^gpt_neox\.layers\.\d+\.attention\."
    r"(bias|masked_bias|rotary_emb\.inv_freq)$"
)


def die(msg: str) -> None:
    raise SystemExit(f"CHECK FAILED: {msg}")


def main() -> None:
    src = load_file(str(SRC))
    print(f"loaded {len(src)} tensors from {SRC}")

    out: dict[str, torch.Tensor] = {}
    dropped: list[str] = []
    for name, t in src.items():  # on-disk order preserved
        if BUFFER.match(name):
            dropped.append(name)
            continue
        if PROJ.match(name):
            out[name] = t.to(torch.float32).to(torch.bfloat16).contiguous()
        else:
            out[name] = t.to(torch.float32).contiguous()

    # --- required checks, before writing ------------------------------------
    n_bf16 = sum(1 for t in out.values() if t.dtype is torch.bfloat16)
    if n_bf16 != 64:
        die(f"expected exactly 64 bfloat16 tensors, got {n_bf16}")
    k = "gpt_neox.layers.0.attention.query_key_value.weight"
    if out[k].dtype is not torch.bfloat16:
        die(f"{k} is {out[k].dtype}, expected bfloat16")
    k = "gpt_neox.embed_in.weight"
    if out[k].dtype is not torch.float32:
        die(f"{k} is {out[k].dtype}, expected float32")
    if len(out) != 196:
        die(f"expected 196 output tensors, got {len(out)}")

    # --- extra invariants ---------------------------------------------------
    if len(dropped) != 48:
        die(f"expected to drop 48 buffers, dropped {len(dropped)}")
    bad = [n for n, t in out.items()
           if t.dtype not in (torch.float32, torch.bfloat16)]
    if bad:
        die(f"unexpected dtypes: {bad[:5]}")
    if set(out) | set(dropped) != set(src):
        die("output key set + dropped keys != input key set (names changed?)")
    for n, t in out.items():
        if t.shape != src[n].shape:
            die(f"shape changed for {n}")

    # --- sharded write ------------------------------------------------------
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir(parents=True)
    split = split_torch_state_dict_into_shards(
        out,
        filename_pattern="model{suffix}.safetensors",
        max_shard_size=MAX_SHARD_BYTES,
    )
    for filename, keys in split.filename_to_tensors.items():
        save_file({k: out[k] for k in keys}, DST / filename,
                  metadata={"format": "pt"})

    if not split.is_sharded:
        die("output is not sharded")
    index = {"metadata": split.metadata, "weight_map": split.tensor_to_filename}
    (DST / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n"
    )

    # --- post-write verification -------------------------------------------
    wm = index["weight_map"]
    if set(wm) != set(out):
        die("weight_map does not cover exactly the output tensors")
    seen: dict[str, str] = {}
    for filename in sorted(set(wm.values())):
        shard = load_file(str(DST / filename))
        nbytes = sum(t.numel() * t.element_size() for t in shard.values())
        if nbytes > MAX_SHARD_BYTES and len(shard) > 1:
            die(f"{filename}: {nbytes} bytes over budget with {len(shard)} tensors")
        for n, t in shard.items():
            if n in seen:
                die(f"{n} duplicated in {filename} and {seen[n]}")
            seen[n] = filename
            if wm[n] != filename:
                die(f"weight_map says {n} -> {wm[n]}, found in {filename}")
            if t.dtype != out[n].dtype or t.shape != out[n].shape:
                die(f"round-trip mismatch for {n}")
            if not torch.equal(t, out[n]):
                die(f"values differ after round-trip for {n}")
        print(f"  {filename}: {len(shard):3d} tensors, {nbytes:,} bytes")
    if len(seen) != 196:
        die(f"round-trip found {len(seen)} tensors, expected 196")

    print(f"OK: {len(out)} tensors ({n_bf16} bf16, {len(out)-n_bf16} fp32), "
          f"{len(set(wm.values()))} shards, dropped {len(dropped)} buffers")


if __name__ == "__main__":
    sys.exit(main())
