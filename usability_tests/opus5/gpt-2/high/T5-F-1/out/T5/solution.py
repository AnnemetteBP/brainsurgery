#!/usr/bin/env python
"""T5: fold a PEFT LoRA adapter into GPT-2 base weights and write it sharded.

Plain script over safetensors + torch, with huggingface_hub's canonical shard
splitter. The whole merge is done on the checkpoint files: the model is never
instantiated, so every non-adapted tensor (including the `h.<i>.attn.bias`
causal-mask buffers, which a `from_pretrained` / `save_pretrained` round trip
would rename or drop) is carried over bit-exact.

All "Required checks" from TASK.md are hard assertions; the script raises
before writing anything if one of them does not hold, and re-verifies the
result after writing.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors.torch import load_file, save_file

BASE = Path("inputs/base/model.safetensors")
LORA_DIR = Path("inputs/lora")
OUT_DIR = Path("out/T5")

MAX_SHARD_BYTES = 100 * 1024 * 1024  # 100 MiB of tensor data per shard
EXPECTED_PAIRS = 12
EXPECTED_TENSORS = 160
INDEX_NAME = "model.safetensors.index.json"


class CheckFailed(AssertionError):
    """A required check did not hold."""


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise CheckFailed(msg)


def main() -> int:
    # ---- load ---------------------------------------------------------
    cfg = json.loads((LORA_DIR / "adapter_config.json").read_text())
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    fan_in_fan_out = bool(cfg["fan_in_fan_out"])
    targets = list(cfg["target_modules"])
    check(r > 0, f"adapter_config r must be positive, got {r}")
    scale = alpha / r

    base = load_file(BASE)
    adapter = load_file(LORA_DIR / "adapter_model.safetensors")
    n_base = len(base)
    print(f"base: {n_base} tensors | adapter: {len(adapter)} tensors")
    print(f"r={r} lora_alpha={alpha} scale={scale} fan_in_fan_out={fan_in_fan_out}")

    # ---- pair up adapter factors and map them onto base names ---------
    prefix = "base_model.model."
    pairs: dict[str, tuple[str, str]] = {}
    for key in adapter:
        if not key.endswith(".lora_A.weight"):
            continue
        check(key.startswith(prefix), f"unexpected adapter key prefix: {key}")
        b_key = key[: -len(".lora_A.weight")] + ".lora_B.weight"
        check(b_key in adapter, f"lora_A without matching lora_B: {key}")
        module = key[len(prefix) : -len(".lora_A.weight")]
        check(
            any(module == t or module.endswith("." + t) for t in targets),
            f"adapted module {module!r} is not in target_modules {targets}",
        )
        base_key = module + ".weight"
        check(base_key in base, f"no base tensor for adapter module: {base_key}")
        check(base_key not in pairs, f"duplicate adapter pair for {base_key}")
        pairs[base_key] = (key, b_key)

    lora_keys = {k for k in adapter if ".lora_A." in k or ".lora_B." in k}
    check(
        len(lora_keys) == 2 * len(pairs),
        f"unpaired adapter tensors: {len(lora_keys)} lora tensors for {len(pairs)} pairs",
    )
    # required check 1
    check(
        len(pairs) == EXPECTED_PAIRS,
        f"expected {EXPECTED_PAIRS} adapter pairs, found {len(pairs)}",
    )

    # ---- merge --------------------------------------------------------
    merged: dict[str, torch.Tensor] = dict(base)
    for base_key, (a_key, b_key) in sorted(pairs.items()):
        w = base[base_key]
        a = adapter[a_key]
        b = adapter[b_key]
        check(w.dtype == torch.float32, f"{base_key} is {w.dtype}, expected float32")
        check(
            a.dtype == torch.float32 and b.dtype == torch.float32,
            f"adapter factors for {base_key} are not float32",
        )
        check(a.ndim == 2 and b.ndim == 2, f"adapter factors for {base_key} are not 2-D")
        check(
            a.shape[0] == r and b.shape[1] == r,
            f"adapter rank mismatch for {base_key}: A{tuple(a.shape)} B{tuple(b.shape)} r={r}",
        )
        delta = scale * (b.to(torch.float32) @ a.to(torch.float32))  # [out, in]
        if fan_in_fan_out:
            # base weight is Conv1D [in, out]; the low-rank product is [out, in]
            delta = delta.T
        check(
            delta.shape == w.shape,
            f"delta {tuple(delta.shape)} does not match {base_key} {tuple(w.shape)}",
        )
        new = (w.to(torch.float32) + delta).contiguous()
        check(torch.isfinite(new).all().item(), f"non-finite values after merging {base_key}")
        merged[base_key] = new
        print(f"  merged {base_key} {tuple(w.shape)}")

    # ---- pre-write required checks ------------------------------------
    bad = sorted(k for k in merged if "lora_" in k)
    check(not bad, f"adapter tensors leaked into the output: {bad}")  # required check 2
    probe = "h.0.attn.c_attn.weight"
    check(probe in merged, f"{probe} missing from the output")
    check(
        tuple(merged[probe].shape) == (768, 2304),
        f"{probe} has shape {tuple(merged[probe].shape)}, expected (768, 2304)",
    )  # required check 3
    check(
        len(merged) == EXPECTED_TENSORS,
        f"output has {len(merged)} tensors, expected {EXPECTED_TENSORS}",
    )  # required check 4
    check(
        set(merged) == set(base),
        "output key set differs from the base key set",
    )
    for k, v in merged.items():
        check(v.dtype == base[k].dtype, f"{k} changed dtype")
        check(v.shape == base[k].shape, f"{k} changed shape")

    # ---- shard and write ----------------------------------------------
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True)

    split = split_torch_state_dict_into_shards(
        merged, max_shard_size=MAX_SHARD_BYTES, filename_pattern="model{suffix}.safetensors"
    )
    for filename, keys in split.filename_to_tensors.items():
        nbytes = sum(merged[k].numel() * merged[k].element_size() for k in keys)
        oversized = [k for k in keys if merged[k].numel() * merged[k].element_size() > MAX_SHARD_BYTES]
        check(
            nbytes <= MAX_SHARD_BYTES or (len(keys) == 1 and oversized),
            f"shard {filename} holds {nbytes} bytes of tensor data, over the {MAX_SHARD_BYTES} limit",
        )
        save_file({k: merged[k] for k in keys}, OUT_DIR / filename, metadata={"format": "pt"})
        print(f"  wrote {filename}: {len(keys)} tensors, {nbytes} bytes")

    weight_map = split.tensor_to_filename
    check(set(weight_map) == set(merged), "weight_map does not cover exactly the output tensors")
    index = {
        "metadata": {"total_size": sum(v.numel() * v.element_size() for v in merged.values())},
        "weight_map": dict(sorted(weight_map.items())),
    }
    (OUT_DIR / INDEX_NAME).write_text(json.dumps(index, indent=2, sort_keys=False) + "\n")
    print(f"  wrote {INDEX_NAME}")

    # ---- verify what landed on disk -----------------------------------
    on_disk: dict[str, torch.Tensor] = {}
    for filename in sorted(set(weight_map.values())):
        path = OUT_DIR / filename
        check(path.is_file(), f"index references a missing shard: {filename}")
        for k, v in load_file(path).items():
            check(k not in on_disk, f"tensor {k} appears in more than one shard")
            check(weight_map[k] == filename, f"weight_map points {k} at the wrong shard")
            on_disk[k] = v
    check(
        len(on_disk) == EXPECTED_TENSORS,
        f"read back {len(on_disk)} tensors, expected {EXPECTED_TENSORS}",
    )
    check(not [k for k in on_disk if "lora_" in k], "adapter tensor found on disk")
    for k, v in on_disk.items():
        check(v.dtype == base[k].dtype and v.shape == base[k].shape, f"{k} changed on disk")
        if k in pairs:
            ref = base[k] + scale * (
                (adapter[pairs[k][1]] @ adapter[pairs[k][0]]).T
                if fan_in_fan_out
                else adapter[pairs[k][1]] @ adapter[pairs[k][0]]
            )
            err = torch.linalg.norm(v - ref) / torch.linalg.norm(ref)
            check(err.item() <= 1e-6, f"{k} relative error {err.item():.3e} too large")
        else:
            check(torch.equal(v, base[k]), f"unchanged tensor {k} is not bit-exact")

    n_shards = len(set(weight_map.values()))
    print(
        f"OK: {len(pairs)} pairs merged, {len(on_disk)} tensors in {n_shards} shards, "
        f"{len(on_disk) - len(pairs)} unchanged tensors bit-exact"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
