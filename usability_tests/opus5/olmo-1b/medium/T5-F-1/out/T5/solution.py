"""T5: fold a PEFT LoRA adapter into OLMo-1B base weights, export sharded.

Plain safetensors/torch surgery on the checkpoint files (no model
instantiation), plus huggingface_hub's canonical shard splitter for the
512 MiB-budget export.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch
from huggingface_hub import split_torch_state_dict_into_shards
from safetensors.torch import load_file, save_file

BASE = Path("inputs/base")
LORA = Path("inputs/lora")
OUT = Path("out/T5")

MAX_SHARD_BYTES = 512 * 1024 * 1024  # 536,870,912
EXPECTED_PAIRS = 32
EXPECTED_TENSORS = 114
PREFIX = "base_model.model."


class CheckFailed(RuntimeError):
    pass


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise CheckFailed(msg)


def load_base() -> dict[str, torch.Tensor]:
    index = json.loads((BASE / "model.safetensors.index.json").read_text())
    sd: dict[str, torch.Tensor] = {}
    for shard in sorted(set(index["weight_map"].values())):
        for name, tensor in load_file(BASE / shard).items():
            check(name not in sd, f"duplicate tensor name across base shards: {name}")
            sd[name] = tensor
    # Keep the base index's declared order so the export is reproducible.
    ordered = {name: sd[name] for name in index["weight_map"]}
    check(set(ordered) == set(sd), "base index weight_map disagrees with the shard contents")
    return ordered


def main() -> int:
    cfg = json.loads((LORA / "adapter_config.json").read_text())
    r, alpha = cfg["r"], cfg["lora_alpha"]
    check(r > 0, f"adapter r must be positive, got {r}")
    scale = alpha / r
    fan_in_fan_out = bool(cfg.get("fan_in_fan_out", False))

    base = load_base()
    check(
        len(base) == EXPECTED_TENSORS,
        f"base has {len(base)} tensors, expected {EXPECTED_TENSORS}",
    )
    adapter = load_file(LORA / "adapter_model.safetensors")

    # Group adapter tensors into (A, B) pairs keyed by the base weight name.
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for name, tensor in adapter.items():
        check(name.startswith(PREFIX), f"unexpected adapter key without PEFT prefix: {name}")
        stem = name[len(PREFIX) :]
        for side, suffix in (("A", ".lora_A.weight"), ("B", ".lora_B.weight")):
            if stem.endswith(suffix):
                target = stem[: -len(suffix)] + ".weight"
                slot = pairs.setdefault(target, {})
                check(side not in slot, f"duplicate lora_{side} for {target}")
                slot[side] = tensor
                break
        else:
            raise CheckFailed(f"adapter tensor is neither lora_A nor lora_B: {name}")

    complete = {t: p for t, p in pairs.items() if {"A", "B"} <= p.keys()}
    check(
        len(complete) == len(pairs),
        f"incomplete adapter pairs: {sorted(set(pairs) - set(complete))}",
    )
    # Required check 1: exactly 32 adapter pairs found and merged.
    check(
        len(complete) == EXPECTED_PAIRS,
        f"found {len(complete)} adapter pairs, expected {EXPECTED_PAIRS}",
    )

    merged = 0
    for target in sorted(complete):
        check(target in base, f"adapter target has no base tensor: {target}")
        a = complete[target]["A"].to(torch.float32)
        b = complete[target]["B"].to(torch.float32)
        check(a.ndim == 2 and b.ndim == 2, f"lora factors for {target} are not 2-D")
        check(
            a.shape[0] == b.shape[1] == r,
            f"lora rank mismatch for {target}: A{tuple(a.shape)} B{tuple(b.shape)} r={r}",
        )
        delta = scale * (b @ a)
        if fan_in_fan_out:
            delta = delta.T
        w = base[target]
        check(w.dtype == torch.float32, f"{target} is {w.dtype}, expected float32")
        check(
            delta.shape == w.shape,
            f"delta {tuple(delta.shape)} does not match {target} {tuple(w.shape)}",
        )
        base[target] = (w.to(torch.float32) + delta).contiguous()
        merged += 1
    check(merged == EXPECTED_PAIRS, f"merged {merged} weights, expected {EXPECTED_PAIRS}")

    # Required check 2: no adapter tensor survives into the output.
    leaked = [n for n in base if "lora_" in n]
    check(not leaked, f"adapter tensors leaked into the output: {leaked}")
    # Required check 3: the probe weight keeps its shape.
    probe = "model.layers.0.self_attn.q_proj.weight"
    check(probe in base, f"{probe} missing from the output")
    check(
        tuple(base[probe].shape) == (2048, 2048),
        f"{probe} has shape {tuple(base[probe].shape)}, expected (2048, 2048)",
    )
    # Required check 4: tensor count.
    check(
        len(base) == EXPECTED_TENSORS,
        f"output has {len(base)} tensors, expected {EXPECTED_TENSORS}",
    )
    check(
        all(t.dtype == torch.float32 for t in base.values()),
        "output contains a non-float32 tensor",
    )

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)

    split = split_torch_state_dict_into_shards(
        base, max_shard_size=MAX_SHARD_BYTES, filename_pattern="model{suffix}.safetensors"
    )
    for filename, names in split.filename_to_tensors.items():
        shard = {n: base[n].contiguous() for n in names}
        total = sum(t.numel() * t.element_size() for t in shard.values())
        check(
            total <= MAX_SHARD_BYTES or len(shard) == 1,
            f"shard {filename} holds {total} bytes of tensor data over the {MAX_SHARD_BYTES} budget",
        )
        save_file(shard, OUT / filename, metadata={"format": "pt"})

    weight_map = split.tensor_to_filename
    check(set(weight_map) == set(base), "weight_map does not cover exactly the output tensors")
    (OUT / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "total_size": sum(t.numel() * t.element_size() for t in base.values())
                },
                "weight_map": weight_map,
            },
            indent=2,
        )
        + "\n"
    )

    print(
        f"merged {merged} adapter pairs (scale={scale}, fan_in_fan_out={fan_in_fan_out}); "
        f"wrote {len(base)} tensors across {len(split.filename_to_tensors)} shards to {OUT}"
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CheckFailed as exc:
        print(f"CHECK FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
