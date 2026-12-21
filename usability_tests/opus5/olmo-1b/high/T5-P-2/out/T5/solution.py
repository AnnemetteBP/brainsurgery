#!/usr/bin/env python3
"""T5: merge a PEFT LoRA adapter into OLMo-1B base weights and write a sharded
safetensors checkpoint.

    W <- W + (lora_alpha / r) * B @ A        (fan_in_fan_out = false)

Sharding: tensors are emitted in the base checkpoint's own (alphabetical) key
order and packed greedily into shards of at most 512 MiB of tensor data. A
tensor that on its own dominates the budget (more than half of it) is stored
alone in its own shard, which is what happens to model.embed_tokens.weight and
lm_head.weight (412 MB each).
"""

from __future__ import annotations

import json
import os
import re
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BASE_DIR = os.path.join(ROOT, "inputs", "base")
LORA_DIR = os.path.join(ROOT, "inputs", "lora")
OUT_DIR = os.path.join(ROOT, "out", "T5")

SHARD_BUDGET = 512 * 1024 * 1024          # 536,870,912 bytes of tensor data
SOLO_THRESHOLD = SHARD_BUDGET // 2        # a tensor above this gets its own shard

EXPECTED_PAIRS = 32
EXPECTED_TENSORS = 114


class CheckFailed(RuntimeError):
    pass


def check(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


# --------------------------------------------------------------------------
# 1. base checkpoint index
# --------------------------------------------------------------------------
base_index_path = os.path.join(BASE_DIR, "model.safetensors.index.json")
with open(base_index_path) as fh:
    base_index = json.load(fh)
base_map = base_index["weight_map"]
check(len(base_map) == EXPECTED_TENSORS,
      f"base index lists {len(base_map)} tensors, expected {EXPECTED_TENSORS}")

base_files = sorted(set(base_map.values()))
handles = {f: safe_open(os.path.join(BASE_DIR, f), framework="pt", device="cpu")
           for f in base_files}

base_meta: dict[str, tuple[tuple[int, ...], torch.dtype]] = {}
for name, fname in base_map.items():
    sl = handles[fname].get_slice(name)
    dtype = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}[
        sl.get_dtype()]
    base_meta[name] = (tuple(sl.get_shape()), dtype)

check(all(dt == torch.float32 for _, dt in base_meta.values()),
      "expected every base tensor to be float32")
print(f"base: {len(base_meta)} tensors in {len(base_files)} shard file(s)")

# --------------------------------------------------------------------------
# 2. adapter: config, name mapping, pairing
# --------------------------------------------------------------------------
with open(os.path.join(LORA_DIR, "adapter_config.json")) as fh:
    acfg = json.load(fh)
r = int(acfg["r"])
alpha = float(acfg["lora_alpha"])
fan_in_fan_out = bool(acfg.get("fan_in_fan_out", False))
scale = alpha / r
check(r > 0, "adapter config has non-positive r")
print(f"adapter: r={r} alpha={alpha:g} scale={scale:g} fan_in_fan_out={fan_in_fan_out}")

lora_f = safe_open(os.path.join(LORA_DIR, "adapter_model.safetensors"),
                   framework="pt", device="cpu")
lora_names = list(lora_f.keys())

# base_model.model.<base name without .weight>.lora_A[.<adapter>].weight
LORA_RE = re.compile(r"^base_model\.model\.(?P<mod>.+)\.lora_(?P<ab>[AB])"
                     r"(?:\.[^.]+)?\.weight$")

pairs: dict[str, dict[str, str]] = {}
for name in lora_names:
    m = LORA_RE.match(name)
    check(m is not None, f"unrecognised adapter tensor name: {name}")
    target = m.group("mod") + ".weight"
    slot = pairs.setdefault(target, {})
    check(m.group("ab") not in slot,
          f"duplicate lora_{m.group('ab')} factor for {target}")
    slot[m.group("ab")] = name

check(len(lora_names) == 2 * EXPECTED_PAIRS,
      f"adapter has {len(lora_names)} tensors, expected {2 * EXPECTED_PAIRS}")
check(len(pairs) == EXPECTED_PAIRS,
      f"found {len(pairs)} adapter pairs, expected {EXPECTED_PAIRS}")
for target, slot in pairs.items():
    check(set(slot) == {"A", "B"}, f"incomplete A/B pair for {target}: {sorted(slot)}")
    check(target in base_map, f"adapter targets {target}, which is not in the base")

targets = set(pairs)
print(f"adapter: {len(lora_names)} tensors -> {len(pairs)} A/B pairs, all matched to base")

# --------------------------------------------------------------------------
# 3. precompute the deltas (float32) and validate shapes
# --------------------------------------------------------------------------
deltas: dict[str, torch.Tensor] = {}
for target, slot in sorted(pairs.items()):
    A = lora_f.get_tensor(slot["A"]).to(torch.float32)
    B = lora_f.get_tensor(slot["B"]).to(torch.float32)
    base_shape, _ = base_meta[target]
    check(A.ndim == 2 and B.ndim == 2, f"{target}: adapter factors must be 2-D")
    check(A.shape[0] == r, f"{target}: lora_A has rank {A.shape[0]}, config says r={r}")
    check(B.shape[1] == r, f"{target}: lora_B has rank {B.shape[1]}, config says r={r}")
    delta = scale * (B @ A)                    # [out, in]
    if fan_in_fan_out:
        delta = delta.T.contiguous()
    check(tuple(delta.shape) == base_shape,
          f"{target}: delta {tuple(delta.shape)} does not match base {base_shape}")
    deltas[target] = delta
check(len(deltas) == EXPECTED_PAIRS,
      f"computed {len(deltas)} deltas, expected {EXPECTED_PAIRS}")

# --------------------------------------------------------------------------
# 4. shard plan over the base key order (== alphabetical, as written by safetensors)
# --------------------------------------------------------------------------
order = sorted(base_map)
sizes: dict[str, int] = {}
for n in order:
    shape, dtype = base_meta[n]
    numel = 1
    for d in shape:
        numel *= d
    sizes[n] = numel * torch.empty((), dtype=dtype).element_size()

shards: list[list[str]] = []
current: list[str] = []
current_size = 0
for name in order:
    size = sizes[name]
    solo = size > SOLO_THRESHOLD
    if current and (solo or current_size + size > SHARD_BUDGET):
        shards.append(current)
        current, current_size = [], 0
    current.append(name)
    current_size += size
    if solo:
        shards.append(current)
        current, current_size = [], 0
if current:
    shards.append(current)

n_shards = len(shards)
shard_names = [f"model-{i + 1:05d}-of-{n_shards:05d}.safetensors" for i in range(n_shards)]
for names, fname in zip(shards, shard_names):
    total = sum(sizes[n] for n in names)
    check(total <= SHARD_BUDGET or len(names) == 1,
          f"{fname}: {total} bytes of tensor data exceeds the {SHARD_BUDGET} byte budget")
    print(f"  {fname}: {len(names):3d} tensor(s), {total:,} bytes")

# --------------------------------------------------------------------------
# 5. required checks, before writing anything
# --------------------------------------------------------------------------
planned = [n for names in shards for n in names]
check(len(deltas) == EXPECTED_PAIRS,
      f"exactly {EXPECTED_PAIRS} adapter pairs must be merged, got {len(deltas)}")
check(not any("lora_" in n for n in planned),
      "an output tensor name contains 'lora_'")
probe = "model.layers.0.self_attn.q_proj.weight"
check(probe in planned and base_meta[probe][0] == (2048, 2048),
      f"{probe} must be present with shape [2048, 2048]")
check(len(planned) == EXPECTED_TENSORS and len(set(planned)) == EXPECTED_TENSORS,
      f"output would have {len(planned)} tensors, expected {EXPECTED_TENSORS}")
check(set(planned) == set(base_map), "output key set differs from the base key set")
print("pre-write checks passed")

# --------------------------------------------------------------------------
# 6. write
# --------------------------------------------------------------------------
if os.path.isdir(OUT_DIR):
    shutil.rmtree(OUT_DIR)
os.makedirs(OUT_DIR)

weight_map: dict[str, str] = {}
merged_written = 0
for names, fname in zip(shards, shard_names):
    payload: dict[str, torch.Tensor] = {}
    for name in names:
        t = handles[base_map[name]].get_tensor(name)
        if name in deltas:
            check(t.dtype == torch.float32, f"{name}: expected float32 base tensor")
            t = t + deltas[name]               # out-of-place: inputs are read-only
            merged_written += 1
        payload[name] = t.contiguous()
        weight_map[name] = fname
    save_file(payload, os.path.join(OUT_DIR, fname), metadata={"format": "pt"})
    del payload

check(merged_written == EXPECTED_PAIRS,
      f"wrote {merged_written} merged tensors, expected {EXPECTED_PAIRS}")

index = {
    "metadata": {"total_size": sum(sizes.values())},
    "weight_map": {n: weight_map[n] for n in sorted(weight_map)},
}
with open(os.path.join(OUT_DIR, "model.safetensors.index.json"), "w") as fh:
    json.dump(index, fh, indent=2, sort_keys=False)
    fh.write("\n")
print(f"wrote {n_shards} shard file(s) + index to {OUT_DIR}")

# --------------------------------------------------------------------------
# 7. verify what landed on disk
# --------------------------------------------------------------------------
with open(os.path.join(OUT_DIR, "model.safetensors.index.json")) as fh:
    out_index = json.load(fh)
out_map = out_index["weight_map"]
check(len(out_map) == EXPECTED_TENSORS,
      f"index maps {len(out_map)} tensors, expected {EXPECTED_TENSORS}")
check(set(out_map) == set(base_map), "index key set differs from the base key set")
check(not any("lora_" in n for n in out_map), "index contains a 'lora_' tensor name")

seen: set[str] = set()
for fname in sorted(set(out_map.values())):
    path = os.path.join(OUT_DIR, fname)
    check(os.path.isfile(path), f"index references missing shard {fname}")
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        data_bytes = 0
        for name in keys:
            check(out_map[name] == fname,
                  f"{name} is in {fname} but the index says {out_map[name]}")
            check(name not in seen, f"{name} appears in more than one shard")
            seen.add(name)
            t = f.get_tensor(name)
            data_bytes += t.numel() * t.element_size()
            exp_shape, exp_dtype = base_meta[name]
            check(tuple(t.shape) == exp_shape,
                  f"{name}: shape {tuple(t.shape)} != {exp_shape}")
            check(t.dtype == exp_dtype, f"{name}: dtype {t.dtype} != {exp_dtype}")
            ref = handles[base_map[name]].get_tensor(name)
            if name in deltas:
                expect = ref + deltas[name]
                check(torch.equal(t, expect), f"{name}: merged value mismatch")
                num = torch.linalg.norm((t - expect).double())
                den = torch.linalg.norm(expect.double())
                check(den == 0 or (num / den) <= 1e-5, f"{name}: relative error too large")
            else:
                check(torch.equal(t, ref), f"{name}: unchanged tensor is not bit-exact")
        check(data_bytes <= SHARD_BUDGET or len(keys) == 1,
              f"{fname}: {data_bytes} bytes of tensor data exceeds the budget")
        print(f"  ok {fname}: {len(keys):3d} tensor(s), {data_bytes:,} bytes")

check(seen == set(base_map), "shard contents do not cover exactly the base key set")
check(len(seen) == EXPECTED_TENSORS, f"output has {len(seen)} tensors, expected 114")

extra = sorted(p for p in os.listdir(OUT_DIR)
               if p.endswith(".safetensors") and p not in set(out_map.values()))
check(not extra, f"stray safetensors file(s) in the output: {extra}")

probe_t_shape = base_meta[probe][0]
check(probe_t_shape == (2048, 2048), f"{probe} shape changed")

print(f"OK: {EXPECTED_PAIRS} pairs merged (scale={scale:g}), "
      f"{EXPECTED_TENSORS} tensors, {n_shards} shards, no adapter tensors left")
