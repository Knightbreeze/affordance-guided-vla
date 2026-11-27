"""Inspect a safetensors header without loading weights or importing GPU libraries."""

import argparse
import hashlib
import json
import struct
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    path = args.checkpoint / "model.safetensors"
    with path.open("rb") as source:
        size = struct.unpack("<Q", source.read(8))[0]
        assert 0 < size < 20_000_000
        header = json.loads(source.read(size))
    keys = {name: info for name, info in header.items() if name != "__metadata__"}
    prefix = "model.vlm_with_expert.vlm.model.text_model.layers."
    layers = sorted({int(name[len(prefix) :].split(".")[0]) for name in keys if name.startswith(prefix)})
    assert layers == list(range(16))
    targets = []
    for layer in range(10):  # LoRA targets: VLM layers 0..9
        for projection in ["q", "k", "v", "o"]:
            name = f"{prefix}{layer}.self_attn.{projection}_proj.weight"
            assert name in keys
            targets.append({"key": name, **keys[name]})
    capture_input_norm = f"{prefix}10.input_layernorm.weight"  # input of the layer after the aligned one
    assert capture_input_norm in keys
    result = {
        "kind": "static_checkpoint_header_inspection_not_runtime_load",
        "checkpoint_file": str(path),
        "tensor_count": len(keys),
        "retained_vlm_layers": layers,
        "verified_lora_weight_targets": targets,
        "alignment_capture_next_norm_key": capture_input_norm,
        "alignment_student_dimension": keys[capture_input_norm]["shape"][0],
        "dtype_counts": {
            dtype: sum(x["dtype"] == dtype for x in keys.values())
            for dtype in sorted({x["dtype"] for x in keys.values()})
        },
        "header_sha256": hashlib.sha256(json.dumps(header, sort_keys=True).encode()).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "verified_lora_weight_targets"}, indent=2))


if __name__ == "__main__":
    main()
