"""Extract frozen SAM3 last-fusion features from the exact decoded main-camera RGB.

Runs in the existing read-only SAM3 environment, independently of LeRobot's env.
"""

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .provenance import sha256, write_json
from .runtime import guard


def cache_task(teacher, root: Path, destination: Path, identity: dict, batch_size: int):
    preparation = json.loads((root / "preparation.json").read_text())
    assert preparation["status"] == "complete"
    binding_path = root / "teacher-bindings.jsonl"
    rgb_path = root / "main-camera-rgb.npy"
    for path in (binding_path, rgb_path):
        assert sha256(path) == preparation["prepared_hashes"][path.name]
    rows = [json.loads(x) for x in binding_path.read_text().splitlines()]
    pixels = np.load(rgb_path, mmap_mode="r")
    expected = {
        **identity,
        "data_root": str(root),
        "binding_sha256": sha256(binding_path),
        "preparation_sha256": sha256(root / "preparation.json"),
        "frames": len(rows),
        "dtype": "float32",
        "shape": [len(rows), 256, 8, 8],
    }
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / "manifest.json").exists():
        manifest = json.loads((destination / "manifest.json").read_text())
        assert manifest["identity"] == expected and manifest["status"] == "complete"
        assert sha256(destination / "features.npy") == manifest["features_sha256"]
        return manifest
    intent = destination / "identity.json"
    if intent.exists():
        assert json.loads(intent.read_text()) == expected
    else:
        write_json(intent, expected, exclusive=True)
    features_path = destination / "features.npy"
    status_path = destination / "progress.json"
    completed = json.loads(status_path.read_text())["completed_frames"] if status_path.exists() else 0
    features = np.lib.format.open_memmap(
        features_path,
        mode="r+" if features_path.exists() else "w+",
        dtype=np.float32,
        shape=tuple(expected["shape"]),
    )
    started = time.monotonic()
    for start in range(completed, len(rows), batch_size):
        stop = min(start + batch_size, len(rows))
        images, prompts = [], []
        for index in range(start, stop):
            row = rows[index]
            assert row["index"] == index
            image_sha = hashlib.sha256(pixels[index].tobytes()).hexdigest()
            assert image_sha == row["rgb_sha256"]
            assert (
                hashlib.sha256((image_sha + "\n" + row["aff_prompt"]).encode()).hexdigest()
                == row["binding_sha256"]
            )
            images.append(Image.fromarray(pixels[index]))
            prompts.append(row["aff_prompt"])
        result = teacher(images, prompts)
        assert not result.requires_grad and result.shape == (stop - start, 256, 72, 72)
        from openvla.pos_embed import add_positional_encoding  # shipped with --teacher-project

        result = add_positional_encoding(result)  # target = resize(Z_aff + P), as in AffordVLA
        result = torch.nn.functional.interpolate(result, size=(8, 8), mode="bilinear", align_corners=True)
        assert torch.isfinite(result).all() and result.float().std() > 0
        features[start:stop] = result.float().cpu().numpy()
        features.flush()
        write_json(
            status_path,
            {
                "completed_frames": stop,
                "total_frames": len(rows),
                "elapsed_seconds": time.monotonic() - started,
                "job": os.environ.get("SLURM_JOB_ID"),
                "step": os.environ.get("SLURM_STEP_ID"),
                "teacher_frozen": True,
            },
        )
        if start % (batch_size * 20) == 0:
            print(json.dumps({"task": root.name, "cached": stop, "total": len(rows)}), flush=True)
    for start in range(0, len(rows), 128):
        assert np.isfinite(features[start : start + 128]).all()
    del features
    manifest = {
        "status": "complete",
        "identity": expected,
        "features_path": str(features_path),
        "features_sha256": sha256(features_path),
        "teacher_frozen": True,
        "all_frame_prompt_bindings_checked": True,
        "elapsed_seconds": time.monotonic() - started,
    }
    write_json(destination / "manifest.json", manifest, exclusive=True)
    return manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--teacher-project", type=Path, required=True)
    p.add_argument("--sam3-root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--bpe", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    a = p.parse_args()
    assert a.batch_size > 0 and torch.cuda.device_count() == 1
    resource = guard(gpu=True)
    torch.cuda.set_per_process_memory_fraction(  # cap at 120 GiB on large GPUs
        min(1.0, 120 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    )
    torch.set_num_threads(2)
    sys.path.insert(0, str(a.teacher_project / "src"))
    module = importlib.import_module("openvla.teacher")
    assert Path(module.__file__).resolve() == (a.teacher_project / "src/openvla/teacher.py").resolve()
    identity = {
        "checkpoint_sha256": sha256(a.checkpoint),
        "bpe_sha256": sha256(a.bpe),
        "teacher_module_sha256": sha256(module.__file__),
        "sam3_sources": {
            str(x.relative_to(a.sam3_root)): sha256(x) for x in (a.sam3_root / "sam3").rglob("*.py")
        },
        "resolution": 1008,
        "fusion_layer": "last",
        "positional_encoding": 0.1,
        "cache_grid": 8,
        "pooling": "bilinear_align_corners_true",
        "image_geometry": "square_rgb_resize_naive",
        "teacher_weight_dtype": "bfloat16_complex_buffers_preserved",
        "torch": torch.__version__,
    }
    assert identity["checkpoint_sha256"] == "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"
    assert identity["bpe_sha256"] == "924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a"
    a.cache_root.mkdir(parents=True, exist_ok=True)
    write_json(a.cache_root / "teacher-identity.json", identity)
    write_json(a.cache_root / "resource.json", resource)
    teacher = module.AffordTeacher(a.checkpoint, a.bpe, a.sam3_root, device="cuda", resolution=1008)
    assert not teacher.model.training and not any(p.requires_grad for p in teacher.model.parameters())
    reports = []
    for task in json.loads((a.data_root / "preparation.json").read_text())["tasks"]:
        root = Path(task["root"])
        reports.append(cache_task(teacher, root, a.cache_root / root.name, identity, a.batch_size))
    assert all(p.grad is None for p in teacher.model.parameters())
    write_json(
        a.cache_root / "manifest.json",
        {
            "status": "complete",
            "tasks": reports,
            "teacher_frozen": True,
            "total_frames": sum(r["identity"]["frames"] for r in reports),
        },
        exclusive=True,
    )


if __name__ == "__main__":
    main()
