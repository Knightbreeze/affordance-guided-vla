# Lazy imports keep the SAM3 and policy dependency environments separate.
# ruff: noqa: PLC0415
"""Offline SAM3 affordance features, using the existing AffordVLA teacher."""

import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

from .data import digest_file
from .data import load_rows
from .data import read_image
from .data import sample_key
from .pos_embed import add_positional_encoding


class AffordTeacher:
    def __init__(self, checkpoint, bpe_path, sam3_root, device="cuda", resolution=1008):
        sys.path.insert(0, str(Path(sam3_root).resolve()))
        from sam3.model.sam3_image_processor_aff_memory import Sam3AffProcessor
        from sam3.model_builder import build_sam3_image_model

        if resolution < 14 or resolution % 14:
            raise ValueError("SAM3 resolution must be a positive multiple of 14")
        self.device = torch.device(device)
        self.model = build_sam3_image_model(
            checkpoint_path=str(checkpoint),
            bpe_path=str(bpe_path),
            device=device,
            eval_mode=True,
            mode="affordance",
        )
        self.model.to(self.device).eval().requires_grad_(requires_grad=False)
        if self.device.type == "cuda":
            # Keep complex rotary-position buffers intact.
            self.model.bfloat16()
        self.processor = Sam3AffProcessor(self.model, resolution=resolution, device=device)

    @torch.no_grad()
    def __call__(self, images, prompts):
        if len(images) != len(prompts) or not images or any(not p.strip() for p in prompts):
            raise ValueError("Teacher images and region prompts must form a non-empty matching batch")
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            state = self.processor.set_image_batch(images)
            output = self.processor.set_text_prompt_batch(prompts, state)
        hidden = output["encoder_hidden_states"]  # [S,B,256], final SAM3 fusion layer
        side = math.isqrt(hidden.shape[0])
        if hidden.ndim != 3 or side * side != hidden.shape[0] or hidden.shape[1] != len(images):
            raise ValueError("Expected one square teacher feature grid per image")
        features = hidden.permute(1, 2, 0).reshape(len(images), hidden.shape[-1], side, side).float().clone()
        if features.shape[1] != 256 or not torch.isfinite(features).all():
            raise ValueError("Invalid SAM3 fusion features")
        return features


def cache_teacher(
    manifests,
    cache_dir,
    checkpoint,
    bpe_path,
    sam3_root,
    device="cuda",
    resolution=1008,
    cache_grid=16,
    batch_size=1,
):
    if cache_grid < 1 or batch_size < 1:
        raise ValueError("cache_grid and batch_size must be positive")
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema_version": 1,
        "geometry": "resize-naive",
        "feature_dim": 256,
        "resolution": resolution,
        "cache_grid": cache_grid,
        "fusion_layer": "last",
        "positional_encoding": 0.1,
        "sam3_checkpoint_sha256": digest_file(checkpoint),
        "bpe_sha256": digest_file(bpe_path),
        "pooling": "bilinear_align_corners_true",
    }
    metadata_path = cache_dir / "metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text()) != metadata:
        raise ValueError("Cache belongs to different teacher weights or preprocessing; use a new directory")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    teacher = AffordTeacher(checkpoint, bpe_path, sam3_root, device, resolution)
    rows = [row for manifest in manifests for row in load_rows(manifest)]
    for start in range(0, len(rows), batch_size):
        pending = []
        for row in rows[start : start + batch_size]:
            image = read_image(row)
            key = sample_key(image, row["aff_prompt"])
            path = cache_dir / f"{key}.npz"
            if path.is_file():
                with np.load(path, allow_pickle=False) as entry:
                    if (
                        str(entry["sample_key"]) != key
                        or entry["features"].shape != (256, cache_grid, cache_grid)
                        or not np.isfinite(entry["features"]).all()
                    ):
                        raise ValueError(f"Invalid cached teacher features: {path}")
                continue
            pending.append((image, row["aff_prompt"], key, path))
        if pending:
            features = teacher([p[0] for p in pending], [p[1] for p in pending])
            features = add_positional_encoding(features)  # target = resize(Z_aff + P), as in AffordVLA
            features = torch.nn.functional.interpolate(
                features,
                size=(cache_grid, cache_grid),
                mode="bilinear",
                align_corners=True,
            )
            for feature, (_, _, key, path) in zip(features, pending, strict=True):
                temporary = path.with_suffix(".tmp")
                with temporary.open("wb") as stream:
                    np.savez_compressed(
                        stream,
                        features=feature.cpu().numpy().astype(np.float32),
                        sample_key=key,
                    )
                temporary.replace(path)
        print(
            json.dumps(
                {
                    "cached_frames": min(start + batch_size, len(rows)),
                    "total_frames": len(rows),
                }
            ),
            flush=True,
        )
    return metadata
