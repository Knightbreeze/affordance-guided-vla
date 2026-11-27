"""Versioned v2.1 → v3 preparation using pinned upstream conversion functions.

Videos are copied byte-for-byte into one v3 file per episode. This preserves
RGB values, episode boundaries and timestamps without re-encoding or concatenation.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.io_utils import load_stats, write_stats
from lerobot.datasets.utils import DEFAULT_VIDEO_PATH
from lerobot.scripts.convert_dataset_v21_to_v30 import (
    convert_data,
    convert_episodes_metadata,
    convert_info,
    convert_tasks,
    validate_local_dataset_version,
)
from torchcodec.decoders import VideoDecoder

from .provenance import sha256, write_json

CAMERAS = ("rgb_global", "rgb_left", "rgb_right")
TASKS = (
    "beat_block_hammer",
    "place_bread_basket",
    "place_bread_skillet",
    "place_can_basket",
    "place_cans_plasticbox",
)


def expand_prompts(rows: list[dict], lengths: list[int]) -> list[list[str]]:
    if sorted(r["episode_index"] for r in rows) != list(range(len(lengths))):
        raise ValueError("Prompt episodes must cover the dataset exactly once")
    expanded = []
    for row in sorted(rows, key=lambda x: x["episode_index"]):
        result = [None] * lengths[row["episode_index"]]
        for stage in row["aff_prompts"]:
            start, end, prompt = stage["start_index"], stage["end_index"], stage["aff_prompt"]
            if not 0 <= start <= end < len(result) or not prompt.strip():
                raise ValueError("Invalid inclusive stage range or empty prompt")
            for i in range(start, end + 1):
                if result[i] is not None:
                    raise ValueError("Overlapping stage prompts")
                result[i] = prompt
        if any(x is None for x in result):
            raise ValueError("Uncovered teacher frame")
        expanded.append(result)
    return expanded


def prepare_task(source: Path, destination: Path) -> dict:
    complete = destination / "preparation.json"
    if complete.exists():
        report = json.loads(complete.read_text())
        if report["source_root"] != str(source):
            raise ValueError("Prepared dataset belongs to different input")
        for rel, digest in report["prepared_hashes"].items():
            if sha256(destination / rel) != digest:
                raise ValueError(f"Prepared artifact changed: {rel}")
        return report
    destination.mkdir(parents=True, exist_ok=False)
    validate_local_dataset_version(source)
    info = json.loads((source / "meta/info.json").read_text())
    assert info["total_episodes"] == 50 and info["fps"] == 15
    episodes = [json.loads(s) for s in (source / "meta/episodes.jsonl").read_text().splitlines()]
    episodes.sort(key=lambda x: x["episode_index"])
    lengths = [x["length"] for x in episodes]
    assert sum(lengths) == info["total_frames"]
    prompts_path = source / "meta/aff_prompts.jsonl"
    prompts = expand_prompts([json.loads(s) for s in prompts_path.read_text().splitlines()], lengths)
    original_files = [p for d in ("meta", "data", "videos") for p in (source / d).rglob("*") if p.is_file()]
    source_hashes = {str(p.relative_to(source)): sha256(p) for p in original_files}
    write_json(destination / "source-manifest.json", source_hashes, exclusive=True)
    convert_info(source, destination, 100, 500)
    convert_tasks(source, destination)
    data_meta = convert_data(source, destination, 100)
    video_meta = []
    tables, frame_rows = [], []
    rgb_path = destination / "main-camera-rgb.npy"
    rgb = np.lib.format.open_memmap(rgb_path, mode="w+", dtype=np.uint8, shape=(sum(lengths), 224, 224, 3))
    offset = 0
    for ep, length in enumerate(lengths):
        table = pd.read_parquet(source / f"data/chunk-000/episode_{ep:06d}.parquet")
        assert len(table) == length
        assert np.array_equal(table.frame_index.to_numpy(), np.arange(length))
        assert np.array_equal(table["index"].to_numpy(), np.arange(offset, offset + length))
        assert (table.episode_index == ep).all()
        assert np.allclose(table.timestamp.to_numpy(), np.arange(length) / 15, atol=1e-5)
        for key in ("action", "observation.state"):
            a = np.stack(table[key])
            assert a.shape == (length, 14) and np.isfinite(a).all()
        tables.append(table)
        entry = {"episode_index": ep}
        for camera in CAMERAS:
            old = source / f"videos/chunk-000/{camera}/episode_{ep:06d}.mp4"
            new = destination / DEFAULT_VIDEO_PATH.format(video_key=camera, chunk_index=0, file_index=ep)
            new.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(old, new)
            assert sha256(new) == source_hashes[str(old.relative_to(source))]
            decoder = VideoDecoder(str(new), num_ffmpeg_threads=1)
            assert len(decoder) == length and abs(decoder.metadata.average_fps - 15) < 1e-4
            entry.update(
                {
                    f"videos/{camera}/chunk_index": 0,
                    f"videos/{camera}/file_index": ep,
                    f"videos/{camera}/from_timestamp": 0.0,
                    f"videos/{camera}/to_timestamp": length / 15,
                }
            )
            if camera == "rgb_global":
                for start in range(0, length, 32):
                    frames = decoder.get_frames_at(list(range(start, min(start + 32, length))))
                    pixels = frames.data.permute(0, 2, 3, 1).numpy()
                    assert pixels.dtype == np.uint8 and pixels.shape[1:] == (224, 224, 3)
                    rgb[offset + start : offset + start + len(pixels)] = pixels
            del decoder
        for frame in range(length):
            image_sha = hashlib.sha256(rgb[offset + frame].tobytes()).hexdigest()
            prompt = prompts[ep][frame]
            binding = hashlib.sha256((image_sha + "\n" + prompt).encode()).hexdigest()
            frame_rows.append(
                {
                    "index": offset + frame,
                    "episode_index": ep,
                    "frame_index": frame,
                    "rgb_sha256": image_sha,
                    "aff_prompt": prompt,
                    "binding_sha256": binding,
                }
            )
        video_meta.append(entry)
        offset += length
    rgb.flush()
    del rgb
    convert_episodes_metadata(source, destination, data_meta, video_meta)
    original = pd.concat(tables, ignore_index=True)
    converted = pd.concat(
        [pd.read_parquet(p) for p in sorted((destination / "data").glob("*/*.parquet"))], ignore_index=True
    )
    assert original.columns.tolist() == converted.columns.tolist()
    for column in original.columns:
        assert np.array_equal(np.stack(original[column]), np.stack(converted[column])), column
    # Statistics are recomputed from the exact selected training frames, not the base checkpoint.
    stats = load_stats(destination)
    for key in ("action", "observation.state"):
        values = np.stack(original[key]).astype(np.float64)
        stats[key] = {
            "min": values.min(0),
            "max": values.max(0),
            "mean": values.mean(0),
            "std": values.std(0),
            "count": np.array([len(values)]),
        }
    write_stats(stats, destination)
    write_json(
        destination / "split.json",
        {
            "train_episodes": list(range(50)),
            "validation_episodes": [],
            "policy": "all_original_50_clean_demonstrations; no independent validation claim",
        },
        exclusive=True,
    )
    with (destination / "teacher-bindings.jsonl").open("x") as stream:
        for row in frame_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    shutil.copyfile(prompts_path, destination / "meta/aff_prompts.jsonl")
    dataset = LeRobotDataset(
        "local/" + destination.name,
        root=destination,
        episodes=list(range(50)),
        delta_timestamps={"action": [i / 15 for i in range(50)]},
        video_backend="torchcodec",
    )
    rgb = np.load(rgb_path, mmap_mode="r")
    probes = []
    for meta in data_meta:
        for index in (meta["dataset_from_index"], meta["dataset_to_index"] - 1):
            item = dataset[index]
            expected = original.iloc[index]
            end = meta["dataset_to_index"]
            ids = np.minimum(np.arange(index, index + 50), end - 1)
            assert torch.equal(item["action"], torch.from_numpy(np.stack(original.iloc[ids]["action"])))
            assert torch.equal(item["action_is_pad"], torch.tensor(np.arange(index, index + 50) >= end))
            assert torch.equal(item["observation.state"], torch.from_numpy(expected["observation.state"]))
            decoded = item["rgb_global"].mul(255).round().to(torch.uint8).permute(1, 2, 0).numpy()
            assert np.array_equal(decoded, rgb[index])
            assert all(item[k].shape == (3, 224, 224) and torch.isfinite(item[k]).all() for k in CAMERAS)
            probes.append(index)
    for rel, digest in source_hashes.items():
        assert sha256(source / rel) == digest, f"Original changed: {rel}"
    prepared = {str(p.relative_to(destination)): sha256(p) for p in destination.rglob("*") if p.is_file()}
    report = {
        "status": "complete",
        "source_root": str(source),
        "root": str(destination),
        "episodes": 50,
        "frames": len(original),
        "fps": 15,
        "chunk_size": 50,
        "video_copies": 150,
        "video_reencoded": False,
        "original_unchanged": True,
        "parquet_all_columns_exact": True,
        "official_loader_boundary_probes": probes,
        "camera_order": list(CAMERAS),
        "teacher_bindings": len(frame_rows),
        "teacher_binding_protocol": "decoded RGB SHA256 plus exact stage prompt; no augmentation",
        "prepared_hashes": prepared,
    }
    write_json(complete, report, exclusive=True)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    reports = []
    for task in TASKS:
        report = prepare_task(args.source_root / f"{task}-aloha-agilex_clean_50", args.output_root / task)
        reports.append(report)
        print(json.dumps({"task": task, "frames": report["frames"], "status": "complete"}), flush=True)
    write_json(
        args.output_root / "preparation.json", {"status": "complete", "tasks": reports}, exclusive=True
    )


if __name__ == "__main__":
    main()
