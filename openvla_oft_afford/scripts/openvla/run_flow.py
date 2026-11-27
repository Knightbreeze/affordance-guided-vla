# Lazy imports keep the SAM3 and policy dependency environments separate.
# ruff: noqa: PLC0415
"""Real-weight, single-GPU forward flow without post-training.

Run prepare, teacher and student in order. Teacher and student can use different
Python environments; only one model occupies GPU memory at a time.
"""

import argparse
import json
from pathlib import Path


def prepare(args):
    import zipfile

    import h5py
    import numpy as np

    from openvla.data import digest_file
    from openvla.data import read_image

    args.output.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(args.archive) as archive:
        suffix = f"/data/episode{args.episode}.hdf5"
        name = next(name for name in archive.namelist() if name.endswith(suffix))
        data = archive.read(name)
        instructions_name = name.replace(suffix, f"/instructions/episode{args.episode}.json")
        instructions = json.loads(archive.read(instructions_name))["seen"]
    hdf5_path = args.output / "episode.hdf5"
    hdf5_path.write_bytes(data)
    with h5py.File(hdf5_path, "r") as handle:
        states = np.concatenate(
            [
                handle["joint_action/left_arm"][:],
                handle["joint_action/left_gripper"][:].reshape(-1, 1),
                handle["joint_action/right_arm"][:],
                handle["joint_action/right_gripper"][:].reshape(-1, 1),
            ],
            axis=1,
        )
    statistics = json.loads(args.statistics.read_text())
    stats = statistics[args.dataset_key]
    mask = np.asarray(stats["delta_mask"], dtype=bool)
    rows = []
    for frame in range(len(states) - 1):
        target = states[frame + 1]
        if stats["action_mode"] == "delta":
            target = target - np.where(mask, states[frame], 0)
        rows.append(
            {
                "hdf5": str(hdf5_path.resolve()),
                "image_key": "observation/head_camera/rgb",
                "episode_index": args.episode,
                "frame_index": frame,
                "instruction": args.instruction or instructions[0],
                "aff_prompt": args.aff_prompt,
                "state": states[frame].tolist(),
                "action": target.tolist(),
            }
        )
    (args.output / "manifest.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (args.output / "dataset_statistics.json").write_text(json.dumps(statistics, indent=2) + "\n")
    read_image(rows[0]).save(args.output / "head-camera.png")
    report = {
        "status": "passed",
        "dataset_key": args.dataset_key,
        "episode": args.episode,
        "frames": len(rows),
        "instruction": rows[0]["instruction"],
        "aff_prompt": args.aff_prompt,
        "archive_sha256": digest_file(args.archive),
        "statistics_sha256": digest_file(args.statistics),
        "hdf5_sha256": digest_file(hdf5_path),
        "frame_alignment": "image[t] -> state[t+1]",
    }
    (args.output / "input-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def teacher(args):
    import time

    import numpy as np
    import torch

    from openvla.data import digest_file
    from openvla.data import load_rows
    from openvla.data import read_image
    from openvla.data import sample_key
    from openvla.teacher import AffordTeacher

    torch.set_num_threads(8)
    torch.cuda.reset_peak_memory_stats()
    row = load_rows(args.output / "manifest.jsonl")[0]
    image = read_image(row)
    key = sample_key(image, row["aff_prompt"])
    start = time.perf_counter()
    model = AffordTeacher(args.checkpoint, args.bpe_path, args.sam3_root, "cuda", 1008)
    features = model([image], [row["aff_prompt"]])
    pooled = torch.nn.functional.interpolate(features, size=(16, 16), mode="bilinear", align_corners=True)
    cache = args.output / "teacher"
    cache.mkdir(exist_ok=True)
    np.savez_compressed(cache / f"{key}.npz", features=pooled[0].cpu().numpy(), sample_key=key)
    metadata = {
        "geometry": "resize-naive",
        "feature_dim": 256,
        "cache_grid": 16,
        "resolution": 1008,
        "fusion_layer": "last",
        "real_weights": True,
        "sam3_checkpoint_sha256": digest_file(args.checkpoint),
        "bpe_sha256": digest_file(args.bpe_path),
    }
    (cache / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    torch.cuda.synchronize()
    report = {
        "status": "passed",
        "feature_shape": list(features.shape),
        "pooled_shape": list(pooled.shape),
        "finite_features": bool(torch.isfinite(features).all()),
        "teacher_frozen": True,
        "sample_key": key,
        "load_and_forward_seconds": time.perf_counter() - start,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        **metadata,
    }
    (args.output / "teacher-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


def student(args):
    import time

    import numpy as np
    import torch
    from transformers import AutoProcessor

    from openvla.data import Collator
    from openvla.data import RobotwinDataset
    from openvla.data import stats_for_chunk
    from openvla.data import unnormalize_actions
    from openvla.runtime import DEFAULT_REVISION
    from openvla.runtime import build_student
    from openvla.runtime import load_backbone
    from openvla.train import to_device

    torch.manual_seed(0)
    torch.set_num_threads(8)
    torch.cuda.reset_peak_memory_stats()
    config = {
        "base_model": str(args.base_model),
        "revision": DEFAULT_REVISION,
        "variant": args.variant,
        "action_dim": 14,
        "chunk_size": 1 if args.variant == "openvla" else 30,
        "align_layer": 16,
        "align_coeff": 0.1,
        "head_width": 1024,
        "load_in_4bit": True,
    }
    start = time.perf_counter()
    print(
        json.dumps({"phase": "loading_real_openvla", "variant": args.variant}),
        flush=True,
    )
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True, local_files_only=True)
    statistics = json.loads((args.output / "dataset_statistics.json").read_text())
    dataset_key = json.loads((args.output / "input-report.json").read_text())["dataset_key"]
    dataset = RobotwinDataset(
        args.output / "manifest.jsonl",
        processor,
        statistics[dataset_key],
        args.variant,
        config["chunk_size"],
        args.output / "teacher",
    )
    backbone = load_backbone(config, "cuda:0", train=False)
    model = build_student(backbone, config, "cuda:0").eval().requires_grad_(requires_grad=False)
    batch = to_device(Collator(processor.tokenizer)([dataset[0]]), "cuda:0")
    captured = {}

    def capture(module, inputs):
        captured["vision_features"] = inputs[0].detach().float().cpu().numpy()

    hook = model.align_projector.register_forward_pre_hook(capture)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(batch)
    hook.remove()
    losses = {key: float(result[key]) for key in ("loss", "action_loss", "align_loss")}
    if not all(np.isfinite(list(losses.values()))):
        raise ValueError("Non-finite full-flow losses")
    # Use the same prefix at generation time; no ground-truth action tokens are present.
    generation = {
        "input_ids": batch["input_ids"][:, : int(batch["action_start"][0])],
        "attention_mask": batch["attention_mask"][:, : int(batch["action_start"][0])],
        "pixel_values": batch["pixel_values"],
        "action_start": batch["action_start"],
    }
    if args.variant == "oft":
        generation = batch
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        normalized = model.predict_normalized(generation, force_action_length=True)[0]
    stats = stats_for_chunk(statistics[dataset_key], config["chunk_size"])
    actions = unnormalize_actions(normalized, stats["action"])
    if stats["action_mode"] == "delta":
        actions += np.where(stats["delta_mask"], np.asarray(dataset.rows[0]["state"]), 0)[None]
    if actions.shape != (config["chunk_size"], 14) or not np.isfinite(actions).all():
        raise ValueError("Invalid full-flow action output")
    destination = args.output / args.variant
    destination.mkdir(exist_ok=True)
    np.savez_compressed(
        destination / "features-and-actions.npz",
        **captured,
        normalized_actions=normalized,
        actions=actions,
    )
    (destination / "actions.json").write_text(json.dumps({"actions": actions.tolist()}, indent=2) + "\n")
    torch.cuda.synchronize()
    report = {
        "status": "passed",
        "variant": args.variant,
        "config": config,
        "losses": losses,
        "vision_feature_shape": list(captured["vision_features"].shape),
        "teacher_feature_shape": list(batch["teacher_features"].shape),
        "action_shape": list(actions.shape),
        "finite_actions": True,
        "real_pretrained_backbone": True,
        "post_training_steps": 0,
        "alignment_projector_initialized_for_flow": True,
        "oft_action_head_initialized_for_flow": args.variant == "oft",
        "force_action_length_for_unadapted_backbone": args.variant == "openvla",
        "valid_supervised_action_steps": int(batch["action_valid"].sum()),
        "load_and_forward_seconds": time.perf_counter() - start,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "gpu": torch.cuda.get_device_name(),
        "versions": {
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "bitsandbytes": __import__("bitsandbytes").__version__,
        },
        "limitations": [
            "Forward flow only; alignment projector and OFT action head have not been trained.",
            "Fourteen-dimensional original action generation uses a fixed-length continuation for interface validation.",
            "Actions are saved for inspection and are not executed in the robot environment.",
        ],
    }
    (destination / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    reports = [args.output / variant / "report.json" for variant in ("openvla", "oft")]
    if all(path.is_file() for path in reports):
        combined = {
            "status": "passed",
            "teacher": json.loads((args.output / "teacher-report.json").read_text()),
            "students": [json.loads(path.read_text()) for path in reports],
            "post_training_steps": 0,
        }
        (args.output / "full-flow-report.json").write_text(json.dumps(combined, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--statistics", type=Path, required=True)
    p.add_argument("--dataset-key", default="beat_block_hammer")
    p.add_argument("--episode", type=int, default=0)
    p.add_argument("--instruction")
    p.add_argument("--aff-prompt", default="hammer handle")
    p.add_argument("--output", type=Path, required=True)
    t = commands.add_parser("teacher")
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--checkpoint", type=Path, required=True)
    t.add_argument("--bpe-path", type=Path, required=True)
    t.add_argument("--sam3-root", type=Path, required=True)
    s = commands.add_parser("student")
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--base-model", type=Path, required=True)
    s.add_argument("--variant", choices=("openvla", "oft"), required=True)
    args = parser.parse_args()
    {"prepare": prepare, "teacher": teacher, "student": student}[args.phase](args)


if __name__ == "__main__":
    main()
