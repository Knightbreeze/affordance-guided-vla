"""RoboTwin trajectories, stage prompts, action normalization and collation."""

import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import h5py
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

ROBOTWIN_CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
RAW_CAMERAS = dict(zip(ROBOTWIN_CAMERAS, ("head_camera", "left_camera", "right_camera")))


def camera_keys_checked(camera_keys=None):
    keys = tuple(camera_keys or ("cam_high",))
    if keys not in (("cam_high",), ROBOTWIN_CAMERAS):
        raise ValueError("Camera order must be cam_high, optionally followed by cam_left_wrist cam_right_wrist")
    return keys


def digest_file(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def read_image(row, camera="cam_high"):
    """Read one raw RGB frame; Pillow decodes encoded RoboTwin bytes to RGB."""
    key = row.get("image_keys", {}).get(camera)
    if key is None:
        if camera != "cam_high":
            raise ValueError(f"Manifest is missing required camera {camera}")
        key = row["image_key"]
    # Training datasets are immutable; disabling read locks permits shared HPC filesystems.
    with h5py.File(row["hdf5"], "r", locking=False) as handle:
        frame = handle[key][row["frame_index"]]
    if isinstance(frame, bytes | np.bytes_) or np.asarray(frame).ndim == 1:
        return Image.open(io.BytesIO(bytes(frame))).convert("RGB")
    array = np.asarray(frame)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError("Image must contain uint8 HWC RGB or encoded image bytes")
    return Image.fromarray(array, "RGB")


def sample_key(image, prompt):
    sha = hashlib.sha256()
    sha.update(json.dumps({"size": image.size, "prompt": prompt}, sort_keys=True).encode())
    sha.update(image.convert("RGB").tobytes())
    return sha.hexdigest()


def load_rows(manifest):
    path = Path(manifest).resolve()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("Empty data manifest")
    for row in rows:
        row["hdf5"] = str((path.parent / row["hdf5"]).resolve())
        if not row["instruction"].strip() or not row["aff_prompt"].strip():
            raise ValueError("Each frame needs an instruction and an affordance region prompt")
    return rows


def load_stage_prompts(path):
    prompts = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        for stage in item["aff_prompts"]:
            if stage["start_index"] < 0 or stage["end_index"] < stage["start_index"]:
                raise ValueError("Invalid affordance stage range")
            for frame in range(stage["start_index"], stage["end_index"] + 1):
                key = (int(item["episode_index"]), frame)
                if key in prompts:
                    raise ValueError(f"Overlapping stage prompts: {key}")
                prompts[key] = stage["aff_prompt"]
    return prompts


def prepare_robotwin(
    source,
    output,
    dataset_key,
    prompts_path=None,
    aff_prompt=None,
    val_fraction=0.2,
    seed=0,
    max_episodes=None,
    action_mode="delta",
    chunk_sizes=(1, 30),
    camera_keys=None,
):
    """Export images without changing their colors; retain per-episode temporal indices."""
    if not 0 <= val_fraction < 1 or action_mode not in ("delta", "absolute"):
        raise ValueError("Use 0 <= val_fraction < 1 and delta/absolute actions")
    camera_keys = camera_keys_checked(camera_keys)
    if (prompts_path is None) == (aff_prompt is None):
        raise ValueError("Provide exactly one stage prompt file or explicit constant region prompt")
    if not chunk_sizes or any(size < 1 for size in chunk_sizes):
        raise ValueError("Statistics chunk sizes must be positive")
    source, output = Path(source).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    provenance = {
        "source": str(source),
        "seed": seed,
        "action_mode": action_mode,
        "prompt_source": str(prompts_path) if prompts_path else "explicit_constant",
        "constant_prompt": aff_prompt,
        "camera_keys": list(camera_keys),
        "teacher_camera": "cam_high",
    }
    if prompts_path:
        provenance["prompt_sha256"] = digest_file(prompts_path)
    if source.is_file() and zipfile.is_zipfile(source):
        provenance["source_sha256"] = digest_file(source)
        root = output / "raw"
        with zipfile.ZipFile(source) as archive:
            for item in archive.infolist():
                relative = Path(item.filename)
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Unsafe archive member")
                if relative.suffix in (".hdf5", ".h5", ".json") and (
                    "data" in relative.parts or "instructions" in relative.parts
                ):
                    archive.extract(item, root)
    else:
        root = source
    files = sorted(
        root.rglob("episode*.hdf5"),
        key=lambda p: int(re.search(r"episode_?(\d+)", p.stem)[1]),
    )
    if max_episodes is not None:
        files = files[:max_episodes]
    if len(files) < (2 if val_fraction else 1):
        raise ValueError("Need episodes for training and, when requested, a separate validation trajectory")
    stage_prompts = load_stage_prompts(prompts_path) if prompts_path else None
    val_count = max(1, min(len(files) - 1, round(len(files) * val_fraction))) if val_fraction else 0
    val_indices = set(np.random.default_rng(seed).permutation(len(files))[:val_count].tolist())
    splits = {"train": [], "val": []}
    targets = {size: [] for size in set(chunk_sizes) | {1}}
    episode_proofs = []
    delta_mask = np.array([True] * 6 + [False] + [True] * 6 + [False])
    for index, path in enumerate(files):
        episode = int(re.search(r"episode_?(\d+)", path.stem)[1])
        instructions_path = path.parent.parent / "instructions" / f"episode{episode}.json"
        if not instructions_path.is_file():
            instructions_path = path.parent / "instructions.json"
        instructions = json.loads(instructions_path.read_text())
        language = instructions.get("seen", instructions.get("instructions"))
        if not language or not all(isinstance(s, str) and s.strip() for s in language):
            raise ValueError(f"Missing seen instructions: {instructions_path}")
        with h5py.File(path, "r", locking=False) as handle:
            if "joint_action" in handle:
                states = np.concatenate(
                    [
                        handle["joint_action/left_arm"][:],
                        handle["joint_action/left_gripper"][:].reshape(-1, 1),
                        handle["joint_action/right_arm"][:],
                        handle["joint_action/right_gripper"][:].reshape(-1, 1),
                    ],
                    axis=1,
                )
                actions, states = states[1:], states[:-1]
                image_key = "observation/head_camera/rgb"
                image_keys = {key: f"observation/{RAW_CAMERAS[key]}/rgb" for key in camera_keys}
            else:
                states, actions = handle["observations/qpos"][:], handle["action"][:]
                image_key = "observations/images/cam_high"
                image_keys = {key: f"observations/images/{key}" for key in camera_keys}
            if states.shape != actions.shape or actions.ndim != 2 or actions.shape[1] != 14:
                raise ValueError(f"Expected matching [T,14] states/actions: {path}")
            if not np.isfinite(states).all() or not np.isfinite(actions).all():
                raise ValueError(f"Non-finite joint data: {path}")
            if len(states) < 1 or any(key not in handle or len(handle[key]) < len(states) for key in image_keys.values()):
                raise ValueError(f"Image/action length mismatch: {path}")
        split = "val" if index in val_indices else "train"
        if split == "train":
            for size, horizon_targets in targets.items():
                for offset in range(min(size, len(states))):
                    reference = states[: len(states) - offset]
                    future = actions[offset:]
                    values = future - np.where(delta_mask, reference, 0) if action_mode == "delta" else future
                    horizon_targets.append(values)
        episode_proofs.append({"episode": episode, "split": split, "sha256": digest_file(path)})
        for frame in range(len(states)):
            prompt = stage_prompts[(episode, frame)] if stage_prompts is not None else aff_prompt
            target = (
                actions[frame] - np.where(delta_mask, states[frame], 0) if action_mode == "delta" else actions[frame]
            )
            row = {
                "hdf5": str(path),
                "image_key": image_key,
                "image_keys": image_keys,
                "episode_index": episode,
                "frame_index": frame,
                "instruction": language[frame % len(language)],
                "aff_prompt": prompt,
                "state": states[frame].tolist(),
                "action": target.tolist(),
            }
            splits[split].append(row)
    chunk_statistics = {}
    for size, values in targets.items():
        low, high = np.quantile(np.concatenate(values), [0.01, 0.99], axis=0)
        chunk_statistics[str(size)] = {
            "q01": low.tolist(),
            "q99": high.tolist(),
            "mask": ((high - low) > 1e-8).tolist(),
        }
    stats = {
        dataset_key: {
            "action": chunk_statistics["1"],
            "chunk_statistics": chunk_statistics,
            "action_mode": action_mode,
            "delta_mask": delta_mask.tolist(),
        }
    }
    (output / "dataset_statistics.json").write_text(json.dumps(stats, indent=2) + "\n")
    for split, rows in splits.items():
        (output / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    provenance.update(
        episodes=episode_proofs,
        frames={k: len(v) for k, v in splits.items()},
        action_order="left_arm[6],left_gripper,right_arm[6],right_gripper",
        alignment="image[t],state[t] -> joints[t+1]",
        dataset_key=dataset_key,
    )
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def stats_for_chunk(stats, chunk_size):
    result = dict(stats)
    if "chunk_statistics" in stats:
        if str(chunk_size) not in stats["chunk_statistics"]:
            raise ValueError(f"Missing statistics for chunk_size={chunk_size}; prepare data with --chunk-sizes")
        result["action"] = stats["chunk_statistics"][str(chunk_size)]
    elif chunk_size != 1:
        raise ValueError("Action chunks need statistics computed using the same shared-state horizon")
    return result


def normalize_actions(actions, stats):
    values = np.asarray(actions, dtype=np.float32)
    low, high, mask = (np.asarray(stats[k]) for k in ("q01", "q99", "mask"))
    if values.shape[-1] != len(low) or not np.isfinite(values).all():
        raise ValueError("Invalid action dimensions/values")
    # Constant dimensions are encoded as zero and restored to their training value.
    return np.where(mask, np.clip(2 * (values - low) / np.maximum(high - low, 1e-8) - 1, -1, 1), 0).astype(np.float32)


def unnormalize_actions(actions, stats):
    low, high, mask = (np.asarray(stats[k]) for k in ("q01", "q99", "mask"))
    # Official OFT continuous heads can predict beyond the training bounds.
    # Do not silently saturate their outputs; discrete OpenVLA stays in [-1, 1].
    return np.where(mask, (np.asarray(actions) + 1) * (high - low) / 2 + low, low).astype(np.float32)


def action_prompt(instruction):
    return f"In: What action should the robot take to {instruction.lower().replace('<image>', '').strip()}?\nOut:"


def prompt_ids(tokenizer, instruction):
    ids = list(tokenizer(action_prompt(instruction), add_special_tokens=True).input_ids)
    # OpenVLA's inference appends the Llama whitespace token after Out:.
    if ids[-1] != 29871:
        ids.append(29871)
    return ids


class RobotwinDataset(Dataset):
    def __init__(
        self,
        manifest,
        processor,
        stats,
        variant="openvla",
        chunk_size=1,
        teacher_cache=None,
        camera_keys=None,
    ):
        if variant not in ("openvla", "oft") or chunk_size < 1 or (variant == "openvla" and chunk_size != 1):
            raise ValueError("Original OpenVLA predicts one action; OFT supports positive chunk sizes")
        if processor.image_processor.image_resize_strategy != "resize-naive":
            raise ValueError("Teacher alignment currently requires OpenVLA resize-naive geometry")
        self.rows = load_rows(manifest)
        self.camera_keys = camera_keys_checked(camera_keys)
        if variant != "oft" and len(self.camera_keys) > 1:
            raise ValueError("Multiple camera inputs require OFT")
        if len(self.camera_keys) > 1 and any(
            any(key not in row.get("image_keys", {}) for key in self.camera_keys) for row in self.rows
        ):
            raise ValueError("Manifest is missing required cameras")
        self.processor, self.stats, self.variant, self.chunk_size = (
            processor,
            stats_for_chunk(stats, chunk_size),
            variant,
            chunk_size,
        )
        self.by_frame = {(r["hdf5"], r["frame_index"]): r for r in self.rows}
        if len(self.by_frame) != len(self.rows):
            raise ValueError("Duplicate trajectory frame")
        self.teacher_cache = Path(teacher_cache) if teacher_cache else None
        self.cache_metadata = None
        if self.teacher_cache:
            self.cache_metadata = json.loads((self.teacher_cache / "metadata.json").read_text())
            if self.cache_metadata["geometry"] != "resize-naive" or self.cache_metadata["feature_dim"] != 256:
                raise ValueError("Incompatible teacher cache")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = read_image(row)
        images = [image] + [read_image(row, key) for key in self.camera_keys[1:]]
        pixels = [self.processor.image_processor(view, return_tensors="pt")["pixel_values"][0] for view in images]
        chunk, valid = [], []
        last = row
        for offset in range(self.chunk_size):
            candidate = self.by_frame.get((row["hdf5"], row["frame_index"] + offset))
            valid.append(candidate is not None)
            if candidate is not None:
                last = candidate
            # OpenPI chunk deltas use the current observation as their shared reference.
            action = np.asarray(last["action"], dtype=np.float32)
            if self.stats["action_mode"] == "delta":
                mask = np.asarray(self.stats["delta_mask"], dtype=bool)
                action = action + np.where(mask, np.asarray(last["state"]) - row["state"], 0)
            chunk.append(action)
        actions = normalize_actions(np.stack(chunk), self.stats["action"])
        prefix = prompt_ids(self.processor.tokenizer, row["instruction"])
        action_count = self.chunk_size * actions.shape[-1]
        if self.variant == "openvla":
            bins = np.linspace(-1, 1, 256)
            action_ids = (self.processor.tokenizer.vocab_size - np.digitize(actions.reshape(-1), bins)).tolist()
        else:
            # OFT action input embeddings are zeroed in the model, independent of these placeholder IDs.
            action_ids = [self.processor.tokenizer.vocab_size - 1] * action_count
        ids = prefix + action_ids + [self.processor.tokenizer.eos_token_id]
        labels = [-100] * len(prefix) + action_ids + [self.processor.tokenizer.eos_token_id]
        item = {
            "input_ids": torch.tensor(ids),
            "labels": torch.tensor(labels),
            "pixel_values": pixels[0] if len(pixels) == 1 else torch.stack(pixels),
            "actions": torch.from_numpy(actions),
            "action_valid": torch.tensor(valid),
            "action_start": len(prefix),
            "image": image,
            "aff_prompt": row["aff_prompt"],
        }
        if self.teacher_cache:
            key = sample_key(image, row["aff_prompt"])
            with np.load(self.teacher_cache / f"{key}.npz", allow_pickle=False) as cached:
                if str(cached["sample_key"]) != key:
                    raise ValueError("Teacher cache sample mismatch")
                item["teacher_features"] = torch.from_numpy(cached["features"].astype(np.float32))
        return item


class Collator:
    def __init__(self, tokenizer, max_length=2048):
        self.tokenizer, self.max_length = tokenizer, max_length

    def __call__(self, items):
        length = max(len(item["input_ids"]) for item in items)
        if length > self.max_length:
            raise ValueError("Sequence too long; do not truncate action supervision")
        ids = torch.full((len(items), length), self.tokenizer.pad_token_id, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        attention = torch.zeros_like(ids, dtype=torch.bool)
        for i, item in enumerate(items):
            n = len(item["input_ids"])
            ids[i, :n], labels[i, :n], attention[i, :n] = (
                item["input_ids"],
                item["labels"],
                True,
            )
        batch = {
            "input_ids": ids,
            "labels": labels,
            "attention_mask": attention,
            "action_start": torch.tensor([i["action_start"] for i in items]),
            "images": [i["image"] for i in items],
            "aff_prompts": [i["aff_prompt"] for i in items],
        }
        for key in ("pixel_values", "actions", "action_valid", "teacher_features"):
            if key in items[0]:
                batch[key] = torch.stack([item[key] for item in items])
        return batch
