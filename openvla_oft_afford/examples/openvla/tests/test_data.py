import io
import json
from types import SimpleNamespace

import h5py
import numpy as np
from PIL import Image
import pytest
import torch

from openvla.data import Collator
from openvla.data import RobotwinDataset
from openvla.data import normalize_actions
from openvla.data import prepare_robotwin
from openvla.data import read_image
from openvla.data import sample_key
from openvla.data import unnormalize_actions


class Tokenizer:
    vocab_size, pad_token_id, eos_token_id = 32000, 0, 2

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=[1, 5, 29871])


class ImageProcessor:
    image_resize_strategy = "resize-naive"

    def __call__(self, image, **kwargs):
        return {"pixel_values": torch.from_numpy(np.array(image.resize((8, 8)))).permute(2, 0, 1).float()[None]}


def raw_episodes(root):
    (root / "data").mkdir(parents=True)
    (root / "instructions").mkdir()
    stages = []
    for episode in range(3):
        with h5py.File(root / "data" / f"episode{episode}.hdf5", "w") as handle:
            states = np.arange(5)[:, None] * np.ones((1, 6)) + episode * 100
            for arm in ("left", "right"):
                handle[f"joint_action/{arm}_arm"] = states
                handle[f"joint_action/{arm}_gripper"] = np.arange(5) / 4
            buffer = io.BytesIO()
            Image.new("RGB", (12, 8), (230, 20, 10)).save(buffer, format="PNG")
            handle["observation/head_camera/rgb"] = np.array([buffer.getvalue()] * 5, dtype="S128")
        (root / "instructions" / f"episode{episode}.json").write_text(json.dumps({"seen": ["beat the block"]}))
        stages.append(
            {
                "episode_index": episode,
                "aff_prompts": [
                    {"start_index": 0, "end_index": 1, "aff_prompt": "hammer handle"},
                    {"start_index": 2, "end_index": 3, "aff_prompt": "hammer head"},
                ],
            }
        )
    prompts = root / "aff_prompts.jsonl"
    prompts.write_text("".join(json.dumps(p) + "\n" for p in stages))
    return prompts


def test_robotwin_alignment_split_rgb_and_chunks(tmp_path):
    root = tmp_path / "raw"
    prompts = raw_episodes(root)
    output = tmp_path / "prepared"
    prepare_robotwin(root, output, "robotwin", prompts_path=prompts, seed=1, chunk_sizes=(1, 3))
    stats = json.loads((output / "dataset_statistics.json").read_text())["robotwin"]
    # Constant joint deltas restore to 1; grippers retain absolute targets.
    assert stats["action"]["q01"][0] == 1
    assert not stats["action"]["mask"][0]
    assert stats["chunk_statistics"]["3"]["q99"][0] == 3
    assert stats["chunk_statistics"]["3"]["mask"][0]
    processor = SimpleNamespace(tokenizer=Tokenizer(), image_processor=ImageProcessor())
    dataset = RobotwinDataset(output / "train.jsonl", processor, stats, "oft", 3)
    row = dataset.rows[0]
    assert np.asarray(read_image(row))[0, 0].tolist() == [230, 20, 10]
    assert row["action"][0] == 1
    assert row["action"][6] == 0.25
    assert dataset.rows[2]["aff_prompt"] == "hammer head"
    # Use deliberately broad bounds to observe shared-state chunk deltas.
    dataset.stats["action"] = {"q01": [-10] * 14, "q99": [10] * 14, "mask": [True] * 14}
    decoded = unnormalize_actions(dataset[0]["actions"].numpy(), dataset.stats["action"])
    np.testing.assert_allclose(decoded[:, 0], [1, 2, 3], atol=1e-6)
    last = dataset[3]
    assert last["action_valid"].tolist() == [True, False, False]
    train_files = {r["hdf5"] for r in dataset.rows}
    val = RobotwinDataset(output / "val.jsonl", processor, stats, "oft", 3)
    assert not train_files & {r["hdf5"] for r in val.rows}
    batch = Collator(processor.tokenizer)([dataset[0], last])
    assert batch["actions"].shape == (2, 3, 14)
    assert (batch["labels"][0] != -100).sum() == 43


def test_stage_prompt_missing_frames_fail(tmp_path):
    root = tmp_path / "raw"
    prompts = raw_episodes(root)
    data = [json.loads(line) for line in prompts.read_text().splitlines()]
    for row in data:
        row["aff_prompts"][1]["end_index"] = 2
    prompts.write_text("".join(json.dumps(row) + "\n" for row in data))
    with pytest.raises(KeyError):
        prepare_robotwin(root, tmp_path / "prepared", "robotwin", prompts_path=prompts)


def test_quantile_normalization_roundtrip():
    stats = {"q01": [-2, 0.7], "q99": [4, 0.7], "mask": [True, False]}
    values = np.array([[-2, 0.7], [4, 0.7], [1, 0.7]])
    np.testing.assert_allclose(unnormalize_actions(normalize_actions(values, stats), stats), values, atol=1e-6)


def test_continuous_head_unnormalization_matches_official_oft_without_clipping():
    stats = {"q01": [-2, 0.7], "q99": [4, 0.7], "mask": [True, False]}
    # Official L1 output is affine, including extrapolation; constants stay fixed.
    values = np.array([[1.2, 100], [-1.2, -100]])
    np.testing.assert_allclose(unnormalize_actions(values, stats), [[4.6, 0.7], [-2.6, 0.7]], atol=1e-6)


def test_cache_key_binds_image_and_prompt():
    image = Image.new("RGB", (4, 4), "red")
    key = sample_key(image, "hammer handle")
    assert key != sample_key(image, "hammer head")
    assert key != sample_key(Image.new("RGB", (4, 4), "blue"), "hammer handle")


def test_original_action_labels(tmp_path):
    root = tmp_path / "raw"
    prompts = raw_episodes(root)
    output = tmp_path / "prepared"
    prepare_robotwin(root, output, "robotwin", prompts_path=prompts)
    stats = json.loads((output / "dataset_statistics.json").read_text())["robotwin"]
    processor = SimpleNamespace(tokenizer=Tokenizer(), image_processor=ImageProcessor())
    item = RobotwinDataset(output / "train.jsonl", processor, stats)[0]
    assert (item["labels"] != -100).sum() == 15
    assert (item["labels"][: item["action_start"]] == -100).all()
    assert (item["input_ids"][item["action_start"] : -1] >= 31744).all()
