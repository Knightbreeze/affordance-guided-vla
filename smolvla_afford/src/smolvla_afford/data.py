"""Official LeRobot samples plus strict same-frame frozen-teacher bindings."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets import LeRobotDataset
from lerobot.datasets.io_utils import load_stats
from torch.utils.data import default_collate

from .provenance import sha256


class PairedDataset:
    def __init__(self, recipe: dict, *, require_teacher: bool):
        self.recipe = recipe
        self.root = Path(recipe["data"]["training_root_v3"])
        self.preparation = json.loads((self.root / "preparation.json").read_text())
        assert self.preparation["status"] == "complete"
        assert self.preparation["chunk_size"] == recipe["model"]["chunk_size"] == 50
        split = json.loads(Path(recipe["data"]["split_manifest"]).read_text())
        assert split["train_episodes"] == list(range(50)) and split["validation_episodes"] == []
        for name in ["meta/stats.json", "split.json", "teacher-bindings.jsonl"]:
            assert sha256(self.root / name) == self.preparation["prepared_hashes"][name]
        self.rows = [
            json.loads(line) for line in (self.root / "teacher-bindings.jsonl").read_text().splitlines()
        ]
        self.base = LeRobotDataset(
            "local/" + self.root.name,
            root=self.root,
            episodes=split["train_episodes"],
            delta_timestamps={"action": [i / 15 for i in range(50)]},
            video_backend="torchcodec",
        )
        assert len(self.base) == len(self.rows) == self.preparation["frames"]
        self.stats = load_stats(self.root)
        self.teacher = None
        self.cache_manifest = None
        if require_teacher:
            path = Path(recipe["alignment"]["teacher_cache_manifest"])
            self.cache_manifest = json.loads(path.read_text())
            assert self.cache_manifest["status"] == "complete"
            identity = self.cache_manifest["identity"]
            assert identity["data_root"] == str(self.root)
            assert identity["binding_sha256"] == sha256(self.root / "teacher-bindings.jsonl")
            assert identity["preparation_sha256"] == sha256(self.root / "preparation.json")
            features = Path(self.cache_manifest["features_path"])
            assert sha256(features) == self.cache_manifest["features_sha256"]
            self.teacher = np.load(features, mmap_mode="r")
            assert self.teacher.shape == (len(self.rows), 256, 8, 8)

    def __len__(self):
        return len(self.base)

    def batch(self, indices: list[int]):
        samples = self.base.__getitems__(indices)
        kept, teachers, identities = [], [], []
        for sample, index in zip(samples, indices, strict=True):
            row = self.rows[index]
            assert int(sample["index"]) == index
            assert int(sample["episode_index"]) == row["episode_index"]
            assert int(sample["frame_index"]) == row["frame_index"]
            rgb = sample["rgb_global"].mul(255).round().to(torch.uint8).permute(1, 2, 0).numpy()
            digest = hashlib.sha256(rgb.tobytes()).hexdigest()
            assert digest == row["rgb_sha256"], f"Image/teacher binding mismatch at {index}"
            assert (
                hashlib.sha256((digest + "\n" + row["aff_prompt"]).encode()).hexdigest()
                == row["binding_sha256"]
            )
            result = {target: sample[source] for source, target in self.recipe["data"]["camera_map"].items()}
            result.update({k: sample[k] for k in ["observation.state", "action", "action_is_pad", "task"]})
            kept.append(result)
            if self.teacher is not None:
                feature = np.array(self.teacher[index], copy=True)
                assert np.isfinite(feature).all()
                teachers.append(torch.from_numpy(feature))
            identities.append(
                {k: row[k] for k in ["index", "episode_index", "frame_index", "binding_sha256"]}
            )
        return default_collate(kept), torch.stack(teachers) if teachers else None, identities


def batch_indices(size: int, batch_size: int, update: int, seed: int):
    """Exact resume without serializing DataLoader/prefetch state; drop the short tail."""
    batches_per_epoch = size // batch_size
    epoch, batch = divmod(update, batches_per_epoch)
    generator = torch.Generator().manual_seed(seed + epoch)
    order = torch.randperm(size, generator=generator)
    return order[batch * batch_size : (batch + 1) * batch_size].tolist()
