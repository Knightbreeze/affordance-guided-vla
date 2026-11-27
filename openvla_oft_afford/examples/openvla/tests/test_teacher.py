import json
from types import ModuleType

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from openvla import teacher


def test_cuda_teacher_precision_preserves_rotary_phases(monkeypatch, tmp_path):
    model = nn.Linear(1, 1)
    phases = torch.tensor([1 + 0.5j, -1 + 2j], dtype=torch.complex64)
    model.register_buffer("freqs_cis", phases.clone())
    original_to = model.to

    def move(*args, **kwargs):
        # Exercise dtype conversion on CPU while selecting the CUDA code path.
        if args == (torch.device("cuda"),) and not kwargs:
            return model
        return original_to(*args, **kwargs)

    monkeypatch.setattr(model, "to", move)
    builder = ModuleType("sam3.model_builder")
    builder.build_sam3_image_model = lambda **kwargs: model
    processor = ModuleType("sam3.model.sam3_image_processor_aff_memory")
    processor.Sam3AffProcessor = lambda *args, **kwargs: object()
    monkeypatch.setitem(__import__("sys").modules, "sam3.model_builder", builder)
    monkeypatch.setitem(
        __import__("sys").modules,
        "sam3.model.sam3_image_processor_aff_memory",
        processor,
    )
    teacher.AffordTeacher(tmp_path / "weights.pt", tmp_path / "bpe.gz", tmp_path)
    assert model.weight.dtype == torch.bfloat16
    assert model.freqs_cis.dtype == torch.complex64
    torch.testing.assert_close(model.freqs_cis, phases)


def test_frozen_teacher_features_are_safe_for_student_autograd(monkeypatch, tmp_path):
    model = nn.Linear(1, 1)
    builder = ModuleType("sam3.model_builder")
    builder.build_sam3_image_model = lambda **kwargs: model
    processor_module = ModuleType("sam3.model.sam3_image_processor_aff_memory")

    class Processor:
        def __init__(self, model, **kwargs):
            self.model = model

        @torch.inference_mode()
        def set_image_batch(self, images):
            return {"size": len(images)}

        @torch.inference_mode()
        def set_text_prompt_batch(self, prompts, state):
            return {"encoder_hidden_states": torch.ones(4, state["size"], 256)}

    processor_module.Sam3AffProcessor = Processor
    monkeypatch.setitem(__import__("sys").modules, "sam3.model_builder", builder)
    monkeypatch.setitem(
        __import__("sys").modules,
        "sam3.model.sam3_image_processor_aff_memory",
        processor_module,
    )
    adapter = teacher.AffordTeacher(tmp_path / "weights.pt", tmp_path / "bpe.gz", tmp_path, device="cpu")
    features = adapter([Image.new("RGB", (8, 8))], ["hammer handle"])
    assert features.shape == (1, 256, 2, 2)
    assert not model.training
    assert not any(p.requires_grad for p in model.parameters())
    assert not features.is_inference()
    parameter = nn.Parameter(torch.ones_like(features))
    (parameter * features).sum().backward()
    assert parameter.grad is not None


def test_cache_reuse_weight_identity_and_corruption(monkeypatch, tmp_path):
    checkpoint, bpe = tmp_path / "teacher.pt", tmp_path / "bpe.gz"
    checkpoint.write_bytes(b"teacher-version-1")
    bpe.write_bytes(b"vocabulary")
    image = Image.new("RGB", (8, 8), "red")
    calls = []

    class FakeTeacher:
        def __init__(self, *a, **kwargs):
            pass

        def __call__(self, images, prompts):
            calls.append(prompts)
            return torch.ones(len(images), 256, 4, 4)

    monkeypatch.setattr(teacher, "AffordTeacher", FakeTeacher)
    monkeypatch.setattr(teacher, "read_image", lambda row: image)
    manifest = tmp_path / "train.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "hdf5": "unused.hdf5",
                "instruction": "beat block",
                "aff_prompt": "hammer handle",
            }
        )
        + "\n"
    )
    cache = tmp_path / "cache"
    kwargs = {
        "manifests": [manifest],
        "cache_dir": cache,
        "checkpoint": checkpoint,
        "bpe_path": bpe,
        "sam3_root": tmp_path,
        "device": "cpu",
        "cache_grid": 2,
    }
    teacher.cache_teacher(**kwargs)
    teacher.cache_teacher(**kwargs)
    assert len(calls) == 1
    checkpoint.write_bytes(b"teacher-version-2")
    with pytest.raises(ValueError, match="different teacher"):
        teacher.cache_teacher(**kwargs)
    checkpoint.write_bytes(b"teacher-version-1")
    cached_file = next(cache.glob("*.npz"))
    np.savez(cached_file, features=np.full((256, 2, 2), np.nan), sample_key="wrong")
    with pytest.raises(ValueError, match="Invalid cached"):
        teacher.cache_teacher(**kwargs)
