import json
from types import SimpleNamespace

import h5py
import numpy as np
from peft import LoraConfig, PeftModel, get_peft_model
import pytest
import torch

from test_data import ImageProcessor, Tokenizer, raw_episodes
from test_students import TinyPrismatic, batch
from openvla.data import ROBOTWIN_CAMERAS, RobotwinDataset, prepare_robotwin
from openvla.model import AffordOpenVLA
from openvla.runtime import OpenVLAPolicy
from openvla.train import learning_rate_at_step


def multiview_source(root):
    prompts = raw_episodes(root)
    for path in (root / "data").glob("*.hdf5"):
        with h5py.File(path, "a") as handle:
            handle["observation/left_camera/rgb"] = np.full((5, 8, 12, 3), 40, np.uint8)
            handle["observation/right_camera/rgb"] = np.full((5, 8, 12, 3), 90, np.uint8)
    return prompts


def test_all_demonstrations_and_camera_order(tmp_path):
    root = tmp_path / "raw"
    prompts = multiview_source(root)
    output = tmp_path / "prepared"
    proof = prepare_robotwin(root, output, "robotwin", prompts_path=prompts, val_fraction=0,
                             camera_keys=ROBOTWIN_CAMERAS, chunk_sizes=[1, 2])
    assert proof["frames"] == {"train": 12, "val": 0}
    assert all(row["split"] == "train" for row in proof["episodes"])
    assert (output / "val.jsonl").read_text() == ""
    stats = json.loads((output / "dataset_statistics.json").read_text())["robotwin"]
    processor = SimpleNamespace(tokenizer=Tokenizer(), image_processor=ImageProcessor())
    dataset = RobotwinDataset(output / "train.jsonl", processor, stats, "oft", 2,
                              camera_keys=ROBOTWIN_CAMERAS)
    item = dataset[0]
    assert item["pixel_values"].shape == (3, 3, 8, 8)
    assert item["pixel_values"][0, :, 0, 0].tolist() == [230, 20, 10]
    assert item["pixel_values"][1].mean() == 40
    assert item["pixel_values"][2].mean() == 90
    assert np.asarray(item["image"])[0, 0].tolist() == [230, 20, 10]
    # Raw data is shifted once and both wrist views use the same observation timestep.
    assert dataset.rows[0]["action"][0] == 1


def test_three_views_participate_and_head_only_alignment():
    torch.manual_seed(7)
    model = AffordOpenVLA(TinyPrismatic(), "oft", 14, 2, align_layer=1,
                         head_width=48, num_images=3)
    inputs = batch(2)
    inputs["pixel_values"] = torch.randn(2, 3, 3, 8, 8, requires_grad=True)
    captured = {}
    hook = model.backbone.language_model.model.register_forward_pre_hook(
        lambda module, args, kwargs: captured.update(embeddings=kwargs["inputs_embeds"].detach()),
        with_kwargs=True,
    )
    result = model(inputs)
    hook.remove()
    expected = torch.cat([
        model.backbone.projector(model.backbone.vision_backbone(inputs["pixel_values"][:, i]))
        for i in range(3)
    ], dim=1)
    torch.testing.assert_close(captured["embeddings"][:, 1:13], expected)
    _, hidden, patches = model._oft_forward(inputs)
    assert patches == 12
    torch.testing.assert_close(result["align_loss"], model.align_projector(hidden[1][:, 1:5], inputs["teacher_features"]))
    result["loss"].backward()
    for view in range(3):
        gradient = inputs["pixel_values"].grad[:, view]
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    assert inputs["teacher_features"].grad is None
    with pytest.raises(ValueError, match="Three-camera"):
        model({**inputs, "pixel_values": inputs["pixel_values"][:, 0]})


@pytest.mark.parametrize("protocol", ["images", "rgb"])
def test_three_view_infer_requires_every_camera_and_preserves_rgb(protocol):
    policy = OpenVLAPolicy.__new__(OpenVLAPolicy)
    policy.config = {"camera_keys": list(ROBOTWIN_CAMERAS)}
    received = {}

    def predict(images, instruction, state):
        received.update(images=images, instruction=instruction, state=state)
        return np.zeros((30, 14), np.float32)

    policy.predict = predict
    arrays = [np.full((3, 8, 12), value, np.uint8) for value in (20, 40, 90)]
    observation = {"prompt": "beat the block", "state": np.arange(14)}
    if protocol == "images":
        observation["images"] = dict(zip(ROBOTWIN_CAMERAS, arrays))
    else:
        observation.update(dict(zip(("rgb_global", "rgb_left", "rgb_right"), arrays)))
    assert policy.infer(observation)["actions"].shape == (30, 14)
    assert [np.asarray(received["images"][key]).mean() for key in ROBOTWIN_CAMERAS] == [20, 40, 90]
    if protocol == "images":
        del observation["images"]["cam_left_wrist"]
    else:
        del observation["rgb_left"]
    with pytest.raises(ValueError, match="cam_left_wrist"):
        policy.infer(observation)


def test_warmup_boundary_and_resume_step():
    assert learning_rate_at_step(5e-5, 1000, 1) == pytest.approx(5e-8)
    assert learning_rate_at_step(5e-5, 1000, 999) == pytest.approx(4.995e-5)
    for step in (1000, 1001, 15000):
        assert learning_rate_at_step(5e-5, 1000, step) == 5e-5
    assert learning_rate_at_step(5e-5, 0, 1) == 5e-5


def test_vision_checkpoint_preserves_loss_lora_gradients_and_rng():
    """Real checkpoint recomputation must match ordinary autograd for all views."""
    import copy
    torch.manual_seed(19)
    native = TinyPrismatic()
    native.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone = get_peft_model(native, LoraConfig(r=2, lora_alpha=16, lora_dropout=.2,
                                              target_modules=["q_proj", "v_proj", "linear"]))
    reference = AffordOpenVLA(backbone, "oft", 14, 2, align_layer=1, head_width=48, num_images=3)
    reference.vision_gradient_checkpointing = False
    checked = copy.deepcopy(reference)
    checked.vision_gradient_checkpointing = True
    inputs = batch(2)
    # Real preprocessed images do not require gradients.
    inputs["pixel_values"] = torch.randn(2, 3, 3, 8, 8)
    initial_rng = torch.get_rng_state()
    expected = reference(inputs)
    expected["loss"].backward()
    expected_rng = torch.get_rng_state()
    torch.set_rng_state(initial_rng)
    actual = checked(inputs)
    actual["loss"].backward()
    assert torch.equal(torch.get_rng_state(), expected_rng)
    for key in ("loss", "action_loss", "align_loss", "actions"):
        torch.testing.assert_close(actual[key], expected[key], atol=0, rtol=0)
    reference_parameters = dict(reference.named_parameters())
    for name, parameter in checked.named_parameters():
        expected_gradient = reference_parameters[name].grad
        if expected_gradient is None:
            assert parameter.grad is None
        else:
            torch.testing.assert_close(parameter.grad, expected_gradient, atol=0, rtol=0)
    assert any(p.grad is not None and p.grad.abs().sum() > 0
               for name, p in checked.named_parameters() if "projector" in name and "lora_B" in name)


def test_training_resume_multiview_warmup_without_validation(tmp_path, monkeypatch):
    """Use real LoRA/Llama/optimizer/save/resume with tiny weights and synthetic data."""
    import openvla.train as training
    root = tmp_path / "raw"
    prompts = multiview_source(root)
    data = tmp_path / "data"
    prepare_robotwin(root, data, "robotwin", prompts_path=prompts, val_fraction=0,
                     camera_keys=ROBOTWIN_CAMERAS, chunk_sizes=[1, 2])
    processor = SimpleNamespace(
        tokenizer=Tokenizer(), image_processor=ImageProcessor(),
        save_pretrained=lambda path: path.mkdir(parents=True),
    )
    monkeypatch.setattr(training.AutoProcessor, "from_pretrained", lambda *a, **kw: processor)

    def load_backbone(config, device, adapter=None, **kwargs):
        native = TinyPrismatic()
        native.vision_backbone.featurizer = SimpleNamespace(
            patch_embed=SimpleNamespace(grid_size=(2, 2))
        )
        if adapter:
            return PeftModel.from_pretrained(native, str(adapter), is_trainable=True)
        return get_peft_model(native, LoraConfig(r=2, lora_alpha=16, lora_dropout=0, target_modules=["q_proj", "v_proj"]))

    monkeypatch.setattr(training, "load_backbone", load_backbone)
    config = {
        "variant": "oft", "train_manifest": str(data / "train.jsonl"), "val_manifest": None,
        "statistics": str(data / "dataset_statistics.json"), "dataset_key": "robotwin",
        "base_model": "synthetic-test", "revision": None, "device": "cpu", "seed": 4,
        "chunk_size": 2, "action_dim": 14, "align_layer": 1, "align_coeff": 0, "head_width": 48,
        "teacher_cache": None, "batch_size": 2, "grad_accumulation": 1, "steps": 2,
        "learning_rate": 5e-5, "warmup_steps": 1000, "drop_last": True,
        "save_every": 1, "eval_every": 1, "eval_batches": 1, "camera_keys": list(ROBOTWIN_CAMERAS),
        "output": str(tmp_path / "continuous"),
    }
    continuous_metrics = tmp_path / "runs/continuous.jsonl"
    training.train(config, metrics_path=continuous_metrics)
    assert continuous_metrics.is_file()
    assert not (tmp_path / "continuous/metrics.jsonl").exists()
    resumed = tmp_path / "resumed"
    training.train({**config, "output": str(resumed)}, resume=tmp_path / "continuous/step-000001")
    continuous = torch.load(tmp_path / "continuous/step-000002/training_state.pt", weights_only=True)
    restored = torch.load(resumed / "step-000002/training_state.pt", weights_only=True)
    assert restored["step"] == 2
    assert torch.equal(continuous["torch_rng"], restored["torch_rng"])
    for key, state in continuous["optimizer"]["state"].items():
        for field, value in state.items():
            torch.testing.assert_close(value, restored["optimizer"]["state"][key][field], atol=0, rtol=0)
    from safetensors.torch import load_file
    for filename in ("afford_modules.safetensors", "adapter/adapter_model.safetensors"):
        expected = load_file(str(tmp_path / "continuous/step-000002" / filename))
        actual = load_file(str(resumed / "step-000002" / filename))
        for key in expected:
            torch.testing.assert_close(expected[key], actual[key], atol=0, rtol=0)
    logs = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text().splitlines()]
    assert logs[0]["learning_rate"] == pytest.approx(1e-7)
    assert logs[0]["batch_size"] == 2 and "val" not in logs[0]
