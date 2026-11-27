import json
import sys
from types import SimpleNamespace

import pytest
from torch import nn

from openvla import __main__ as cli
from openvla import runtime
from openvla import train as training


@pytest.mark.parametrize(("variant", "attention"), [("openvla", "eager"), ("oft", "sdpa")])
def test_backbone_selects_variant_attention(monkeypatch, variant, attention):
    received = {}
    backbone = SimpleNamespace(to=lambda device: None)

    def from_pretrained(model, **kwargs):
        received.update(model=model, **kwargs)
        return backbone

    monkeypatch.setattr(runtime.AutoModelForVision2Seq, "from_pretrained", from_pretrained)
    result = runtime.load_backbone({"variant": variant, "base_model": "fixture", "revision": "fixed"}, "cpu")
    assert result is backbone
    assert received["attn_implementation"] == attention


@pytest.mark.parametrize("variant", ["openvla", "oft"])
def test_new_bundle_records_architecture_without_mutating_config(tmp_path, variant):
    def save_directory(path):
        path.mkdir(parents=True)

    model = SimpleNamespace(
        backbone=SimpleNamespace(save_pretrained=save_directory),
        align_projector=nn.Linear(2, 2),
        action_head=nn.Linear(2, 1) if variant == "oft" else None,
    )
    processor = SimpleNamespace(save_pretrained=save_directory)
    config = {"variant": variant}
    runtime.save_bundle(model, processor, config, {}, tmp_path / "checkpoint", 1)
    saved = runtime.load_bundle_config(tmp_path / "checkpoint")
    if variant == "oft":
        assert saved["oft_architecture"] == runtime.OFT_ARCHITECTURE
    else:
        assert "oft_architecture" not in saved
    assert config == {"variant": variant}
    runtime.load_modules(model, tmp_path / "checkpoint")


@pytest.mark.parametrize("marker", [None, "causal", "unknown_future_version"])
def test_legacy_oft_is_rejected_by_policy_modules_and_resume(tmp_path, marker):
    config = {"variant": "oft"}
    if marker is not None:
        config["oft_architecture"] = marker
    (tmp_path / "run_config.json").write_text(json.dumps(config))
    (tmp_path / "complete.json").write_text("{}")
    # These must fail before loading a model, any tensor file, or training data.
    with pytest.raises(ValueError, match="legacy causal OFT"):
        runtime.OpenVLAPolicy(tmp_path, device="cpu")
    with pytest.raises(ValueError, match="legacy causal OFT"):
        runtime.load_modules(SimpleNamespace(), tmp_path)
    with pytest.raises(ValueError, match="legacy causal OFT"):
        training.train({"variant": "oft"}, resume=tmp_path)


def test_openvla_bundle_without_architecture_remains_compatible(tmp_path):
    (tmp_path / "complete.json").write_text("{}")
    (tmp_path / "run_config.json").write_text(json.dumps({"variant": "openvla"}))
    assert runtime.load_bundle_config(tmp_path) == {"variant": "openvla"}


def test_incomplete_bundle_is_rejected_before_config_is_read(tmp_path):
    with pytest.raises(ValueError, match="Incomplete checkpoint"):
        runtime.load_bundle_config(tmp_path)


def test_new_oft_training_fills_marker_but_rejects_unknown_architecture():
    config = {"variant": "oft"}
    runtime.validate_architecture(config, allow_missing=True)
    assert config["oft_architecture"] == runtime.OFT_ARCHITECTURE
    with pytest.raises(ValueError, match="legacy causal OFT"):
        runtime.validate_architecture({"variant": "oft", "oft_architecture": "causal"}, allow_missing=True)


@pytest.mark.parametrize(
    ("variant", "overrides", "rank", "targets"),
    [
        ("openvla", [], 16, ["q_proj", "v_proj"]),
        ("oft", [], 32, "all-linear"),
        ("oft", ["--lora-rank", "8", "--lora-targets", "q_proj", "k_proj"], 8, ["q_proj", "k_proj"]),
        ("openvla", ["--lora-rank", "4", "--lora-targets", "all-linear"], 4, "all-linear"),
    ],
)
def test_cli_variant_lora_defaults_and_overrides(monkeypatch, variant, overrides, rank, targets):
    received = {}

    def train(config, resume=None):
        received.update(config)

    monkeypatch.setattr(training, "train", train)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "openvla",
            "train",
            "--variant",
            variant,
            "--train-manifest",
            "train.jsonl",
            "--val-manifest",
            "val.jsonl",
            "--statistics",
            "stats.json",
            "--dataset-key",
            "fixture",
            "--output",
            "output",
            *overrides,
        ],
    )
    cli.main()
    assert received["lora_rank"] == rank
    assert received["lora_targets"] == targets
