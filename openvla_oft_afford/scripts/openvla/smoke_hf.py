"""Validate both complete training/policy paths using the official HF class.

Downloads configuration/processor/code only. Replaces large vision encoders with
tiny test encoders and uses a random two-layer Llama and random teacher features.
This is a software integration check, not a pretrained model or success-rate test.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from transformers import AutoConfig
from transformers import AutoModelForVision2Seq
from transformers import AutoProcessor

from openvla.data import action_prompt
from openvla.data import load_rows
from openvla.data import prompt_ids
from openvla.data import read_image
from openvla.data import sample_key
from openvla.runtime import DEFAULT_REVISION
from openvla.runtime import OpenVLAPolicy
from openvla.train import train


class TinyVision(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_dim = 8
        self.blocks = nn.ModuleList([nn.Identity(), nn.Identity()])
        self.projection = nn.Linear(3, 8)
        self.patch_embed = SimpleNamespace(num_patches=4, grid_size=(2, 2))

    def get_intermediate_layers(self, images, n):
        tokens = torch.nn.functional.adaptive_avg_pool2d(images, (2, 2)).flatten(2).transpose(1, 2)
        return (self.projection(tokens),)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Prepared data with horizons 1 and 3 in statistics",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(3)
    processor = AutoProcessor.from_pretrained("openvla/openvla-7b", revision=DEFAULT_REVISION, trust_remote_code=True)
    config = AutoConfig.from_pretrained("openvla/openvla-7b", revision=DEFAULT_REVISION, trust_remote_code=True)
    config.text_config.hidden_size = 32
    config.text_config.intermediate_size = 64
    config.text_config.num_hidden_layers = 2
    config.text_config.num_attention_heads = 4
    config.text_config.num_key_value_heads = 4
    config.text_config.max_position_embeddings = 2048
    protocol_matches = []
    for actions in (np.linspace(-1, 1, 14), np.zeros(14)):
        tokens = (processor.tokenizer.vocab_size - np.digitize(actions, np.linspace(-1, 1, 256))).tolist()
        official_text = action_prompt("beat the block") + " " + processor.tokenizer.decode(tokens).strip() + "</s>"
        official = processor.tokenizer(official_text, add_special_tokens=True).input_ids
        direct = prompt_ids(processor.tokenizer, "beat the block") + tokens + [processor.tokenizer.eos_token_id]
        assert official == direct
        protocol_matches.append(True)
    cache = args.output / "teacher-test-fixture"
    cache.mkdir()
    (cache / "metadata.json").write_text(
        json.dumps(
            {
                "geometry": "resize-naive",
                "feature_dim": 256,
                "cache_grid": 2,
                "fixture": "random_teacher_features",
            }
        )
    )
    for split in ("train", "val"):
        rows = load_rows(args.data / f"{split}.jsonl")[:3]
        (args.output / f"{split}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        for row in rows:
            key = sample_key(read_image(row), row["aff_prompt"])
            np.savez(
                cache / f"{key}.npz",
                features=torch.randn(256, 2, 2).numpy(),
                sample_key=key,
            )
    statistics = json.loads((args.data / "dataset_statistics.json").read_text())
    dataset_key = next(iter(statistics))
    rows = []
    with patch("timm.create_model", side_effect=lambda *a, **k: TinyVision()):
        native = AutoModelForVision2Seq.from_config(config, trust_remote_code=True)
        base = args.output / "tiny-base"
        native.save_pretrained(base)
        processor.save_pretrained(base)
        for variant, chunk in (("openvla", 1), ("oft", 3)):
            options = {
                "variant": variant,
                "base_model": str(base.resolve()),
                "revision": DEFAULT_REVISION,
                "train_manifest": str((args.output / "train.jsonl").resolve()),
                "val_manifest": str((args.output / "val.jsonl").resolve()),
                "statistics": str((args.data / "dataset_statistics.json").resolve()),
                "dataset_key": dataset_key,
                "teacher_cache": str(cache.resolve()),
                "output": str((args.output / variant).resolve()),
                "device": "cpu",
                "load_in_4bit": False,
                "action_dim": 14,
                "chunk_size": chunk,
                "align_layer": 1,
                "align_coeff": 0.1,
                "head_width": 48,
                "lora_rank": 2,
                "lora_targets": "all-linear" if variant == "oft" else ["q_proj", "v_proj"],
                "learning_rate": 2e-4,
                "batch_size": 1,
                "grad_accumulation": 2,
                "steps": 1,
                "save_every": 1,
                "eval_every": 1,
                "eval_batches": 2,
                "seed": 3,
            }
            train(options)
            first = Path(options["output"]) / "step-000001"
            options["steps"] = 2
            train(options, resume=first)
            checkpoint = Path(options["output"]) / "step-000002"
            policy = OpenVLAPolicy(checkpoint, device="cpu")
            sample = load_rows(args.output / "val.jsonl")[0]
            predicted = policy.predict(read_image(sample), sample["instruction"], sample["state"])
            via_existing_protocol = policy.infer(
                {
                    "rgb_global": np.asarray(read_image(sample)),
                    "observation.state": np.asarray(sample["state"]),
                    "prompt": sample["instruction"],
                }
            )["actions"]
            np.testing.assert_array_equal(predicted, via_existing_protocol)
            assert predicted.shape == (chunk, 14)
            assert np.isfinite(predicted).all()
            row = {
                "variant": variant,
                "official_model_class": type(policy.model.backbone.get_base_model()).__name__,
                "prediction_shape": list(predicted.shape),
                "training_steps": 2,
                "resume_passed": True,
                "checkpoint_reload_passed": True,
                "teacher_loaded_at_inference": False,
                "finite_actions": True,
                "existing_policy_protocol_passed": True,
            }
            rows.append(row)
    report = {
        "status": "passed",
        "base_revision": DEFAULT_REVISION,
        "action_protocol_matches": protocol_matches,
        "models": rows,
        "limitations": [
            "Random tiny Llama, test vision encoders and random teacher features.",
            "No pretrained OpenVLA weights or real SAM3 inference.",
            "No GPU QLoRA or robot success-rate measurement.",
        ],
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
