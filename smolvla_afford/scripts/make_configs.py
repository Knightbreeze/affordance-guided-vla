"""Write the ten matched recipes (5 tasks x {SmolVLA, SmolVLA + affordance alignment}).

Paths come from environment variables so the recipes work on any machine:
  SMOLVLA_CKPT_ROOT    pretrained checkpoints (smolvla_robotwin, SmolVLM2-500M-Video-Instruct)
  SMOLVLA_SOURCE_ROOT  RoboTwin LeRobot v2.1 data, <task>-aloha-agilex_clean_50
  SMOLVLA_DATA_ROOT    output of `python -m smolvla_afford.prepare_data`
  SMOLVLA_CACHE_ROOT   output of `python -m smolvla_afford.cache_teacher`
  SMOLVLA_OUTPUT_ROOT  where checkpoints are written
"""

import copy
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CKPT = Path(os.environ.get("SMOLVLA_CKPT_ROOT", "ckpt"))
SOURCE = Path(os.environ.get("SMOLVLA_SOURCE_ROOT", "data/robotwin"))
DATA = Path(os.environ.get("SMOLVLA_DATA_ROOT", "data/smolvla_prepared"))
CACHE = Path(os.environ.get("SMOLVLA_CACHE_ROOT", "data/smolvla_teacher_cache"))
OUTPUT = Path(os.environ.get("SMOLVLA_OUTPUT_ROOT", "checkpoints/smolvla_afford"))
ALIGN_COEFF = 0.5  # lambda, same as pi0.5 and OpenVLA-OFT
TASKS = [
    "beat_block_hammer",
    "place_bread_basket",
    "place_bread_skillet",
    "place_can_basket",
    "place_cans_plasticbox",
]
COMMON = {
    "schema_version": 1,
    "upstream_commit": "77710dee471d5cfb070fad1adc30c8f94dc14757",
    "checkpoint": str(CKPT / "smolvla_robotwin"),  # lerobot/smolvla_robotwin @ eb55d3a
    "vlm_assets": str(CKPT / "SmolVLM2-500M-Video-Instruct"),  # @ 7b375e1
    "model": {
        "num_vlm_layers": 16,
        "chunk_size": 50,
        "action_dim": 14,
        "state_dim": 14,
        "denoising_steps": 10,
        "precision": "bf16_autocast_fp32_trainable_parameters",
        "quantization": None,
        "freeze_vision_encoder": True,
        "freeze_vlm_base": True,
        "train_action_expert": True,
        "train_state_action_projections": True,
        "gripper_postprocess": "none",
    },
    "lora": {
        "layers": list(range(10)),  # VLM layers 1-10 (0-based 0..9), up to the aligned layer
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "rank": 16,
        "alpha": 32,
        "dropout": 0.05,
    },
    "alignment": {
        "layer_index": 9,  # 0-based: the 10th of the 16 VLM layers
        "teacher_dim": 256,
        "camera": "observation.images.camera1",
        "loss": "tokenwise_cosine",
        "projector": "Linear_GELU_Linear",
        "spatial_resize": "bilinear_align_corners_true",
        "requires_square_image": True,
        "teacher_frozen": True,
        "teacher_at_inference": False,
        "coefficient": 0.0,
        "teacher_cache_manifest": None,
    },
    "data": {
        "difficulty": "clean",
        "source_format": "LeRobot_v2.1",
        "source_fps": 15,
        "source_episodes": 50,
        "source_image_shape": [224, 224, 3],
        "camera_map": {
            "rgb_global": "observation.images.camera1",
            "rgb_left": "observation.images.camera2",
            "rgb_right": "observation.images.camera3",
        },
        "action_representation": "absolute_joint_positions_absolute_grippers",
        "normalization": "MEAN_STD_from_training_split",
        "image_transforms": False,
        "training_root_v3": None,
        "split_manifest": None,
    },
    "training": {
        "steps": 20000,
        "effective_batch_size": 64,
        "seed": 1000,
        "optimizer": "AdamW",
        "learning_rate": 1e-4,  # default of the official SmolVLA fine-tuning recipe
        "betas": [0.9, 0.95],
        "eps": 1e-8,
        "weight_decay": 1e-10,
        "gradient_clip_norm": 10.0,
        "warmup_steps": 1000,
        "scheduler": "cosine",
        "scheduler_decay_steps": 20000,
        "scheduler_decay_lr": 2.5e-6,
        "checkpoint_steps": [5000, 10000, 15000, 20000],
        "push_to_hub": False,
    },
    "evaluation": {
        "execution_horizon": 8,  # execute the first 8 of 50 predicted actions, then observe again
        "difficulty": ["easy", "hard"],
        "episodes_per_task": 100,
    },
}


def main():
    for task in TASKS:
        for name, coeff in [("smolvla", 0.0), ("smolvla_afford", ALIGN_COEFF)]:
            config = copy.deepcopy(COMMON)
            config.update(task=task, variant=name, run_identity=f"{name}--{task}")
            config["alignment"]["coefficient"] = coeff
            # Both variants point to the same cache so the pair differs only in the coefficient.
            config["alignment"]["teacher_cache_manifest"] = str(CACHE / task / "manifest.json")
            config["data"]["source_root"] = str(SOURCE / f"{task}-aloha-agilex_clean_50")
            config["data"]["stage_prompts"] = str(Path(config["data"]["source_root"]) / "meta/aff_prompts.jsonl")
            config["data"]["training_root_v3"] = str(DATA / task)
            config["data"]["split_manifest"] = str(DATA / task / "split.json")
            config["output_root"] = str(OUTPUT / f"{name}--{task}")
            path = ROOT / "configs" / name / f"{task}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(config, indent=2) + "\n")
    print(f"Wrote ten paired recipes to {ROOT / 'configs'}")


if __name__ == "__main__":
    main()
