# Lazy imports keep the SAM3 and policy dependency environments separate.
# ruff: noqa: PLC0415
"""CLI: prepare-robotwin, cache-teacher, train and predict."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-robotwin")
    prepare.add_argument("--source", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--dataset-key", required=True)
    prompts = prepare.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--stage-prompts", type=Path)
    prompts.add_argument(
        "--aff-prompt",
        help="Explicit constant prompt; use stage prompts for the full method",
    )
    prepare.add_argument("--action-mode", choices=("delta", "absolute"), default="delta")
    prepare.add_argument("--val-fraction", type=float, default=0.2)
    prepare.add_argument("--seed", type=int, default=0)
    prepare.add_argument("--max-episodes", type=int)
    prepare.add_argument("--chunk-sizes", nargs="+", type=int, default=[1, 30])
    prepare.add_argument("--camera-keys", nargs="+", default=["cam_high"])
    cache = commands.add_parser("cache-teacher")
    cache.add_argument("--manifests", type=Path, nargs="+", required=True)
    cache.add_argument("--cache-dir", type=Path, required=True)
    cache.add_argument("--checkpoint", type=Path, required=True)
    cache.add_argument("--bpe-path", type=Path, required=True)
    cache.add_argument("--sam3-root", type=Path, required=True)
    cache.add_argument("--device", default="cuda")
    cache.add_argument("--resolution", type=int, default=1008)
    cache.add_argument("--cache-grid", type=int, default=16)
    cache.add_argument("--batch-size", type=int, default=1)
    training = commands.add_parser("train")
    training.add_argument("--variant", choices=("openvla", "oft"), required=True)
    training.add_argument("--train-manifest", required=True)
    training.add_argument("--val-manifest", help="Omit when all demonstration trajectories are used for training")
    training.add_argument("--statistics", required=True)
    training.add_argument("--dataset-key", required=True)
    training.add_argument("--teacher-cache")
    training.add_argument("--output", required=True)
    training.add_argument("--base-model", default="openvla/openvla-7b")
    training.add_argument("--revision", default="47a0ec7fc4ec123775a391911046cf33cf9ed83f")
    training.add_argument("--device", default="cuda")
    training.add_argument("--load-in-4bit", action="store_true")
    training.add_argument("--action-dim", type=int, default=14)
    training.add_argument("--chunk-size", type=int, help="Default: OpenVLA=1, OFT=30")
    training.add_argument("--align-layer", type=int, default=16, help="One-based Llama layer number")
    training.add_argument("--align-coeff", type=float, default=0.5, help="Alignment weight lambda; 0 trains the matched baseline")
    training.add_argument("--head-width", type=int, default=4096)
    training.add_argument("--lora-rank", type=int, help="Default: OpenVLA=16, OFT=32")
    training.add_argument("--lora-targets", nargs="+", help="Default: OpenVLA=q_proj v_proj, OFT=all-linear")
    training.add_argument("--lora-alpha", type=int, default=16)
    training.add_argument("--lora-dropout", type=float, default=0.0)
    training.add_argument("--camera-keys", nargs="+", default=["cam_high", "cam_left_wrist", "cam_right_wrist"])
    training.add_argument("--learning-rate", type=float, default=5e-4, help="Default of the official OpenVLA-OFT recipe")
    training.add_argument("--warmup-steps", type=int, default=1000)
    training.add_argument("--deterministic", action="store_true")
    training.add_argument("--drop-last", action="store_true", help="Keep every training forward at the requested batch size")
    training.add_argument("--batch-size", type=int, default=64)
    training.add_argument("--grad-accumulation", type=int, default=1)
    training.add_argument("--steps", type=int, default=30000)
    training.add_argument("--save-every", type=int, default=1000)
    training.add_argument("--eval-every", type=int, default=500)
    training.add_argument("--eval-batches", type=int, default=16)
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--resume", type=Path)
    predict = commands.add_parser("predict")
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--image", type=Path, required=True)
    predict.add_argument("--left-image", type=Path)
    predict.add_argument("--right-image", type=Path)
    predict.add_argument("--instruction", required=True)
    predict.add_argument("--state", type=Path, help="JSON list of current 14-D joints and grippers")
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--device", default="cuda")
    predict.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=None)
    serving = commands.add_parser("serve", help="Use the existing openpi-client websocket protocol")
    serving.add_argument("--checkpoint", type=Path, required=True)
    serving.add_argument("--device", default="cuda")
    serving.add_argument("--port", type=int, default=18804)
    serving.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=None)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "prepare-robotwin":
        from .data import prepare_robotwin

        args["prompts_path"] = args.pop("stage_prompts")
        print(json.dumps(prepare_robotwin(**args), indent=2))
    elif command == "cache-teacher":
        from .teacher import cache_teacher

        print(json.dumps(cache_teacher(**args), indent=2))
    elif command == "train":
        from .train import train

        if args["chunk_size"] is None:
            args["chunk_size"] = 1 if args["variant"] == "openvla" else 30
        if args["lora_rank"] is None:
            args["lora_rank"] = 16 if args["variant"] == "openvla" else 32
        if args["lora_targets"] is None:
            args["lora_targets"] = ["q_proj", "v_proj"] if args["variant"] == "openvla" else "all-linear"
        if args["lora_targets"] == ["all-linear"]:
            args["lora_targets"] = "all-linear"
        resume = args.pop("resume")
        train(args, resume=resume)
    elif command == "serve":
        from openpi.serving.websocket_policy_server import WebsocketPolicyServer

        from .runtime import OpenVLAPolicy

        policy = OpenVLAPolicy(args["checkpoint"], args["device"], args["load_in_4bit"])
        WebsocketPolicyServer(
            policy,
            host="127.0.0.1",
            port=args["port"],
            metadata={
                "variant": policy.config["variant"],
                "action_horizon": policy.config["chunk_size"],
                "action_dim": policy.config["action_dim"],
                "action_mode": "absolute",
                "dataset_key": policy.config["dataset_key"],
                "teacher_loaded": False,
                "camera_keys": policy.config.get("camera_keys", ["cam_high"]),
            },
        ).serve_forever()
    else:
        from PIL import Image

        from .runtime import OpenVLAPolicy

        state = json.loads(args["state"].read_text()) if args["state"] else None
        policy = OpenVLAPolicy(args["checkpoint"], args["device"], args["load_in_4bit"])
        image = Image.open(args["image"]).convert("RGB")
        if len(policy.config.get("camera_keys", ["cam_high"])) > 1:
            if not args["left_image"] or not args["right_image"]:
                parser.error("This checkpoint requires --left-image and --right-image")
            image = {"cam_high": image, "cam_left_wrist": Image.open(args["left_image"]).convert("RGB"),
                     "cam_right_wrist": Image.open(args["right_image"]).convert("RGB")}
        actions = policy.predict(image, args["instruction"], state)
        args["output"].parent.mkdir(parents=True, exist_ok=True)
        args["output"].write_text(
            json.dumps(
                {
                    "actions": actions.tolist(),
                    "variant": policy.config["variant"],
                    "action_mode": "absolute",
                    "teacher_loaded": False,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
