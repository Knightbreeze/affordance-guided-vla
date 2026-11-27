# Lazy imports keep the SAM3 and policy dependency environments separate.
# ruff: noqa: PLC0415
"""RoboTwin get_model/eval/reset_model hooks for either trained student.

Add the main repository src directory to PYTHONPATH in the RoboTwin evaluator environment.
This module imports the model only when get_model is called.
"""

import numpy as np
from PIL import Image


def get_model(usr_args):
    from openvla.runtime import OpenVLAPolicy

    model = OpenVLAPolicy(
        usr_args["checkpoint"],
        device=usr_args.get("device", "cuda"),
        load_in_4bit=usr_args.get("load_in_4bit"),
    )
    model.execute_steps = int(usr_args.get("execute_steps", 1))
    if not 1 <= model.execute_steps <= model.config["chunk_size"]:
        raise ValueError("execute_steps must be between 1 and the policy chunk size")
    return model


def eval(TASK_ENV, model, observation):  # noqa: N803 - RoboTwin hook signature
    cameras = getattr(model, "config", {}).get("camera_keys", ["cam_high"])
    names = {"cam_high": "head_camera", "cam_left_wrist": "left_camera", "cam_right_wrist": "right_camera"}
    images = {}
    for camera in cameras:
        image = np.asarray(observation["observation"][names[camera]]["rgb"])
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError(f"RoboTwin {names[camera]}/rgb must be uint8 HWC RGB")
        images[camera] = Image.fromarray(image)
    state = np.asarray(observation["joint_action"]["vector"], dtype=np.float32)
    actions = model.predict(images if len(cameras) > 1 else images["cam_high"], TASK_ENV.get_instruction(), state)
    for action in actions[: model.execute_steps]:
        TASK_ENV.take_action(action)
        if getattr(TASK_ENV, "eval_success", False):
            break


def reset_model(model):
    # Both policies use the current image and instruction; no observation history is retained.
    pass
