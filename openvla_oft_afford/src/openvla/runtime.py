"""LoRA model loading, checkpoint bundles and teacher-free policy inference."""

import json
from pathlib import Path

import numpy as np
from peft import LoraConfig
from peft import PeftModel
from peft import get_peft_model
from peft import prepare_model_for_kbit_training
from PIL import Image
from safetensors.torch import load_file
from safetensors.torch import save_file
import torch
from transformers import AutoModelForVision2Seq
from transformers import AutoProcessor
from transformers import BitsAndBytesConfig

from .data import prompt_ids
from .data import camera_keys_checked
from .data import stats_for_chunk
from .data import unnormalize_actions
from .model import AffordOpenVLA

DEFAULT_REVISION = "47a0ec7fc4ec123775a391911046cf33cf9ed83f"
OFT_ARCHITECTURE = "openvla_oft_l1_bidirectional_v1"


def validate_architecture(config, *, allow_missing=False):
    """Distinguish bidirectional OFT weights from the earlier causal implementation."""
    if config["variant"] == "oft":
        architecture = config.get("oft_architecture")
        if architecture is None and allow_missing:
            config["oft_architecture"] = OFT_ARCHITECTURE
        elif architecture != OFT_ARCHITECTURE:
            raise ValueError(
                f"OFT checkpoint requires oft_architecture={OFT_ARCHITECTURE!r}; "
                "missing or incompatible markers may contain legacy causal OFT weights. "
                "Start a new bidirectional OFT training run instead of loading these weights."
            )


def load_bundle_config(directory):
    path = Path(directory)
    if not (path / "complete.json").is_file():
        raise ValueError("Incomplete checkpoint bundle")
    config = json.loads((path / "run_config.json").read_text())
    validate_architecture(config)
    return config


def load_backbone(config, device, adapter=None, *, train=False):
    if adapter is not None:
        validate_architecture(config)
    quantized = config.get("load_in_4bit", False)
    if quantized and torch.device(device).type != "cuda":
        raise ValueError("4-bit training/inference requires a CUDA device")
    kwargs = {
        "revision": config["revision"],
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16 if torch.device(device).type == "cuda" else torch.float32,
        "attn_implementation": "sdpa" if config["variant"] == "oft" else "eager",
        "low_cpu_mem_usage": True,
    }
    if quantized:
        kwargs.update(
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            ),
            device_map={"": device},
        )
    backbone = AutoModelForVision2Seq.from_pretrained(config["base_model"], **kwargs)
    if not quantized:
        backbone.to(device)
    if train:
        if quantized:
            backbone = prepare_model_for_kbit_training(
                backbone,
                use_gradient_checkpointing=True,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        else:
            backbone.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            backbone.enable_input_require_grads()
    if adapter:
        backbone = PeftModel.from_pretrained(backbone, str(adapter), is_trainable=train)
    elif train:
        target = config.get("lora_targets", "all-linear" if config["variant"] == "oft" else ["q_proj", "v_proj"])
        backbone = get_peft_model(
            backbone,
            LoraConfig(
                r=config["lora_rank"],
                lora_alpha=config.get("lora_alpha", min(config["lora_rank"], 16)),
                lora_dropout=config.get("lora_dropout", 0.0),
                target_modules=target,
                init_lora_weights="gaussian",
            ),
        )
    return backbone


def build_student(backbone, config, device):
    model = AffordOpenVLA(
        backbone,
        variant=config["variant"],
        action_dim=config["action_dim"],
        chunk_size=config["chunk_size"],
        align_layer=config["align_layer"],
        align_coeff=config["align_coeff"],
        head_width=config["head_width"],
        num_images=len(camera_keys_checked(config.get("camera_keys"))),
    )
    # Quantized backbones must stay in their device map; move only new modules.
    model.align_projector.to(device)
    if model.action_head is not None:
        model.action_head.to(device)
    return model


def save_bundle(model, processor, config, statistics, destination, step, optimizer=None):
    config = dict(config)
    validate_architecture(config, allow_missing=True)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    model.backbone.save_pretrained(destination / "adapter")
    processor.save_pretrained(destination / "processor")
    tensors = {
        "align_projector." + k: v.detach().cpu().contiguous() for k, v in model.align_projector.state_dict().items()
    }
    if model.action_head is not None:
        tensors.update(
            {"action_head." + k: v.detach().cpu().contiguous() for k, v in model.action_head.state_dict().items()}
        )
    save_file(tensors, str(destination / "afford_modules.safetensors"))
    (destination / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    (destination / "dataset_statistics.json").write_text(json.dumps(statistics, indent=2) + "\n")
    if optimizer is not None:
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "step": step,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            },
            destination / "training_state.pt",
        )
    # Written last: incomplete checkpoints are rejected by the loader.
    (destination / "complete.json").write_text(json.dumps({"step": step, "variant": config["variant"]}) + "\n")


def load_modules(model, directory):
    path = Path(directory)
    load_bundle_config(path)
    weights = load_file(str(path / "afford_modules.safetensors"))
    for name in ("align_projector", "action_head"):
        module = getattr(model, name)
        if module is not None:
            prefix = name + "."
            module.load_state_dict(
                {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)},
                strict=True,
            )


class OpenVLAPolicy:
    """Return 14-D absolute RoboTwin commands from the cameras recorded in the checkpoint."""

    def __init__(self, checkpoint, device="cuda", load_in_4bit=None):
        checkpoint = Path(checkpoint)
        self.config = load_bundle_config(checkpoint)
        if load_in_4bit is not None:
            self.config["load_in_4bit"] = load_in_4bit
        self.statistics = json.loads((checkpoint / "dataset_statistics.json").read_text())
        self.stats = stats_for_chunk(self.statistics[self.config["dataset_key"]], self.config["chunk_size"])
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(checkpoint / "processor", trust_remote_code=True)
        backbone = load_backbone(self.config, device, checkpoint / "adapter")
        self.model = build_student(backbone, self.config, device)
        load_modules(self.model, checkpoint)
        self.model.eval()

    @torch.no_grad()
    def predict(self, image, instruction, state=None):
        if self.stats["action_mode"] == "delta" and (
            state is None or np.asarray(state).shape != (self.config["action_dim"],) or not np.isfinite(state).all()
        ):
            raise ValueError("Delta joint actions require a finite current 14-D robot state")
        ids = prompt_ids(self.processor.tokenizer, instruction)
        start = len(ids)
        if self.config["variant"] == "oft":
            ids += [self.processor.tokenizer.vocab_size - 1] * (self.config["action_dim"] * self.config["chunk_size"])
            ids.append(self.processor.tokenizer.eos_token_id)
        inputs = torch.tensor([ids], device=self.device)
        keys = camera_keys_checked(self.config.get("camera_keys"))
        if len(keys) > 1 and (not isinstance(image, dict) or any(key not in image for key in keys)):
            raise ValueError("Three-camera prediction requires cam_high, cam_left_wrist and cam_right_wrist images")
        images = [image[key] for key in keys] if isinstance(image, dict) else [image]
        views = [self.processor.image_processor(view.convert("RGB"), return_tensors="pt")["pixel_values"] for view in images]
        pixels = (views[0] if len(views) == 1 else torch.stack(views, dim=1)).to(self.device)
        batch = {
            "input_ids": inputs,
            "attention_mask": torch.ones_like(inputs, dtype=torch.bool),
            "pixel_values": pixels,
            "action_start": torch.tensor([start], device=self.device),
        }
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            normalized = self.model.predict_normalized(batch)[0]
        actions = unnormalize_actions(normalized, self.stats["action"])
        if self.stats["action_mode"] == "delta":
            actions += np.where(self.stats["delta_mask"], np.asarray(state), 0)[None]
        if not np.isfinite(actions).all():
            raise ValueError("Non-finite policy actions")
        return actions.astype(np.float32)

    def infer(self, observation):
        """Use the existing AffordVLA websocket observation/response contract."""
        keys = camera_keys_checked(getattr(self, "config", {}).get("camera_keys"))
        aliases = {"cam_high": "rgb_global", "cam_left_wrist": "rgb_left", "cam_right_wrist": "rgb_right"}
        images = {}
        for key in keys:
            pixels = observation.get(aliases[key])
            if pixels is None:
                pixels = observation.get("images", {}).get(key)
            pixels = np.asarray(pixels)
            if pixels.ndim == 3 and pixels.shape[0] == 3 and pixels.shape[-1] != 3:
                pixels = pixels.transpose(1, 2, 0)
            if pixels.ndim != 3 or pixels.shape[-1] != 3 or pixels.dtype != np.uint8:
                raise ValueError(f"{key} camera must contain uint8 RGB pixels")
            images[key] = Image.fromarray(pixels)
        state = observation.get("observation.state", observation.get("state"))
        instruction = observation["prompt"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Policy inference requires a non-empty language prompt")
        return {"actions": self.predict(images if len(keys) > 1 else images["cam_high"], instruction, state)}
