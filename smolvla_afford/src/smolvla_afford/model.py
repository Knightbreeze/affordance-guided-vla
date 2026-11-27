"""Strict offline construction from official weights, with explicit trainable scope."""

from pathlib import Path

import torch
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import load_model
from torch import Tensor, nn

from .alignment import IntermediateVisualCapture, SpatialAlignment


def build_policy(checkpoint: str | Path, vlm_assets: str | Path) -> SmolVLAPolicy:
    """Load all VLA weights strictly; do not download or reload separate base-VLM weights."""
    checkpoint, vlm_assets = Path(checkpoint), Path(vlm_assets)
    if not (checkpoint / "model.safetensors").is_file() or not (vlm_assets / "config.json").is_file():
        raise FileNotFoundError(
            f"Expected {checkpoint}/model.safetensors (lerobot/smolvla_robotwin) and "
            f"{vlm_assets}/config.json (SmolVLM2-500M-Video-Instruct)"
        )
    config = SmolVLAConfig.from_pretrained(checkpoint, local_files_only=True)
    config.device = "cpu"
    config.vlm_model_name = str(vlm_assets)
    config.load_vlm_weights = False
    config.freeze_vision_encoder = True
    config.train_expert_only = False
    config.train_state_proj = True
    config.use_peft = False  # We inject explicit backbone targets, not upstream expert-only PEFT defaults.
    config.compile_model = False
    if config.num_vlm_layers != 16 or config.chunk_size != 50 or config.add_image_special_tokens:
        raise ValueError("Unexpected upstream architecture or visual-token layout")
    if len(config.image_features) != 3 or config.action_feature.shape != (14,):
        # Draccus versions may deserialize the shape as a list.
        if len(config.image_features) != 3 or list(config.action_feature.shape) != [14]:
            raise ValueError("Expected three cameras and 14-dimensional actions")
    policy = SmolVLAPolicy(config)
    missing, unexpected = load_model(policy, str(checkpoint / "model.safetensors"), strict=True)
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing}, unexpected={unexpected}")
    return policy


def add_backbone_lora(
    policy: SmolVLAPolicy, rank: int = 16, alpha: int = 32, dropout: float = 0.05, layers=tuple(range(10))
):
    """Adapt q/k/v/o of the given VLM layers (default 0..9); fully train expert and state/action projections."""
    policy.requires_grad_(False)
    target_modules = [
        f"model.text_model.layers.{layer}.self_attn.{projection}_proj"
        for layer in layers
        for projection in ("q", "k", "v", "o")
    ]
    vlm = policy.model.vlm_with_expert.vlm
    available = dict(vlm.named_modules())
    absent = set(target_modules) - available.keys()
    if absent:
        raise ValueError(f"Backbone LoRA targets missing: {sorted(absent)}")
    inject_adapter_in_model(
        LoraConfig(
            r=rank, lora_alpha=alpha, lora_dropout=dropout, bias="none", target_modules=target_modules
        ),
        vlm,
    )
    policy.model.vlm_with_expert.lm_expert.requires_grad_(True)
    for name in (
        "state_proj",
        "action_in_proj",
        "action_out_proj",
        "action_time_mlp_in",
        "action_time_mlp_out",
    ):
        getattr(policy.model, name).requires_grad_(True)
    adapters = [n for n, p in vlm.named_parameters() if p.requires_grad]
    if len(adapters) != 2 * len(target_modules) or any("lora_" not in n for n in adapters):  # lora_A + lora_B
        raise RuntimeError(f"Unexpected trainable VLM scope: {adapters}")
    return target_modules


class SmolVLAAfford(nn.Module):
    """Matched policy and training-only head; coefficient zero is the baseline.

    Teacher features must be independently produced from the SAME primary RGB
    frame with its stage prompt. This module never loads a teacher or feeds
    teacher features into the action prediction path.
    """

    def __init__(self, policy: SmolVLAPolicy, align_coeff: float, align_layer_index: int = 11):
        super().__init__()
        if align_coeff < 0:
            raise ValueError("align_coeff must be nonnegative")
        self.policy = policy
        self.align_coeff = align_coeff
        self.alignment = SpatialAlignment(policy.model.vlm_with_expert.config.text_config.hidden_size)
        self.alignment.requires_grad_(align_coeff > 0)
        self.capture = IntermediateVisualCapture(policy.model.vlm_with_expert, align_layer_index)

    def forward(self, batch: dict[str, Tensor], teacher_features: Tensor | None = None, **kwargs):
        if self.align_coeff > 0:
            if teacher_features is None:
                raise ValueError("Afford training requires matched teacher features")
            for key in self.policy.config.image_features:
                if key not in batch or batch[key].shape[-2] != batch[key].shape[-1]:
                    raise ValueError("Current alignment geometry requires three square camera images")
            self.capture.begin()
        try:
            action_loss, metrics = self.policy(batch, **kwargs)
            if self.align_coeff > 0:
                visual = self.capture.end(camera_index=0)
                alignment_loss = self.alignment(visual, teacher_features)
            else:
                alignment_loss = action_loss.new_zeros(())
        finally:
            self.capture.clear()
        total = action_loss + self.align_coeff * alignment_loss
        return total, {
            **metrics,
            "action_loss": action_loss.detach().item(),
            "alignment_loss": alignment_loss.detach().item(),
            "total_loss": total.detach().item(),
        }

    @torch.no_grad()
    def predict_action_chunk(self, batch, **kwargs):
        """Unmodified upstream teacher-free inference."""
        return self.policy.predict_action_chunk(batch, **kwargs)

    def trainable_manifest(self):
        return {
            name: {"shape": list(p.shape), "numel": p.numel()}
            for name, p in self.named_parameters()
            if p.requires_grad
        }


def build_from_recipe(recipe: dict) -> SmolVLAAfford:
    """Construct either matched variant from one of the explicit project recipes."""
    if recipe["model"]["precision"] != "bf16_autocast_fp32_trainable_parameters":
        raise ValueError("Expected BF16 autocast with FP32 trainable parameters")
    lora, alignment = recipe["lora"], recipe["alignment"]
    # LoRA covers every VLM layer up to and including the aligned one, so the alignment loss can update them.
    if lora["layers"] != list(range(alignment["layer_index"] + 1)):
        raise ValueError("LoRA layers must be 0..layer_index")
    if lora["targets"] != ["q_proj", "k_proj", "v_proj", "o_proj"]:
        raise ValueError("Only attention q/k/v/o LoRA is supported")
    if alignment["camera"] != "observation.images.camera1":
        raise ValueError("Alignment uses the main camera (camera1)")
    if recipe["model"]["gripper_postprocess"] != "none":
        raise ValueError("Gripper binarization is not part of this experiment")
    expected_coefficient = {"smolvla": 0.0, "smolvla_afford": 0.5}[recipe["variant"]]
    if alignment["coefficient"] != expected_coefficient:
        raise ValueError("Variant and alignment coefficient do not match")
    policy = build_policy(recipe["checkpoint"], recipe["vlm_assets"])
    if policy.config.num_steps != recipe["model"]["denoising_steps"]:
        raise ValueError("Recipe changed the checkpoint's denoising protocol")
    add_backbone_lora(policy, lora["rank"], lora["alpha"], lora["dropout"], lora["layers"])
    model = SmolVLAAfford(policy, alignment["coefficient"], alignment["layer_index"])
    # HF submodels inherit BF16 from the checkpoint config. Keep frozen weights
    # unchanged, but use FP32 trainable weights before constructing an optimizer.
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.to(torch.float32)
    return model
