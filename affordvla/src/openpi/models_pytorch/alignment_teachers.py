"""Frozen image teachers used only to produce feature-alignment targets."""

from pathlib import Path

import torch
from torch import nn


class FrozenDinoV2Teacher(nn.Module):
    """DINOv2 ViT-B/14 patch descriptors from an offline local checkpoint.

    The input is RGB ``[B, 3, H, W]`` in ``[0, 1]``. Only ImageNet channel
    normalization is applied: no resize or center crop changes the image
    geometry. The output is ``[B, (H / 14) * (W / 14), 768]`` in raster order,
    using the final layer-normalized hidden states with the CLS token removed.
    Spatial positional encoding and pooling belong to the alignment module,
    just as they do for the SAM3 teacher.
    """

    def __init__(self, checkpoint_path: str | Path, device: str | torch.device):
        super().__init__()
        from transformers import Dinov2Model

        checkpoint_path = Path(checkpoint_path).expanduser()
        if not checkpoint_path.is_dir():
            raise FileNotFoundError(f"DINOv2 checkpoint directory does not exist: {checkpoint_path}")
        self.checkpoint_path = str(checkpoint_path.resolve())
        self.model, self.loading_info = Dinov2Model.from_pretrained(
            self.checkpoint_path, local_files_only=True, use_safetensors=True, output_loading_info=True
        )
        loading_errors = {
            key: self.loading_info[key]
            for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            if self.loading_info.get(key)
        }
        if loading_errors:
            raise ValueError(f"DINOv2 checkpoint did not load exactly: {loading_errors}")
        self.patch_size = self.model.config.patch_size
        self.feature_dim = self.model.config.hidden_size
        if self.patch_size != 14 or self.feature_dim != 768:
            raise ValueError(
                "Expected DINOv2 ViT-B/14 (patch_size=14, hidden_size=768), "
                f"got patch_size={self.patch_size}, hidden_size={self.feature_dim}"
            )

        # Keep stored weights in FP32; CUDA autocast supplies BF16 compute.
        self.model.to(device=torch.device(device), dtype=torch.float32)
        self.register_buffer(
            "image_mean", torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std", torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1),
            persistent=False,
        )
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        """A teacher stays in evaluation mode even if a caller requests training."""
        return super().train(False)

    def preprocess_images(self, images_01: torch.Tensor) -> torch.Tensor:
        """ImageNet-normalize RGB [0, 1] tensors without cropping or resizing."""
        if images_01.ndim != 4 or images_01.shape[1] != 3:
            raise ValueError(f"Expected RGB images [B, 3, H, W], got {tuple(images_01.shape)}")
        if not images_01.is_floating_point():
            raise TypeError("DINOv2 inputs must be floating-point RGB images in [0, 1]")
        height, width = images_01.shape[-2:]
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(f"Image dimensions {height}x{width} must be divisible by {self.patch_size}")
        device = self.image_mean.device
        pixels = images_01.to(device=device, dtype=torch.float32)
        return (pixels - self.image_mean) / self.image_std

    @torch.no_grad()
    def extract_features(self, images_01: torch.Tensor) -> torch.Tensor:
        """Return frozen patch targets, excluding CLS, without changing geometry."""
        pixels = self.preprocess_images(images_01)
        height, width = pixels.shape[-2:]
        device = pixels.device
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            hidden = self.model(pixel_values=pixels, return_dict=True).last_hidden_state
        expected_tokens = (height // self.patch_size) * (width // self.patch_size)
        if hidden.shape[1:] != (expected_tokens + 1, self.feature_dim):
            raise ValueError(
                f"Unexpected DINOv2 hidden state {tuple(hidden.shape)} for a {height}x{width} image"
            )
        return hidden[:, 1:, :].detach()


class FrozenSigLIPTeacher(nn.Module):
    """Frozen SigLIP ViT-B/16 image patch targets from a local checkpoint.

    Uses google/siglip-base-patch16-224's vision encoder, independently of
    the student's own vision tower. Input is already-resized RGB [0, 1] at
    224x224. SigLIP normalization maps it to [-1, 1], without another resize
    or crop. The final post-layer-normalized tokens are [B, 196, 768].
    SigLIP has no CLS token: every token is retained, and pooled/text outputs
    are never used as alignment targets.
    """

    def __init__(self, checkpoint_path: str | Path, device: str | torch.device):
        super().__init__()
        from transformers import SiglipVisionConfig, SiglipVisionModel

        checkpoint_path = Path(checkpoint_path).expanduser()
        if not checkpoint_path.is_dir():
            raise FileNotFoundError(f"SigLIP checkpoint directory does not exist: {checkpoint_path}")
        self.checkpoint_path = str(checkpoint_path.resolve())
        vision_config = SiglipVisionConfig.from_pretrained(self.checkpoint_path, local_files_only=True)
        expected = {"patch_size": 16, "hidden_size": 768, "image_size": 224,
                    "num_hidden_layers": 12, "num_attention_heads": 12}
        actual = {key: getattr(vision_config, key) for key in expected}
        if actual != expected:
            raise ValueError(f"Expected SigLIP ViT-B/16 at 224x224, got {actual}")
        self.model, self.loading_info = SiglipVisionModel.from_pretrained(
            self.checkpoint_path, config=vision_config, local_files_only=True,
            use_safetensors=True, output_loading_info=True,
        )
        # Google's checkpoint includes a text tower and logit calibration
        # parameters. Ignore only these known non-vision keys. A missing,
        # mismatched or unexpected vision tensor must never pass silently.
        unexpected = [
            key for key in self.loading_info.get("unexpected_keys", [])
            if not (key.startswith("text_model.") or key in {"logit_scale", "logit_bias"})
        ]
        errors = {
            key: self.loading_info[key]
            for key in ("missing_keys", "mismatched_keys", "error_msgs")
            if self.loading_info.get(key)
        }
        if unexpected:
            errors["unexpected_vision_keys"] = unexpected
        if errors:
            raise ValueError(f"SigLIP vision checkpoint did not load exactly: {errors}")
        self.patch_size = vision_config.patch_size
        self.feature_dim = vision_config.hidden_size
        self.image_size = vision_config.image_size
        self.model.to(device=torch.device(device), dtype=torch.float32)
        self.register_buffer(
            "image_mean", torch.full((1, 3, 1, 1), 0.5, device=device), persistent=False
        )
        self.register_buffer(
            "image_std", torch.full((1, 3, 1, 1), 0.5, device=device), persistent=False
        )
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        """Keep the teacher deterministic and frozen during student training."""
        return super().train(False)

    def preprocess_images(self, images_01: torch.Tensor) -> torch.Tensor:
        if images_01.ndim != 4 or images_01.shape[1] != 3:
            raise ValueError(f"Expected RGB images [B, 3, H, W], got {tuple(images_01.shape)}")
        if not images_01.is_floating_point():
            raise TypeError("SigLIP inputs must be floating-point RGB images in [0, 1]")
        if tuple(images_01.shape[-2:]) != (self.image_size, self.image_size):
            raise ValueError(f"SigLIP expects {self.image_size}x{self.image_size} input without another resize")
        pixels = images_01.to(device=self.image_mean.device, dtype=torch.float32)
        return (pixels - self.image_mean) / self.image_std

    @torch.no_grad()
    def extract_features(self, images_01: torch.Tensor) -> torch.Tensor:
        pixels = self.preprocess_images(images_01)
        device = pixels.device
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            hidden = self.model(pixel_values=pixels, return_dict=True).last_hidden_state
        expected_tokens = (self.image_size // self.patch_size) ** 2
        if hidden.shape[1:] != (expected_tokens, self.feature_dim):
            raise ValueError(f"Unexpected SigLIP patch features: {tuple(hidden.shape)}")
        return hidden.detach()
