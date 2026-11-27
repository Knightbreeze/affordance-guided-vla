"""Frozen native SAM3 encoder memory under a fixed, user-approved object noun."""

from pathlib import Path

import torch
from torch import nn
from torchvision.transforms import ToPILImage


class FrozenNativeSam3Teacher(nn.Module):
    """Extract native image memory before detection/mask decoding.

    No dataset affordance text enters this class. SAM3 parameters stay frozen.
    CPU/config checks do not establish GPU numerical equivalence or memory use;
    those must be checked against native forward_grounding before full training.
    """

    feature_dim = 256
    resolution = 1008
    grid_size = (72, 72)

    def __init__(self, checkpoint_path, device, prompt, micro_batch_size=1):
        super().__init__()
        if prompt not in {"hammer", "bread", "can"}:
            raise ValueError("Native SAM3 requires an approved fixed object noun")
        if not isinstance(micro_batch_size, int) or micro_batch_size < 1:
            raise ValueError("micro_batch_size must be a positive integer")
        checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.prompt = prompt
        self.micro_batch_size = micro_batch_size
        self.checkpoint_path = str(checkpoint_path)
        self.device = torch.device(device)
        root = Path(__file__).resolve().parents[3]
        # Load every active native detector parameter. The published checkpoint
        # also contains the optional interactive SAM2 neck, disabled here.
        self.model = build_sam3_image_model(
            checkpoint_path=None, device="cpu", mode="sam3", load_from_HF=False,
            enable_inst_interactivity=False, eval_mode=True,
            bpe_path=str(root / "src/sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
        )
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        detector = {
            key.removeprefix("detector."): value
            for key, value in state.items() if key.startswith("detector.")
        }
        if not detector:
            raise ValueError("Expected the native SAM3 checkpoint's detector.* weights")
        active_keys = set(self.model.state_dict())
        optional_prefix = "backbone.vision_backbone.sam2_convs."
        excluded = sorted(
            key for key in detector
            if key.startswith(optional_prefix) and key not in active_keys
        )
        if self.model.backbone.vision_backbone.sam2_convs is not None:
            raise AssertionError("Native text teacher must not enable the interactive SAM2 neck")
        for key in excluded:
            del detector[key]
        # All other unexpected keys, missing parameters, and shape mismatches
        # remain fatal; do not fall back to unrestricted strict=False loading.
        self.model.load_state_dict(detector, strict=True)
        self.checkpoint_load_info = {
            "strict_active_detector_load": True,
            "active_tensor_count": len(active_keys),
            "excluded_disabled_interactive_neck_keys": excluded,
        }
        del state, detector
        # Preserve complex RoPE buffers. Use autocast only during forward.
        self.model.to(device=self.device).eval().requires_grad_(False)
        self.processor = Sam3Processor(self.model, resolution=self.resolution, device=str(self.device))
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def extract_features(self, images_01):
        """RGB [B,3,224,224] in [0,1] -> detached [B,5184,256] image tokens."""
        if images_01.ndim != 4 or tuple(images_01.shape[1:]) != (3, 224, 224):
            raise ValueError(f"Expected RGB [B,3,224,224], got {tuple(images_01.shape)}")
        if images_01.shape[0] == 0 or not images_01.is_floating_point():
            raise ValueError("Expected nonempty floating-point RGB images")
        if not torch.isfinite(images_01).all() or images_01.min() < 0 or images_01.max() > 1:
            raise ValueError("Expected finite RGB values in [0,1]")
        from sam3.model.data_misc import FindStage

        outputs = []
        to_pil = ToPILImage()
        for batch in images_01.split(self.micro_batch_size):
            images = [to_pil(image.float().cpu()) for image in batch]
            count = len(images)
            # Native processor uses inference_mode; the outer no_grad context
            # keeps the returned detached targets usable by autograd loss code.
            with torch.autocast(self.device.type, dtype=torch.bfloat16,
                                enabled=self.device.type == "cuda"):
                state = self.processor.set_image_batch(images)
                backbone = state["backbone_out"]
                backbone.update(self.model.backbone.forward_text(
                    [self.prompt] * count, device=str(self.device)
                ))
                find_input = FindStage(
                    img_ids=torch.arange(count, device=self.device),
                    text_ids=torch.arange(count, device=self.device),
                    input_boxes=None, input_boxes_mask=None, input_boxes_label=None,
                    input_points=None, input_points_mask=None,
                )
                geometry = self.model._get_dummy_prompt(num_prompts=count)
                prompt, prompt_mask, backbone = self.model._encode_prompt(backbone, find_input, geometry)
                _, encoded, _ = self.model._run_encoder(backbone, find_input, prompt, prompt_mask)
                hidden = encoded["encoder_hidden_states"]
                expected = (self.grid_size[0] * self.grid_size[1], count, self.feature_dim)
                if tuple(hidden.shape) != expected:
                    raise ValueError(f"Unexpected native SAM3 memory {tuple(hidden.shape)} != {expected}")
                if not torch.isfinite(hidden).all():
                    raise FloatingPointError("Non-finite native SAM3 teacher features")
                outputs.append(hidden.transpose(0, 1).detach().clone())
                del state, backbone, encoded, hidden, prompt, prompt_mask, geometry
        return torch.cat(outputs, dim=0)
