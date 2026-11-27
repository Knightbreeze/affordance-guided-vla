"""Shared affordance distillation and OpenVLA/OFT action objectives.

The OFT L1 recipe follows https://github.com/moojink/openvla-oft:
zero action embeddings, bidirectional parallel chunk prediction and a residual MLP.
Robot dimensions and chunk length are explicit rather than global constants.
"""

import math

import torch
from torch import nn
from torch.nn import functional
from torch.utils.checkpoint import checkpoint

from .attention import bidirectional_attention_mask
from .attention import validate_oft_backbone


class AlignmentProjector(nn.Module):
    def __init__(self, student_dim, teacher_dim=256):
        super().__init__()
        # LayerNorm + two-layer MLP, the projector design of AffordVLA
        self.net = nn.Sequential(
            nn.LayerNorm(student_dim),
            nn.Linear(student_dim, 4 * teacher_dim),
            nn.GELU(),
            nn.Linear(4 * teacher_dim, teacher_dim),
        )
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, student, teacher):
        if teacher.ndim != 4 or teacher.shape[0] != student.shape[0] or not torch.isfinite(teacher).all():
            raise ValueError("Teacher features must be finite [B,C,H,W]")
        side = math.isqrt(student.shape[1])
        if side * side != student.shape[1]:
            raise ValueError("Visual tokens must form a square grid")
        target = functional.interpolate(
            teacher.detach().float(),
            size=(side, side),
            mode="bilinear",
            align_corners=True,
        )
        target = target.flatten(2).transpose(1, 2)
        projected = self.net(student.float())
        if projected.shape != target.shape:
            raise ValueError("Projected student and teacher feature shapes differ")
        return (1 - functional.cosine_similarity(projected.float(), target.float(), dim=-1)).mean()


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.ReLU())

    def forward(self, inputs):
        return inputs + self.ffn(inputs)


class OFTActionHead(nn.Module):
    def __init__(self, student_dim, action_dim, chunk_size, hidden_dim=4096):
        super().__init__()
        self.action_dim, self.chunk_size, self.student_dim = action_dim, chunk_size, student_dim
        input_dim = student_dim * action_dim
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            ResidualBlock(hidden_dim),
            ResidualBlock(hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, hidden):
        if hidden.ndim != 3 or hidden.shape[1:] != (self.chunk_size * self.action_dim, self.student_dim):
            raise ValueError("OFT head requires [batch, chunk_size * action_dim, student_dim] hidden states")
        return self.net(hidden.reshape(hidden.shape[0], self.chunk_size, -1).float())


def base_model(backbone):
    return backbone.get_base_model() if hasattr(backbone, "get_base_model") else backbone


class AffordOpenVLA(nn.Module):
    def __init__(
        self,
        backbone,
        variant="openvla",
        action_dim=14,
        chunk_size=1,
        align_layer=16,
        align_coeff=0.5,
        head_width=4096,
        num_images=1,
    ):
        super().__init__()
        if variant not in ("openvla", "oft") or action_dim < 1 or chunk_size < 1 or align_coeff < 0:
            raise ValueError("Invalid model configuration")
        if variant == "openvla" and chunk_size != 1:
            raise ValueError("Original OpenVLA uses chunk_size=1")
        if num_images not in (1, 3) or (variant != "oft" and num_images != 1):
            raise ValueError("Use one camera, or three cameras for OFT")
        self.num_images = num_images
        # Recompute each complete view during backward instead of retaining all
        # three vision graphs alongside the language model. The full batch is
        # still processed in every call; this does not introduce microbatches.
        self.vision_gradient_checkpointing = True
        native = base_model(backbone)
        if variant == "oft":
            validate_oft_backbone(native)
        if not 1 <= align_layer <= native.config.text_config.num_hidden_layers:
            raise ValueError("align_layer is a one-based Llama transformer layer number")
        self.backbone, self.variant = backbone, variant
        self.action_dim, self.chunk_size = action_dim, chunk_size
        self.align_layer, self.align_coeff = align_layer, align_coeff
        width = native.config.text_config.hidden_size
        self.align_projector = AlignmentProjector(width)
        self.action_head = OFTActionHead(width, action_dim, chunk_size, head_width) if variant == "oft" else None
        if align_coeff == 0:
            self.align_projector.requires_grad_(requires_grad=False)

    def _project_view(self, pixels):
        native = base_model(self.backbone)
        return native.projector(native.vision_backbone(pixels))

    def _encode_view(self, pixels):
        if self.training and torch.is_grad_enabled() and self.vision_gradient_checkpointing:
            # Image inputs need not require gradients: non-reentrant checkpoint
            # preserves gradients for vision/projector LoRA parameters as well.
            return checkpoint(self._project_view, pixels, use_reentrant=False, preserve_rng_state=True)
        return self._project_view(pixels)

    def _oft_forward(self, batch):
        native = base_model(self.backbone)
        embeddings = native.get_input_embeddings()(batch["input_ids"])
        count = self.chunk_size * self.action_dim
        positions = torch.arange(batch["input_ids"].shape[1], device=embeddings.device)[None]
        start = batch["action_start"][:, None]
        action_mask = (positions >= start) & (positions < start + count)
        if not torch.all(action_mask.sum(1) == count):
            raise ValueError("OFT batch is missing action slots")
        if torch.any(start < 1) or torch.any(start + count >= batch["attention_mask"].sum(dim=1, keepdim=True)):
            raise ValueError("OFT requires a prompt, all action slots and a trailing EOS before right padding")
        embeddings = embeddings.masked_fill(action_mask[..., None], 0)
        pixels = batch["pixel_values"]
        if self.num_images == 1:
            if pixels.ndim != 4:
                raise ValueError("Single-camera pixels must be [B,C,H,W]")
            patches = self._encode_view(pixels)
        else:
            if pixels.ndim != 5 or pixels.shape[1] != self.num_images:
                raise ValueError("Three-camera pixels must be [B,3,C,H,W], ordered head/left/right")
            # Shared vision weights; concatenate spatial tokens in head/left/right order,
            # matching the official OFT multi-image construction.
            patches = torch.cat(
                [self._encode_view(pixels[:, index]) for index in range(self.num_images)], dim=1
            )
        patch_count = patches.shape[1]
        multimodal = torch.cat((embeddings[:, :1], patches, embeddings[:, 1:]), dim=1)
        attention = batch["attention_mask"]
        visual_attention = torch.ones(patches.shape[:2], dtype=attention.dtype, device=attention.device)
        attention = torch.cat((attention[:, :1], visual_attention, attention[:, 1:]), dim=1)
        # Full-size binary mask overrides HF 4.40.1's causal mask. This matches
        # the official OFT fork's padding-only attention (including future tokens).
        attention = bidirectional_attention_mask(attention)
        # Use the Llama transformer directly: OFT L1 needs hidden states, not vocabulary logits.
        output = native.language_model.model(
            inputs_embeds=multimodal,
            attention_mask=attention,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        # As in the official OFT trainer, use the positions that predict each action token.
        indices = start + patch_count - 1 + torch.arange(count, device=embeddings.device)[None]
        hidden = output.last_hidden_state.gather(1, indices[..., None].expand(-1, -1, embeddings.shape[-1]))
        return self.action_head(hidden), output.hidden_states, patch_count

    def forward(self, batch):
        if self.variant == "openvla":
            output = self.backbone(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                pixel_values=batch["pixel_values"],
                labels=batch["labels"],
                output_hidden_states=True,
                output_projector_features=True,
                use_cache=False,
                return_dict=True,
            )
            action_loss = output.loss
            hidden_states = output.hidden_states
            patch_count = output.projector_features.shape[1]
            predictions = None
        else:
            predictions, hidden_states, patch_count = self._oft_forward(batch)
            per_step = (predictions.float() - batch["actions"].float()).abs().mean(-1)
            valid = batch["action_valid"].bool()
            if not valid.any():
                raise ValueError("No valid action targets")
            action_loss = per_step[valid].mean()
        # Both model paths insert the visual patch sequence after BOS.
        # SAM3 cache corresponds to the head view only. Wrist tokens still participate
        # in all bidirectional transformer layers and action prediction.
        visual = hidden_states[self.align_layer][:, 1 : 1 + patch_count // self.num_images]
        align_loss = action_loss.new_zeros(())
        if self.align_coeff:
            if "teacher_features" not in batch:
                raise ValueError("Teacher features are required when align_coeff > 0")
            align_loss = self.align_projector(visual, batch["teacher_features"])
        return {
            "loss": action_loss + self.align_coeff * align_loss,
            "action_loss": action_loss,
            "align_loss": align_loss,
            "actions": predictions,
        }

    @torch.no_grad()
    def predict_normalized(self, batch, *, force_action_length=False):
        if self.variant == "oft":
            return self._oft_forward(batch)[0].float().cpu().numpy()
        native = base_model(self.backbone)
        generated = native.generate(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            pixel_values=batch["pixel_values"],
            max_new_tokens=self.action_dim,
            min_new_tokens=self.action_dim if force_action_length else 0,
            do_sample=False,
        )
        if generated.shape[1] - batch["input_ids"].shape[1] != self.action_dim:
            raise ValueError("OpenVLA stopped before predicting a complete robot action")
        # Original OpenVLA uses tokenizer vocab_size, excluding padded vocabulary entries.
        ids = generated[0, -self.action_dim :].cpu().numpy()
        centers = (native.bins[:-1] + native.bins[1:]) / 2
        indices = (native.vocab_size - ids - 1).clip(0, len(centers) - 1)
        return centers[indices][None, None]
