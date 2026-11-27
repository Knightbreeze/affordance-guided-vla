"""Spatial feature supervision; the teacher is never part of policy inference."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class SpatialAlignment(nn.Module):
    """Project visual tokens and compare matched square-image feature grids.

    Inputs: student [B,N,D] in raster order and frozen teacher [B,256,H,W].
    Both grids must describe the same square RGB frame and spatial transform.
    Non-square/letterboxed data require an explicit geometric mapping upstream.
    """

    def __init__(self, student_dim: int, teacher_dim: int = 256):
        super().__init__()
        self.teacher_dim = teacher_dim
        # LayerNorm + two-layer MLP, the projector design of AffordVLA
        self.projector = nn.Sequential(
            nn.LayerNorm(student_dim),
            nn.Linear(student_dim, 4 * teacher_dim),
            nn.GELU(),
            nn.Linear(4 * teacher_dim, teacher_dim),
        )

    def forward(self, student: Tensor, teacher: Tensor) -> Tensor:
        if student.ndim != 3 or teacher.ndim != 4:
            raise ValueError("Expected student [B,N,D] and teacher [B,C,H,W]")
        side = math.isqrt(student.shape[1])
        if side * side != student.shape[1] or teacher.shape[2] != teacher.shape[3]:
            raise ValueError("Alignment requires explicit square raster grids")
        if teacher.shape[:2] != (student.shape[0], self.teacher_dim):
            raise ValueError("Teacher batch or feature dimension mismatch")
        if not torch.isfinite(student).all() or not torch.isfinite(teacher).all():
            raise ValueError("Non-finite alignment features")
        target = (
            F.interpolate(teacher.detach().float(), size=(side, side), mode="bilinear", align_corners=True)
            .flatten(2)
            .transpose(1, 2)
        )
        projected = self.projector(student).float()
        return (1.0 - F.cosine_similarity(projected, target, dim=-1, eps=1e-8)).mean()


class IntermediateVisualCapture:
    """Capture a block's output at the next block's input normalization.

    Upstream SmolVLA calls sublayers manually, so a whole-block forward hook
    does not run. The next layer's input_layernorm pre-hook sees the previous
    complete residual output without modifying upstream math or detaching it.
    """

    def __init__(self, vlm_with_expert: nn.Module, layer_index: int):
        vlm = vlm_with_expert.get_vlm_model()
        if not 0 <= layer_index < len(vlm.text_model.layers) - 1:
            raise ValueError("Capture requires a following VLM layer")
        self.active = False
        self.hidden = None
        self.camera_tokens = []
        self.handles = [
            vlm.text_model.layers[layer_index + 1].input_layernorm.register_forward_pre_hook(self._capture),
            vlm.connector.register_forward_hook(self._camera_shape),
        ]

    def _capture(self, module, args):
        if self.active:
            if self.hidden is not None:
                raise RuntimeError(
                    "Unexpected repeated capture; gradient checkpointing needs explicit support"
                )
            self.hidden = args[0]

    def _camera_shape(self, module, args, output):
        if self.active:
            self.camera_tokens.append(output.shape[1])

    def begin(self):
        self.hidden = None
        self.camera_tokens = []
        self.active = True

    def end(self, camera_index: int = 0) -> Tensor:
        self.active = False
        if self.hidden is None or len(self.camera_tokens) != 3:
            raise RuntimeError("Expected one captured prefix and three camera token sequences")
        start = sum(self.camera_tokens[:camera_index])
        result = self.hidden[:, start : start + self.camera_tokens[camera_index]]
        self.hidden = None
        return result

    def clear(self):
        self.active = False
        self.hidden = None
        self.camera_tokens = []
