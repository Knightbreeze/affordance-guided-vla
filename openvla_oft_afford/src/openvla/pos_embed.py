"""Fixed 2D sinusoidal positional encoding P added to the teacher target (scale 0.1).

Same construction as affordvla/src/openpi/models_pytorch/aff_align_utils.py, so OpenVLA-OFT and SmolVLA use
exactly the alignment target of AffordVLA: resize(Z_aff + P).
"""

import torch


def _sincos(embed_dim: int, pos: torch.Tensor, omega_0: float = 100) -> torch.Tensor:
    omega = torch.arange(embed_dim // 2, dtype=torch.double, device=pos.device)
    omega = 1.0 / omega_0 ** (omega / (embed_dim / 2.0))
    out = torch.einsum("m,d->md", pos.reshape(-1).double(), omega)
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1).float()


def _uv_grid(width: int, height: int, aspect_ratio: float, device) -> torch.Tensor:
    diag = (aspect_ratio**2 + 1.0) ** 0.5
    span_x, span_y = aspect_ratio / diag, 1.0 / diag
    xs = torch.linspace(-span_x * (width - 1) / width, span_x * (width - 1) / width, width, device=device)
    ys = torch.linspace(-span_y * (height - 1) / height, span_y * (height - 1) / height, height, device=device)
    uu, vv = torch.meshgrid(xs, ys, indexing="xy")
    return torch.stack((uu, vv), dim=-1)


def add_positional_encoding(features: torch.Tensor, ratio: float = 0.1, aspect_ratio: float = 1.0) -> torch.Tensor:
    """features: [B, C, H, W] teacher grid (72x72x256 for SAM3). Returns features + ratio * P."""
    batch, channels, height, width = features.shape
    grid = _uv_grid(width, height, aspect_ratio, features.device).reshape(-1, 2)
    pos = torch.cat([_sincos(channels // 2, grid[:, 0]), _sincos(channels // 2, grid[:, 1])], dim=-1)
    pos = pos.view(height, width, channels).permute(2, 0, 1)[None].to(features.dtype)
    return features + ratio * pos.expand(batch, -1, -1, -1)
