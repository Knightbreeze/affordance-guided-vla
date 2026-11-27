"""Official OFT bidirectional attention without changing the OpenVLA dependency.

Upstream transformers-openvla-oft bc339d9 implements a padding-only SDPA mask
and disables causal attention. In stock Transformers 4.40.1, a full-size 4-D
binary mask replaces the causal mask, giving the same attention graph. Later
Transformers releases use a different 4-D mask convention: fail explicitly
instead of silently changing the model when the dependency is upgraded.
"""

import torch
from transformers.models.llama.modeling_llama import LlamaModel
from transformers.utils.versions import require_version


def validate_oft_backbone(native):
    require_version("transformers==4.40.1", "Use examples/openvla/requirements.txt for the OFT environment.")
    decoder = native.language_model.model
    if not isinstance(decoder, LlamaModel):
        raise TypeError("OFT requires the supported Transformers 4.40.1 LlamaModel")
    # FlashAttention2 takes a different mask representation and cannot use this path.
    if decoder.config._attn_implementation not in ("eager", "sdpa"):  # noqa: SLF001 - pinned HF interface
        raise ValueError("OFT requires eager or SDPA attention with the explicit bidirectional mask")


def bidirectional_attention_mask(attention):
    """Return [B,1,S,S] binary visibility; all queries see every non-pad key.

    Transformers 4.40.1 converts True to additive zero and False to dtype.min.
    Passing a complete matrix is essential: a 2-D padding mask preserves the
    stock causal graph, even when the attention implementation is SDPA.
    """
    if attention.ndim != 2 or not torch.all((attention == 0) | (attention == 1)):
        raise ValueError("OFT attention must be a binary [batch, sequence] padding mask")
    if not torch.all(attention.bool().any(dim=1)):
        raise ValueError("Each OFT sample must contain at least one non-padding token")
    return attention.bool()[:, None, None, :].expand(-1, 1, attention.shape[1], -1)
