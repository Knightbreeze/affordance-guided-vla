import logging
import math
import time as time_model

import torch
from torch import Tensor
from torch import nn
import torch.nn.functional as F  # noqa: N812
from torchvision.transforms import ToPILImage

import openpi.models.gemma as _gemma
from openpi.models_pytorch.aff_align_utils import custom_pooling
from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel
import openpi.models_pytorch.preprocessing_pytorch as _preprocessing
from openpi.models_pytorch.projectors import CrossAttentionAlignProjector


def get_safe_dtype(target_dtype, device_type):
    """Get a safe dtype for the given device type."""
    if device_type == "cpu":
        # CPU doesn't support bfloat16, use float32 instead
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype


def create_sinusoidal_pos_embedding(
    time: torch.tensor, dimension: int, min_period: float, max_period: float, device="cpu"
) -> Tensor:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")

    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")

    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction

    # Compute the outer product
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def sample_beta(alpha, beta, bsize, device):
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    dist = torch.distributions.Beta(alpha_t, beta_t)
    return dist.sample((bsize,))


def make_att_2d_masks(pad_masks, att_masks):
    """Copied from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` int[B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: int32[B, N] mask that's 1 where previous tokens cannot depend on
        it and 0 where it shares the same attention mask as the previous token.
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)

    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


class PI0Pytorch(nn.Module):
    def __init__(self, config, extra_config=None):
        super().__init__()
        self.config = config
        self.pi05 = config.pi05
        self.alignment_teacher = getattr(extra_config, "alignment_teacher", "sam3")
        if self.alignment_teacher not in ("sam3", "sam3_raw", "sam3_native", "dinov2", "siglip"):
            raise ValueError(f"Unknown alignment teacher: {self.alignment_teacher}")

        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)

        self.VLA_LLM_dim = paligemma_config.width  # 2048

        torch.cuda.empty_cache()
        logging.info("Initializing PaliGemmaWithExpertModel... (This may take a while)")
        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            use_adarms=[False, True] if self.pi05 else [False, False],
            precision=config.dtype,
        )
        logging.info("PaliGemmaWithExpertModel initialized.")

        self.action_in_proj = nn.Linear(32, action_expert_config.width)
        self.action_out_proj = nn.Linear(action_expert_config.width, 32)

        if self.pi05:
            self.time_mlp_in = nn.Linear(action_expert_config.width, action_expert_config.width)
            self.time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)
        else:
            self.state_proj = nn.Linear(32, action_expert_config.width)
            self.action_time_mlp_in = nn.Linear(2 * action_expert_config.width, action_expert_config.width)
            self.action_time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)

        torch.set_float32_matmul_precision("high")
        self.sample_actions = torch.compile(self.sample_actions, mode="max-autotune")

        # Initialize gradient checkpointing flag
        self.gradient_checkpointing_enabled = False

        # extra_config for AffordanceSegment alignment
        if extra_config is not None:
            self.aff_input_image_key = extra_config.aff_input_image_key
            self.vla_layers_align = extra_config.vla_layers_align
            self.aff_layers_align = extra_config.aff_layers_align
            self.use_cross_attn_align = False

            if self.use_cross_attn_align:
                # cross-attn align
                self.cross_attn_align_loss = CrossAttentionAlignProjector(
                    num_heads=getattr(extra_config, "align_num_heads", 8),
                    loss_type=getattr(extra_config, "align_loss_type", "mse"),
                    dropout=getattr(extra_config, "align_dropout", 0.1),
                )
            else:
                # MLP
                self.pooling_func = extra_config.pooling_func
                self.use_aff_pe = extra_config.use_aff_pe

        msg = "transformers_replace is not installed correctly. Please install it with `uv pip install transformers==4.53.2` and `cp -r ./src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/`."
        try:
            from transformers.models.siglip import check

            if not check.check_whether_transformers_replace_is_installed_correctly():
                raise ValueError(msg)
        except ImportError:
            raise ValueError(msg) from None

    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for memory optimization."""
        self.gradient_checkpointing_enabled = True
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = True
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = True
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = True

        logging.info("Enabled gradient checkpointing for PI0Pytorch model")

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing_enabled = False
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = False
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = False
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = False

        logging.info("Disabled gradient checkpointing for PI0Pytorch model")

    def is_gradient_checkpointing_enabled(self):
        """Check if gradient checkpointing is enabled."""
        return self.gradient_checkpointing_enabled

    def _apply_checkpoint(self, func, *args, **kwargs):
        """Helper method to apply gradient checkpointing if enabled."""
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    def _prepare_attention_masks_4d(self, att_2d_masks):
        """Helper method to prepare 4D attention masks for transformer."""
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, -2.3819763e38)

    def _preprocess_observation(self, observation, *, train=True, save_original=False):
        """Helper method to preprocess observation."""
        observation = _preprocessing.preprocess_observation_pytorch(
            observation, train=train, save_original=save_original
        )
        return (
            list(observation.images.values()),
            observation.original_images if save_original else None,
            list(observation.image_masks.values()),
            observation.tokenized_prompt,
            observation.tokenized_prompt_mask,
            observation.state,
        )

    def sample_noise(self, shape, device):
        return torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )

    def sample_time(self, bsize, device):
        time_beta = sample_beta(1.5, 1.0, bsize, device)
        time = time_beta * 0.999 + 0.001
        return time.to(dtype=torch.float32, device=device)

    def embed_prefix(
        self, images, img_masks, lang_tokens, lang_masks
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer to prepare
        for PaliGemma transformer processing.
        """
        embs = []
        pad_masks = []
        att_masks = []

        # Process images
        for img, img_mask in zip(images, img_masks, strict=True):

            def image_embed_func(img):
                return self.paligemma_with_expert.embed_image(img)

            img_emb = self._apply_checkpoint(image_embed_func, img)

            bsize, num_img_embs = img_emb.shape[:2]

            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))

            # Create attention masks so that image tokens attend to each other
            att_masks += [0] * num_img_embs

        img_len = len(att_masks)

        # Process language tokens
        def lang_embed_func(lang_tokens):
            lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
            lang_emb_dim = lang_emb.shape[-1]
            return lang_emb * math.sqrt(lang_emb_dim)

        lang_emb = self._apply_checkpoint(lang_embed_func, lang_tokens)

        embs.append(lang_emb)
        pad_masks.append(lang_masks)

        # full attention between image and language inputs
        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)

        # Get batch size from the first dimension of the concatenated tensors
        bsize = pad_masks.shape[0]
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks, img_len

    def embed_suffix(self, state, noisy_actions, timestep):
        """Embed state, noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        if not self.pi05:
            if self.state_proj.weight.dtype == torch.float32:
                state = state.to(torch.float32)

            # Embed state
            def state_proj_func(state):
                return self.state_proj(state)

            state_emb = self._apply_checkpoint(state_proj_func, state)

            embs.append(state_emb[:, None, :])
            bsize = state_emb.shape[0]
            device = state_emb.device

            state_mask = torch.ones(bsize, 1, dtype=torch.bool, device=device)
            pad_masks.append(state_mask)

            # Set attention masks so that image and language inputs do not attend to state or actions
            att_masks += [1]

        # Embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0, device=timestep.device
        )
        time_emb = time_emb.type(dtype=timestep.dtype)

        # Fuse timestep + action information using an MLP
        def action_proj_func(noisy_actions):
            return self.action_in_proj(noisy_actions)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)

        if not self.pi05:
            time_emb = time_emb[:, None, :].expand_as(action_emb)
            action_time_emb = torch.cat([action_emb, time_emb], dim=2)

            # Apply MLP layers
            def mlp_func(action_time_emb):
                x = self.action_time_mlp_in(action_time_emb)
                x = F.silu(x)  # swish == silu
                return self.action_time_mlp_out(x)

            action_time_emb = self._apply_checkpoint(mlp_func, action_time_emb)
            adarms_cond = None
        else:
            # time MLP (for adaRMS)
            def time_mlp_func(time_emb):
                x = self.time_mlp_in(time_emb)
                x = F.silu(x)  # swish == silu
                x = self.time_mlp_out(x)
                return F.silu(x)

            time_emb = self._apply_checkpoint(time_mlp_func, time_emb)
            action_time_emb = action_emb
            adarms_cond = time_emb

        # Add to input tokens
        embs.append(action_time_emb)

        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=timestep.device)
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        att_masks += [1] + ([0] * (self.config.action_horizon - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks, adarms_cond

    @torch.no_grad()
    def _compute_dinov2_features(self, original_images, teacher, reference=None):
        """Share the exact DINO target transformation between cache and online paths.

        ``original_images`` contains the unaugmented student RGB input in
        [-1, 1]. For the 224x224 training images, ViT-B/14 emits a 16x16 patch
        grid. The existing spatial encoding and pooling then produce
        [B, 256, 768] targets without an additional crop or image resize.
        """
        if teacher is None:
            raise ValueError("DINOv2 alignment requires a FrozenDinoV2Teacher")
        if original_images.ndim != 4:
            raise ValueError(f"Expected a batch of images, got {tuple(original_images.shape)}")
        if original_images.shape[1] != 3 and original_images.shape[-1] == 3:
            original_images = original_images.permute(0, 3, 1, 2)
        # Observation images are always [-1, 1]; a min-value heuristic would
        # mishandle bright images whose normalized pixels happen to be positive.
        images_01 = ((original_images.float() + 1.0) / 2.0).clamp(0.0, 1.0)
        features = teacher.extract_features(images_01)  # [B, H/14 * W/14, 768]
        height, width = images_01.shape[-2:]
        patch_shape = (height // teacher.patch_size, width // teacher.patch_size)
        if reference is None:
            reference = features.new_empty((features.shape[0], 256, 1))
        return custom_pooling(
            features.transpose(0, 1),
            patch_shape,
            (height, width),
            reference,
            self.pooling_func,
            self.use_aff_pe,
        )

    def _select_sam3_tokens(self, state, aff_output):
        """SAM3 tokens [H*W, B, C] that are pooled and aligned.

        sam3:     fusion-encoder output under the affordance prompt (the default teacher).
        sam3_raw: the image encoder's own output (``vision_features``: the last FPN level, 72x72x256) that is the
                  image input of the fusion encoder, i.e. before any text conditioning or fusion. No prompt enters
                  this tensor, so the affordance prompt has no effect on it. Same flatten/permute as
                  ``Sam3Image._get_img_feats`` so token order matches the fusion input and output.
        """
        if self.alignment_teacher == "sam3_raw":
            tokens = state["backbone_out"]["vision_features"].flatten(2).permute(2, 0, 1).contiguous()
            if tokens.shape[0] != 72 * 72 or tokens.shape[-1] != 256:
                raise ValueError(f"Unexpected SAM3 image-encoder tokens {tuple(tokens.shape)}")
            return tokens
        return aff_output["encoder_hidden_states"]

    @torch.no_grad()
    def _compute_siglip_features(self, original_images, teacher, reference=None):
        """Pool the frozen 14x14 SigLIP grid to the student's 16x16 grid.

        Reuse the DINOv2 ablation's spatial encoding and bilinear pooling.
        Image geometry stays unchanged; only the feature grid is resampled.
        """
        if teacher is None:
            raise ValueError("SigLIP alignment requires a FrozenSigLIPTeacher")
        if original_images.ndim != 4:
            raise ValueError(f"Expected a batch of images, got {tuple(original_images.shape)}")
        if original_images.shape[1] != 3 and original_images.shape[-1] == 3:
            original_images = original_images.permute(0, 3, 1, 2)
        images_01 = ((original_images.float() + 1.0) / 2.0).clamp(0.0, 1.0)
        features = teacher.extract_features(images_01)
        height, width = images_01.shape[-2:]
        if reference is None:
            reference = features.new_empty((features.shape[0], 256, 1))
        return custom_pooling(
            features.transpose(0, 1),
            (height // teacher.patch_size, width // teacher.patch_size),
            (height, width), reference, self.pooling_func, self.use_aff_pe,
        )

    @torch.no_grad()
    def _compute_sam3_native_features(self, original_images, teacher, reference=None):
        """Use the teacher's fixed object noun, independently of aff_prompts."""
        if original_images.ndim != 4:
            raise ValueError(f"Expected image batch, got {tuple(original_images.shape)}")
        if original_images.shape[1] != 3 and original_images.shape[-1] == 3:
            original_images = original_images.permute(0, 3, 1, 2)
        images_01 = ((original_images.float() + 1.0) / 2.0).clamp(0.0, 1.0)
        features = teacher.extract_features(images_01)
        if reference is None:
            reference = features.new_empty((features.shape[0], 256, 1))
        return custom_pooling(
            features.transpose(0, 1), teacher.grid_size,
            (teacher.resolution, teacher.resolution),
            reference, self.pooling_func, self.use_aff_pe,
        )

    @torch.no_grad()
    def compute_aff_features(self, observation, aff_prompts, aff_processor):
        """Precompute pooled teacher targets [B, 256, D_teacher]."""
        # 1. 预处理获取原始图像 (force save_original=True)
        # 注意：这里我们只关心 original_images，其他返回值忽略
        _, original_images, _, _, _, _ = self._preprocess_observation(
            observation, train=False, save_original=True
        )
        
        third_view_image_batch = original_images[self.aff_input_image_key[0]]

        if self.alignment_teacher == "dinov2":
            return self._compute_dinov2_features(third_view_image_batch, aff_processor)
        if self.alignment_teacher == "siglip":
            return self._compute_siglip_features(third_view_image_batch, aff_processor)
        if self.alignment_teacher == "sam3_native":
            return self._compute_sam3_native_features(third_view_image_batch, aff_processor)

        to_pil = ToPILImage()
        pil_images = []
        for i in range(third_view_image_batch.shape[0]):
            img_tensor = third_view_image_batch[i]
            # 反归一化/Clip 逻辑根据你的数据集情况
            if img_tensor.min() < 0:
                img_tensor = (img_tensor + 1.0) / 2.0
            img_tensor = torch.clamp(img_tensor, 0, 1)
            pil_images.append(to_pil(img_tensor.float().cpu()))

        # 2. SAM3 特征提取
        with torch.autocast("cuda", dtype=torch.bfloat16):
            inference_state_aff_backbone = aff_processor.set_image_batch(pil_images)
            aff_output = None
            if self.alignment_teacher != "sam3_raw":  # the raw image-encoder tokens do not depend on any prompt
                aff_output = aff_processor.set_text_prompt_batch(
                    prompts=aff_prompts,
                    states=inference_state_aff_backbone,
                )

        aff_hidden = self._select_sam3_tokens(inference_state_aff_backbone, aff_output)  # [5184, B, 256]

        # 3. Custom Pooling (压缩维度)
        # 构造 dummy vision_hidden 指定目标长度 (256)
        target_token_len = 256 
        batch_size = aff_hidden.shape[1]
        dummy_vision_hidden = torch.zeros(
            (batch_size, target_token_len, 1), 
            device=aff_hidden.device, 
            dtype=aff_hidden.dtype
        )

        feat_h, feat_w = (72, 72)
        patch_h = patch_w = 14
        H_aff, W_aff = feat_h * patch_h, feat_w * patch_w

        aff_hidden_pooled = custom_pooling(
            aff_hidden, 
            (feat_h, feat_w),
            (H_aff, W_aff),
            dummy_vision_hidden, 
            self.pooling_func, 
            self.use_aff_pe,
        ) 
        
        # 返回结果: [B, 256, 256]
        return aff_hidden_pooled

    def forward(self, observation, actions, aff_prompts, aff_processor, align_proj, noise=None, time=None, precomputed_aff_features=None) -> Tensor:
        """Do a full training forward pass and compute the loss (batch_size x num_steps x num_motors)"""
        images, original_images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(
            observation, train=True, save_original=True
        )

        """ ========================== VLA action loss =========================="""
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
        prefix_embs, prefix_pad_masks, prefix_att_masks, img_len = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )

        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, time)
        if (
            self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1

        # Prepare attention masks
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        # Apply gradient checkpointing if enabled
        def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond):
            (_, suffix_out), _, all_hidden_states = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
                output_hidden_states=True,
            )
            return suffix_out, all_hidden_states

        suffix_out, all_hidden_states = self._apply_checkpoint(
            forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
        )

        suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)

        # Apply gradient checkpointing to final action projection if enabled
        def action_out_proj_func(suffix_out):
            return self.action_out_proj(suffix_out)

        v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)

        action_loss = F.mse_loss(u_t, v_t, reduction="none")

        """ ========================== Affordance Alignment loss =========================="""
        # 1. VLA hidden states
        (prefix_hidden, _) = all_hidden_states[
            self.vla_layers_align
        ]  # 18 total layers of paligemma self.vla_layers_align：12
        vision_hidden = prefix_hidden[:, :img_len, :] # torch.Size([2, 768, 2048])

        # 2. empty image feature masks for alignment loss
        tokens_per_img = img_len // len(images)  # 256

        vision_hidden = vision_hidden[:, :tokens_per_img, :]

        img_masks_stack = torch.stack(img_masks, dim=1)
        align_mask = torch.repeat_interleave(img_masks_stack[:, :1], repeats=tokens_per_img, dim=1)  # [B, N_vis]

        if precomputed_aff_features is not None:
            aff_hidden = precomputed_aff_features
        elif self.alignment_teacher == "dinov2":
            aff_hidden = self._compute_dinov2_features(
                original_images[self.aff_input_image_key[0]], aff_processor, reference=vision_hidden
            )
        elif self.alignment_teacher == "siglip":
            aff_hidden = self._compute_siglip_features(
                original_images[self.aff_input_image_key[0]], aff_processor, reference=vision_hidden
            )
        elif self.alignment_teacher == "sam3_native":
            aff_hidden = self._compute_sam3_native_features(
                original_images[self.aff_input_image_key[0]], aff_processor, reference=vision_hidden
            )
        else:

            # 2. Affordance hidden states
            third_view_image_batch = original_images[self.aff_input_image_key[0]] # ([2, 3, 224, 224])

            # aff_hidden_list = []
            # micro_batch_size = 16
            # with torch.no_grad():
            #     for start_idx in range(0, third_view_image_batch.shape[0], micro_batch_size):
            #         end_idx = min(start_idx + micro_batch_size, third_view_image_batch.shape[0])
                    
            #         # 处理当前小批次的图像
            #         sub_batch = third_view_image_batch[start_idx:end_idx]
            #         sub_prompts = aff_prompts[start_idx:end_idx] if aff_prompts else None
                    
            #         pil_images = []
            #         to_pil = ToPILImage()
            #         for i in range(sub_batch.shape[0]):
            #             img_tensor = sub_batch[i]
            #             if img_tensor.min() < 0:
            #                 img_tensor = (img_tensor + 1.0) / 2.0
            #             img_tensor = torch.clamp(img_tensor, 0, 1)
            #             pil_images.append(to_pil(img_tensor.float().cpu()))
                    
            #         # SAM3 前向传播（仅处理 8 张图）
            #         with torch.autocast("cuda", dtype=torch.bfloat16):
            #             inference_state = aff_processor.set_image_batch(pil_images)
            #             aff_output_micro = aff_processor.set_text_prompt_batch(
            #                 prompts=sub_prompts, states=inference_state
            #             )
                    
            #         # 立即提取特征并切断计算图
            #         aff_hidden_list.append(
            #             aff_output_micro["encoder_hidden_states"].detach()
            #         )
                    
            #         # 显式删除中间变量，释放显存
            #         del inference_state, aff_output_micro, pil_images
            
            # # 拼接所有小批次的特征
            # aff_hidden = torch.cat(aff_hidden_list, dim=1)  # [H*W, B, C]

            to_pil = ToPILImage()
            pil_images = []
            for i in range(third_view_image_batch.shape[0]):  # torch.tensor[-1, 1]
                img_tensor = third_view_image_batch[i]  # [C, H, W]
                if img_tensor.min() < 0:
                    # [-1, 1] -> [0, 1]
                    img_tensor = (img_tensor + 1.0) / 2.0
                img_tensor = torch.clamp(img_tensor, 0, 1)
                pil_images.append(to_pil(img_tensor.float().cpu()))

            with torch.no_grad():
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    inference_state_aff_backbone = aff_processor.set_image_batch(pil_images)

                    aff_output = None
                    if self.alignment_teacher != "sam3_raw":  # the raw image-encoder tokens do not depend on any prompt
                        aff_output = aff_processor.set_text_prompt_batch(
                            prompts=aff_prompts,  # List[str]
                            states=inference_state_aff_backbone,
                        )

            aff_img_fusion_hidden = self._select_sam3_tokens(inference_state_aff_backbone, aff_output)  # [72x72, B, 256] [H*W, B, C]
            # aff_prompt_features = aff_output["prompt_features"]
            # aff_prompt_mask = aff_output["prompt_mask"]
            # aff_img_pos_embed = aff_output["pos_embed"]
            aff_hidden = aff_img_fusion_hidden # torch.Size([5184, B, 256])

            # 4. Spatial Alignment & calculate align loss
            if self.use_cross_attn_align:
                # ========== Cross Attention ==========
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    align_loss = self.cross_attn_align_loss(
                        vision_hidden,  # [B, N_vis, D_vis] - Query
                        aff_hidden,  # [S_aff, B, D_aff] - Key & Value
                        align_mask,  # [B, N_vis]
                    )
            else:
                # ========== MLP ==========
                # if isinstance(aff_output["vis_feat_sizes"], list):
                    # feat_h, feat_w = aff_output["vis_feat_sizes"][0]
                # else:
                feat_h, feat_w = (72, 72)  # seq_image_size = 72


                patch_h = patch_w = 14  # SigLIP_patch_size = 14

                H_aff = feat_h * patch_h  # aff_input_img_size: 1008 × 1008
                W_aff = feat_w * patch_w  # aff_input_img_size: 1008 × 1008

                # Process aff_hidden to match vision_hidden's spatial size
                aff_hidden = custom_pooling(
                    aff_hidden,  # [5184, B, 256]
                    (feat_h, feat_w),  # (72, 72)
                    (H_aff, W_aff),  # (1008, 1008)
                    vision_hidden,  # [B, img_len/3, D]
                    self.pooling_func,  # 'bilinear'
                    self.use_aff_pe,  # True/False
                ) # torch.Size([B, N_vis, D_aff])=[B, 256, 256]

        # calculate align loss
        with torch.autocast("cuda", dtype=torch.bfloat16):
            align_loss = align_proj(vision_hidden, aff_hidden, align_mask)
    
        return action_loss, align_loss

    @torch.no_grad()
    def sample_actions(self, device, observation, noise=None, num_steps=10) -> Tensor:
        """Do a full inference forward and compute the action (batch_size x num_steps x num_motors)"""
        bsize = observation.state.shape[0]
        if noise is None:
            actions_shape = (bsize, self.config.action_horizon, self.config.action_dim)
            noise = self.sample_noise(actions_shape, device)

        images, _, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(
            observation, train=False, save_original=False
        )

        prefix_embs, prefix_pad_masks, prefix_att_masks, _ = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        # Compute image and language key value cache
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        dt = -1.0 / num_steps
        dt = torch.tensor(dt, dtype=torch.float32, device=device)

        x_t = noise
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        while time >= -dt / 2:
            expanded_time = time.expand(bsize)
            v_t = self.denoise_step(
                state,
                prefix_pad_masks,
                past_key_values,
                x_t,
                expanded_time,
            )

            # Euler step - use new tensor assignment instead of in-place operation
            x_t = x_t + dt * v_t
            time += dt
        return x_t

    def denoise_step(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep."""
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, timestep)

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(batch_size, suffix_len, prefix_len)

        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)

        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        # Prepare attention masks
        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001

        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )

        suffix_out = outputs_embeds[1]
        suffix_out = suffix_out[:, -self.config.action_horizon :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        return self.action_out_proj(suffix_out)
