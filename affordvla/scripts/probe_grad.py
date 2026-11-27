import sys
"""
PyTorch training entrypoint for PI0/PI05 with multi-GPU and multi-node (DDP) support.
This script mirrors the behavior of the JAX trainer (`scripts/train.py`) but runs
entirely in PyTorch using the `PI0Pytorch` model and your existing config/data
pipeline from `src/openpi/training/config.py` and `src/openpi/training/data_loader.py`.

Usage
Single GPU:
  python scripts/train_pytorch.py <config_name> --exp_name <run_name> --save_interval <interval>
  Example:
  python scripts/train_pytorch.py debug --exp_name pytorch_ddp_test
  python scripts/train_pytorch.py debug --exp_name pytorch_ddp_test --resume  # Resume from latest checkpoint
Multi-GPU (single node):
  torchrun --standalone --nnodes=1 --nproc_per_node=<num_gpus> scripts/train_pytorch.py <config_name> --exp_name <run_name>
  Example:
  torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test
  torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py pi0_aloha_sim --exp_name pytorch_ddp_test --resume
Multi-Node Training:
	torchrun \
    --nnodes=<num_nodes> --nproc_per_node=<gpus_per_node> --node_rank=<rank_of_node> \
    --master_addr=<master_ip> --master_port=<port> \
    scripts/train_pytorch.py <config_name> --exp_name=<run_name> --save_interval <interval>

"""

import dataclasses
import gc
import hashlib
import json
import logging
import os
import platform
import shutil
import time

import jax
from pathlib import Path
import numpy as np
import safetensors.torch
import torch
import torch.distributed as dist
import torch.nn.parallel
import tqdm
import wandb

import openpi.models.pi0_config
import openpi.models_pytorch.pi0_aff_pytorch
from openpi.models_pytorch import projectors
import openpi.shared.normalize as _normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data


def init_logging():
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    else:
        logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, enabled: bool = True):
    """Initialize wandb logging."""
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")

    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)


def setup_ddp():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_ddp = world_size > 1
    if use_ddp and not torch.distributed.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        torch.distributed.init_process_group(backend=backend, init_method="env://")

        # Set up debugging environment variables for DDP issues
        if os.environ.get("TORCH_DISTRIBUTED_DEBUG") is None:
            os.environ["TORCH_DISTRIBUTED_DEBUG"] = "INFO"

    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    return use_ddp, local_rank, device


def cleanup_ddp():
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def set_seed(seed: int, local_rank: int):
    torch.manual_seed(seed + local_rank)
    np.random.seed(seed + local_rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + local_rank)


def build_datasets(config: _config.TrainConfig):
    # Use the unified data loader with PyTorch framework
    # 创建数据加载器对象
    data_loader = _data.create_data_loader(config, framework="pytorch", shuffle=True)
    return data_loader, data_loader.data_config()


def get_model_state_dict(model):
    """Get state dict from model, handling DDP wrapper."""
    return (
        model.module.state_dict()
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model.state_dict()
    )


def get_model_parameters(model):
    """Get parameters from model, handling DDP wrapper."""
    return (
        model.module.parameters()
        if isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model.parameters()
    )


def save_checkpoint(model, align_projector, optimizer, global_step, config, is_main, data_config):
    """Save a checkpoint with model state, optimizer state, and metadata."""
    if not is_main:
        return

    # Only save if it's time to save or if it's the final step
    if (global_step % config.save_interval == 0 and global_step > 0) or global_step == config.num_train_steps:
        try:
            # Create temporary directory for atomic checkpoint saving
            final_ckpt_dir = config.checkpoint_dir / f"{global_step}"
            tmp_ckpt_dir = config.checkpoint_dir / f"tmp_{global_step}"

            # Remove any existing temp directory and create new one
            if tmp_ckpt_dir.exists():
                shutil.rmtree(tmp_ckpt_dir)
            tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)

            # Save model state using safetensors (handle shared tensors)
            model_to_save = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
            safetensors.torch.save_model(model_to_save, tmp_ckpt_dir / "model.safetensors")

            # 额外保存 align_projector
            projector_to_save = (
                align_projector.module
                if isinstance(align_projector, torch.nn.parallel.DistributedDataParallel)
                else align_projector
            )
            safetensors.torch.save_model(projector_to_save, tmp_ckpt_dir / "align_projector.safetensors")

            # Save optimizer state using PyTorch format
            torch.save(optimizer.state_dict(), tmp_ckpt_dir / "optimizer.pt")

            # Save training metadata (avoid saving full config to prevent JAX/Flax compatibility issues)
            metadata = {
                "global_step": global_step,
                "config": dataclasses.asdict(config),
                "timestamp": time.time(),
            }
            torch.save(metadata, tmp_ckpt_dir / "metadata.pt")

        # save norm stats
            norm_stats = data_config.norm_stats
            if norm_stats is not None and data_config.asset_id is not None:
                asset_id = Path(data_config.asset_id)
                if asset_id.is_absolute() or ".." in asset_id.parts:
                    asset_id = Path(asset_id.name)  # absolute dataset path: use the dataset folder name
                _normalize.save(tmp_ckpt_dir / "assets" / asset_id, norm_stats)

            # Atomically move temp directory to final location
            if final_ckpt_dir.exists():
                shutil.rmtree(final_ckpt_dir)
            tmp_ckpt_dir.rename(final_ckpt_dir)

            logging.info(f"Saved checkpoint at step {global_step} -> {final_ckpt_dir}")

            # Log checkpoint to wandb
            if config.wandb_enabled:
                wandb.log({"checkpoint_step": global_step}, step=global_step)
            
            # --- Prune old optimizer.pt files (Keep last 2) ---
            try:
                # Find all numeric checkpoint directories
                all_ckpts = sorted([
                    int(d.name) for d in config.checkpoint_dir.iterdir() 
                    if d.is_dir() and d.name.isdigit()
                ])
                
                # 策略设定：
                # 1. 永久保留 5000 步倍数的 checkpoint
                # 2. 保留最近的 3 个常规间隔 (save_interval) 的 checkpoint
                keep_ckpts_set = {step for step in all_ckpts if step % 5000 == 0}
                keep_ckpts_set.add(global_step)
                interval_ckpts = [step for step in all_ckpts if step % config.save_interval == 0]
                keep_ckpts_set.update(interval_ckpts[-3:])

                # 第一步：删除不在保留列表中的整个文件夹
                for step in all_ckpts:
                    if step not in keep_ckpts_set:
                        ckpt_to_delete = config.checkpoint_dir / str(step)
                        logging.info(f"Deleting old checkpoint directory: {ckpt_to_delete}")
                        shutil.rmtree(ckpt_to_delete)
                
                # 第二步：在保留的目录中，只保留最新的两个 optimizer.pt
                remaining_ckpts = sorted([s for s in all_ckpts if s in keep_ckpts_set])
                if len(remaining_ckpts) > 2:
                    for step in remaining_ckpts[:-2]:
                        optim_path = config.checkpoint_dir / str(step) / "optimizer.pt"
                        if optim_path.exists():
                            logging.info(f"Deleting old optimizer state to save space: {optim_path}")
                            optim_path.unlink()
            
            except Exception as e:
                logging.warning(f"Failed to prune old checkpoints: {e}")

        except (OSError, RuntimeError) as e:
            logging.error(f"Failed to save checkpoint at step {global_step}: {e}")
            logging.error("Checkpoint save failed; stopping rather than reporting a successful training run.")
            # Remove the temp directory if it exists to avoid clutter
            if 'tmp_ckpt_dir' in locals() and tmp_ckpt_dir.exists():
                shutil.rmtree(tmp_ckpt_dir)
            raise

def load_checkpoint(model, align_projector, optimizer, checkpoint_dir, device):
    """Load the latest checkpoint and return the global step."""
    checkpoint_steps = [
        int(d.name)
        for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and not d.name.startswith("tmp_")
    ]

    if not checkpoint_steps:
        raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")

    latest_step = max(checkpoint_steps)
    ckpt_dir = checkpoint_dir / f"{latest_step}"

    # Clear memory before loading checkpoints
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "before_loading_checkpoint")

    try:
        # Load model state with error handling
        logging.info("Loading model state...")

        # Resume from safetensors format
        safetensors_path = ckpt_dir / "model.safetensors"
        if safetensors_path.exists():
            model_to_load = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
            safetensors.torch.load_model(model_to_load, safetensors_path, device=str(device))
            logging.info("Loaded model state from safetensors format")
        else:
            raise FileNotFoundError(f"No model checkpoint found at {ckpt_dir}")

        # 加载 align_projector
        projector_path = ckpt_dir / "align_projector.safetensors"
        if projector_path.exists():
            projector_to_load = (
                align_projector.module
                if isinstance(align_projector, torch.nn.parallel.DistributedDataParallel)
                else align_projector
            )
            safetensors.torch.load_model(projector_to_load, projector_path, device=str(device))
        else:
            raise FileNotFoundError(f"No align_projector checkpoint found at {ckpt_dir}")

        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_model")

        # Load optimizer state with error handling
        logging.info("Loading optimizer state...")
        optimizer_path = ckpt_dir / "optimizer.pt"

        if optimizer_path.exists():
            optimizer_state_dict = torch.load(optimizer_path, map_location=device, weights_only=False)
            logging.info("Loaded optimizer state from pt format")
        else:
            raise FileNotFoundError(f"No optimizer checkpoint found at {ckpt_dir}")

        optimizer.load_state_dict(optimizer_state_dict)
        del optimizer_state_dict
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_optimizer")

        # Load metadata
        logging.info("Loading metadata...")
        metadata = torch.load(ckpt_dir / "metadata.pt", map_location=device, weights_only=False)
        global_step = metadata.get("global_step", latest_step)
        del metadata
        torch.cuda.empty_cache()
        gc.collect()
        log_memory_usage(device, latest_step, "after_loading_metadata")

        logging.info(f"Successfully loaded all checkpoint components from step {latest_step}")
        return global_step

    except RuntimeError as e:
        if "out of memory" in str(e):
            # Clear memory and provide detailed error message
            torch.cuda.empty_cache()
            gc.collect()
            logging.error(f"Out of memory error while loading checkpoint: {e!s}")
            log_memory_usage(device, latest_step, "after_oom_error")
            raise RuntimeError(
                "Out of memory while loading checkpoint. Try setting PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
            ) from e
        raise


def get_latest_checkpoint_step(checkpoint_dir):
    """Get the latest checkpoint step number from a checkpoint directory."""
    checkpoint_steps = [
        int(d.name)
        for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and not d.name.startswith("tmp_")
    ]
    return max(checkpoint_steps) if checkpoint_steps else None


def log_memory_usage(device, step, phase="unknown"):
    """Log detailed memory usage information."""
    if not torch.cuda.is_available():
        return

    memory_allocated = torch.cuda.memory_allocated(device) / 1e9
    memory_reserved = torch.cuda.memory_reserved(device) / 1e9
    memory_free = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    memory_free = memory_free / 1e9

    # Get more detailed memory info
    memory_stats = torch.cuda.memory_stats(device)
    max_memory_allocated = memory_stats.get("allocated_bytes.all.peak", 0) / 1e9
    max_memory_reserved = memory_stats.get("reserved_bytes.all.peak", 0) / 1e9

    # Get DDP info if available
    ddp_info = ""
    if dist.is_initialized():
        ddp_info = f" | DDP: rank={dist.get_rank()}, world_size={dist.get_world_size()}"

    logging.info(
        f"Step {step} ({phase}): GPU memory - allocated: {memory_allocated:.2f}GB, reserved: {memory_reserved:.2f}GB, free: {memory_free:.2f}GB, peak_allocated: {max_memory_allocated:.2f}GB, peak_reserved: {max_memory_reserved:.2f}GB{ddp_info}"
    )


class MemoryTracker:

    def __init__(self, name: str, device: torch.device, enable: bool = True):
        self.name = name
        self.device = device
        self.enable = enable

    def __enter__(self):
        if not self.enable: return
        torch.cuda.synchronize()
        self.start_mem = torch.cuda.memory_allocated(self.device) / 1024**2
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self.enable: return
        torch.cuda.synchronize()
        end_mem = torch.cuda.memory_allocated(self.device) / 1024**2
        delta = end_mem - self.start_mem
        
        sign = "+" if delta >= 0 else ""
        logging.info(f"💾 [MEM] {self.name:<25}: {self.start_mem:.2f}MB -> {end_mem:.2f}MB ({sign}{delta:.2f}MB)")

def train_loop(config: _config.TrainConfig):
    use_ddp, local_rank, device = setup_ddp()
    is_main = (not use_ddp) or (dist.get_rank() == 0)
    set_seed(config.seed, local_rank)

    # Initialize checkpoint directory and wandb
    resuming = False
    if config.resume:
        # Find checkpoint directory based on experiment name
        exp_checkpoint_dir = config.checkpoint_dir
        if exp_checkpoint_dir.exists():
            # Use validation to find the latest working checkpoint
            latest_step = get_latest_checkpoint_step(exp_checkpoint_dir)
            if latest_step is not None:
                resuming = True
                logging.info(
                    f"Resuming from experiment checkpoint directory: {exp_checkpoint_dir} at step {latest_step}"
                )
            else:
                raise FileNotFoundError(f"No valid checkpoints found in {exp_checkpoint_dir} for resume")
        else:
            raise FileNotFoundError(f"Experiment checkpoint directory {exp_checkpoint_dir} does not exist for resume")
    elif config.overwrite and config.checkpoint_dir.exists():
        shutil.rmtree(config.checkpoint_dir)
        logging.info(f"Overwriting checkpoint directory: {config.checkpoint_dir}")

    # Create checkpoint directory with experiment name
    if not resuming:
        # For new runs, create experiment-specific checkpoint directory
        exp_checkpoint_dir = config.checkpoint_dir
        exp_checkpoint_dir.mkdir(parents=True, exist_ok=True)
        logging.info(f"Created experiment checkpoint directory: {exp_checkpoint_dir}")
    else:
        # For resume, checkpoint_dir is already set to the experiment directory
        logging.info(f"Using existing experiment checkpoint directory: {config.checkpoint_dir}")

    # Initialize wandb (only on main process)
    if is_main:
        init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    # Build data loader using the unified data loader
    # Calculate effective batch size per GPU for DDP
    # For N GPUs, each GPU should get batch_size/N samples, so total across all GPUs is batch_size
    world_size = torch.distributed.get_world_size() if use_ddp else 1
    effective_batch_size = config.batch_size // world_size
    logging.info(
        f"Using batch size per GPU: {effective_batch_size} (total batch size across {world_size} GPUs: {config.batch_size})"
    )

    # Pass the original batch size to data loader - it will handle DDP splitting internally
    loader, data_config = build_datasets(config)

    # Log sample images to wandb on first batch
    if is_main and config.wandb_enabled and not resuming:
        # Create a separate data loader for sample batch to avoid consuming the main loader
        sample_data_loader = _data.create_data_loader(config, framework="pytorch", shuffle=False)
        sample_batch_data = next(iter(sample_data_loader))
        # Convert observation and actions to torch tensors
        if isinstance(sample_batch_data, tuple) and len(sample_batch_data) == 3:
            observation, actions, aff_prompts = sample_batch_data
        else:
            observation, actions = sample_batch_data
        sample_batch = observation.to_dict()
        sample_batch["actions"] = actions

        # Create sample images for wandb
        images_to_log = []
        # Get batch size from the first image tensor
        batch_size = next(iter(sample_batch["image"].values())).shape[0]
        for i in range(min(5, batch_size)):
            # Concatenate all camera views horizontally for this batch item
            # Convert from NCHW to NHWC format for wandb
            img_concatenated = torch.cat([img[i].permute(1, 2, 0) for img in sample_batch["image"].values()], axis=1)
            img_concatenated = img_concatenated.cpu().numpy()
            images_to_log.append(wandb.Image(img_concatenated))

        wandb.log({"camera_views": images_to_log}, step=0)

        # Clear sample batch from memory aggressively
        del sample_batch, observation, actions, images_to_log, img_concatenated
        del sample_data_loader  # Also delete the sample data loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logging.info("Cleared sample batch and data loader from memory")

    # Build model
    if not isinstance(config.model, openpi.models.pi0_config.Pi0Config):
        # Convert dataclass to Pi0Config if needed
        model_cfg = openpi.models.pi0_config.Pi0Config(
            dtype=config.pytorch_training_precision,
            action_dim=config.model.action_dim,
            action_horizon=config.model.action_horizon,
            max_token_len=config.model.max_token_len,
            paligemma_variant=getattr(config.model, "paligemma_variant", "gemma_2b"),
            action_expert_variant=getattr(config.model, "action_expert_variant", "gemma_300m"),
            pi05=getattr(config.model, "pi05", False),
        )
    else:
        model_cfg = config.model
        # Update dtype to match pytorch_training_precision
        object.__setattr__(model_cfg, "dtype", config.pytorch_training_precision)

    if config.alignment_teacher == "dinov2":
        from openpi.models_pytorch.alignment_teachers import FrozenDinoV2Teacher
        aff_processor = FrozenDinoV2Teacher(config.dinov2_weight_path, device=device)
        aff_model = aff_processor
        if config.aff_dim != aff_processor.feature_dim:
            raise ValueError("aff_dim must match the DINOv2 checkpoint hidden size")
        logging.info("Initialized frozen DINOv2 teacher: %s; image-only patch features", config.dinov2_weight_path)
    elif config.alignment_teacher == "sam3":
        from src.sam3.sam3.model.sam3_image_processor_aff_memory import Sam3AffProcessor
        from src.sam3.sam3.model_builder import build_sam3_image_model
        # Keep complex RoPE buffers intact. Forward uses the existing BF16
        # autocast context; converting the entire module to BF16 loses phase.
        aff_model = build_sam3_image_model(
            checkpoint_path=config.sam3_weight_path, mode="affordance", load_from_HF=False,
            bpe_path=str(Path(__file__).resolve().parents[1] / "src/sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
        ).to(device).eval().requires_grad_(False)
        aff_processor = Sam3AffProcessor(
            model=aff_model, resolution=getattr(config, "aff_resolution", 1008), device=device, confidence_threshold=0.5
        )
    else:
        raise ValueError(f"Unknown alignment teacher: {config.alignment_teacher}")

    model = openpi.models_pytorch.pi0_aff_pytorch.PI0Pytorch(model_cfg, config).to(device)

    # alignment projector
    align_projector = projectors.MLPAlignProjector(model.VLA_LLM_dim, config.aff_dim, config.use_vlm_norm).to(device)

    # if hasattr(model, "gradient_checkpointing_enable"):
    #     enable_gradient_checkpointing = True
    #     model.gradient_checkpointing_enable()
    #     logging.info("Enabled gradient checkpointing for memory optimization")
    # else:
    #     enable_gradient_checkpointing = False
    #     logging.info("Gradient checkpointing is not supported for this model")

    # Log initial memory usage after model creation
    if is_main and torch.cuda.is_available():
        log_memory_usage(device, 0, "after_model_creation")

    # Enable memory optimizations for large-scale training
    if world_size >= 8:
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Set memory allocation configuration
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"
        logging.info("Enabled memory optimizations for 8+ GPU training")

    if use_ddp:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,  # Disable for memory efficiency
            gradient_as_bucket_view=True,  # Enable for memory efficiency
            static_graph=world_size >= 8,  # Enable for 8+ GPUs
        )
        align_projector = torch.nn.parallel.DistributedDataParallel(
            align_projector,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
            static_graph=world_size >= 8,
        )

    # Load weights from weight_loader if specified (for fine-tuning)
    if config.pytorch_weight_path is not None and not resuming:
        logging.info(f"Loading weights from: {config.pytorch_weight_path}")
        model_path = os.path.join(config.pytorch_weight_path, "model.safetensors")
        safetensors.torch.load_model(
            (model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model), model_path
        )
        logging.info(f"Loaded PyTorch weights from {config.pytorch_weight_path}")
    if os.environ.get("PROBE_PROJECTOR"):
        safetensors.torch.load_model(align_projector, os.environ["PROBE_PROJECTOR"], device=str(device))
        logging.info(f"PROBE loaded projector {os.environ['PROBE_PROJECTOR']}")
    else:
        logging.info("PROBE: projector randomly initialised (step-0 probe)")

    # Optimizer + learning rate schedule from config
    warmup_steps = config.lr_schedule.warmup_steps
    peak_lr = config.lr_schedule.peak_lr
    decay_steps = config.lr_schedule.decay_steps
    end_lr = config.lr_schedule.decay_lr

    # Create optimizer with config parameters
    optim = torch.optim.AdamW(
        list(model.parameters()) + list(align_projector.parameters()),
        lr=peak_lr,
        betas=(config.optimizer.b1, config.optimizer.b2),
        eps=config.optimizer.eps,
        weight_decay=config.optimizer.weight_decay,
    )

    # Load checkpoint if resuming
    global_step = 0
    if resuming:
        global_step = load_checkpoint(model, align_projector, optim, config.checkpoint_dir, device)
        logging.info(f"Resumed training from step {global_step}")

    def lr_schedule(step: int):
        if step < warmup_steps:
            # Match JAX behavior: start from peak_lr / (warmup_steps + 1)
            init_lr = peak_lr / (warmup_steps + 1)
            return init_lr + (peak_lr - init_lr) * step / warmup_steps
        # cosine decay
        progress = min(1.0, (step - warmup_steps) / max(1, decay_steps - warmup_steps))
        cos = 0.5 * (1 + np.cos(np.pi * progress))
        return end_lr + (peak_lr - end_lr) * cos

    model.train()
    align_projector.train()
    aff_model.eval()

    start_time = time.time()
    infos = []  # Collect stats over log interval

    aff_feature_cache = {}
    if config.teacher_cache_mode == "full":
        teacher_identity = {
            "teacher": config.alignment_teacher, "dataset": data_config.repo_id,
            "weights": str(Path(config.dinov2_weight_path if config.alignment_teacher == "dinov2" else config.sam3_weight_path).resolve()),
            "aff_dim": config.aff_dim, "image_keys": config.aff_input_image_key,
            "pooling": config.pooling_func, "positional_encoding": config.use_aff_pe,
        }
        cache_id = hashlib.sha256(json.dumps(teacher_identity, sort_keys=True).encode()).hexdigest()[:16]
        # Optional experiment-independent cache location, so later runs on the same task reuse the features.
        # Unset: legacy behaviour (cache beside this run's checkpoints).
        _shared_cache = os.environ.get("AFFORD_TEACHER_CACHE_DIR")
        _cache_dir = Path(_shared_cache) / Path(str(data_config.repo_id)).name if _shared_cache else config.checkpoint_dir
        CACHE_FILE_PATH = _cache_dir / f"cached_{config.alignment_teacher}_{cache_id}.pt"

        if is_main:
            if CACHE_FILE_PATH.exists():
                logging.info(f"✨ Found existing cache file at {CACHE_FILE_PATH}")
                logging.info("Loading cache into memory... (This may take a few seconds)")
                aff_feature_cache = torch.load(CACHE_FILE_PATH, map_location="cpu", weights_only=True)
                logging.info(f"✅ Cache loaded! Contains {len(aff_feature_cache)} frames.")
            else:
                logging.info(f"⚠️ Cache file not found. Starting PRE-COMPUTATION now...")
                # 创建临时 loader 遍历全集（不 Shuffle）
                # 确保你的 create_data_loader 可以返回所有数据
                cache_loader = _data.create_data_loader(config, framework="pytorch", shuffle=False)
            
                model.eval() 
                pbar = tqdm.tqdm(desc="Caching Aff Features")
                seen_indices = set()
                count = 0
            
                # 使用 no_grad 和 autocast 加速
                with torch.no_grad():
                    for result in cache_loader:
                        # 解包数据
                        if isinstance(result, tuple) and len(result) == 3:
                            # import pdb; pdb.set_trace()
                            obs_b, _, extra_b = result
                        else:
                            continue 

                        indices_list = extra_b.get("indices", [])
                        if not indices_list: break

                        # 防止 infinite loop: 检查重复
                        has_new = False
                        batch_keys = []
                        for idx in indices_list:
                            key = f"{idx['episode_index']}_{idx['frame_index']}"
                            batch_keys.append(key)
                            if key not in seen_indices:
                                seen_indices.add(key)
                                has_new = True
                    
                        if not has_new and len(seen_indices) > 0:
                            logging.info("Encountered fully repeated batch. Assuming dataset traversal complete.")
                            break

                        # 移动数据到 GPU
                        obs_b = jax.tree.map(lambda x: x.to(device), obs_b)
                        prompts_b = extra_b.get("aff_prompts", None)

                        # 计算
                        # model_to_compute = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
                        # feats = model_to_compute.compute_aff_features(obs_b, prompts_b, aff_processor)
                    
                        model_to_compute = model.module if use_ddp else model
                        feats = model_to_compute.compute_aff_features(obs_b, prompts_b, aff_processor)
                    
                        # 转到 CPU 并压缩为 bfloat16
                        feats = feats.cpu().to(dtype=torch.bfloat16)
                    
                        # 存入字典
                        for i, key in enumerate(batch_keys):
                            # 只存新的
                            if key not in aff_feature_cache:
                                aff_feature_cache[key] = feats[i]
                    
                        pbar.update(1)
                        count += 1
                        # 可选：安全阈值，防止死循环
                        if count > 20000: break # 根据你的 epoch size 调整
            
                pbar.close()
            
                # 保存到磁盘
                logging.info(f"💾 Saving cache ({len(aff_feature_cache)} items) to disk: {CACHE_FILE_PATH}")
                # 确保目录存在
                CACHE_FILE_PATH.parent.mkdir(parents=True, exist_ok=True)
                _tmp_cache = CACHE_FILE_PATH.with_name(CACHE_FILE_PATH.name + f".tmp{os.getpid()}")
                torch.save(aff_feature_cache, _tmp_cache)
                os.replace(_tmp_cache, CACHE_FILE_PATH)  # atomic: concurrent runs never read a partial file
                logging.info("✅ Cache saved successfully!")
            
                model.train() # 切回训练模式
        
        # DDP 环境下，主进程加载完了，其他进程需要加载
        if use_ddp:
            torch.distributed.barrier()
            if not is_main:
                 logging.info("Worker process loading cache...")
                 if CACHE_FILE_PATH.exists():
                     aff_feature_cache = torch.load(CACHE_FILE_PATH, map_location="cpu", weights_only=True)
                 else:
                     logging.warning("Cache file not found on worker process! Training without cache.")
    
    elif config.teacher_cache_mode == "none":
        logging.info("Teacher cache disabled: compute frozen teacher features online.")
    else:
        raise ValueError(f"Unknown teacher_cache_mode: {config.teacher_cache_mode}")

    if is_main:
        logging.info(
            f"Running on: {platform.node()} | world_size={torch.distributed.get_world_size() if use_ddp else 1}"
        )
        logging.info(
            f"Training config: batch_size={config.batch_size}, effective_batch_size={effective_batch_size}, num_train_steps={config.num_train_steps}"
        )
        # logging.info(f"Memory optimizations: gradient_checkpointing={enable_gradient_checkpointing}")
        logging.info(
            f"LR schedule: warmup={warmup_steps}, peak_lr={peak_lr:.2e}, decay_steps={decay_steps}, end_lr={end_lr:.2e}"
        )
        logging.info(
            f"Optimizer: {type(config.optimizer).__name__}, weight_decay={config.optimizer.weight_decay}, clip_norm={config.optimizer.clip_gradient_norm}"
        )
        logging.info("EMA is not supported for PyTorch training")
        logging.info(f"Training precision: {model_cfg.dtype}")

    # Training loop - iterate until we reach num_train_steps
    pbar = (
        tqdm.tqdm(total=config.num_train_steps, initial=global_step, desc="Training", disable=not is_main)
        if is_main
        else None
    )
    
    
    while global_step < config.num_train_steps:
        # Set epoch for distributed training
        if use_ddp and hasattr(loader, "set_epoch"):
            loader.set_epoch(global_step // len(loader))

        # 每次迭代时，加载数据
        # 1. DataLoader 从磁盘读取一个 batch 的样本索引
        # 2. 调用 dataset.__getitem__(index) 加载数据
        # 3. 调用 _collate_fn 组装 batch
        # 4. 返回 (observation, actions)
        for result in loader:
            # Check if we've reached the target number of steps
            if global_step >= config.num_train_steps:
                break

            if isinstance(result, tuple) and len(result) == 3:
                observation, actions, extra_data = result
            else:
                observation, actions = result
                extra_data = None

            observation = jax.tree.map(lambda x: x.to(device), observation)
            actions = actions.to(torch.float32)
            actions = actions.to(device)
            aff_prompts = extra_data["aff_prompts"] if extra_data is not None else None

            # ================= [读取缓存] =================
            precomputed_batch = None
            if extra_data and "indices" in extra_data and len(aff_feature_cache) > 0:
                indices_list = extra_data["indices"]
                cache_tensors = []
                all_found = True
                
                for idx_dict in indices_list:
                    # 将 tensor 转为 scalar 数值
                    ep_idx = idx_dict['episode_index'].item() if isinstance(idx_dict['episode_index'], torch.Tensor) else idx_dict['episode_index']
                    fr_idx = idx_dict['frame_index'].item() if isinstance(idx_dict['frame_index'], torch.Tensor) else idx_dict['frame_index']
                    
                    key = f"{ep_idx}_{fr_idx}"
                    
                    if key in aff_feature_cache:
                        # 拿到 CPU tensor -> 转 GPU
                        # 注意：之前保存为 bfloat16，这里直接 to(device) 即可
                        cache_tensors.append(aff_feature_cache[key].to(device))
                    else:
                        all_found = False
                        # 只要有一个没找到，这一个 batch 我们就都不用缓存，全部重算
                        # (简单策略，避免复杂的 batch masking)
                        break
                
                if all_found:
                    precomputed_batch = torch.stack(cache_tensors, dim=0)
                # =============================================

            # ===================== GRADIENT PROBE (no optimizer step) =====================
            import re as _re
            P = globals().setdefault("_PROBE", {"n": 0, "batches": []})
            lam = float(config.align_loss_coeff) if float(config.align_loss_coeff) > 0 else 1.0
            m = model.module if use_ddp else model
            def _group(name):
                if "vision_tower" in name: return "siglip_vision"
                if "multi_modal_projector" in name: return "mm_projector"
                mm = _re.search(r"language_model\.(?:model\.)?layers\.(\d+)\.", name)
                if mm and "gemma_expert" not in name: return f"vlm_layer_{int(mm.group(1)):02d}"
                if "gemma_expert" in name: return "action_expert"
                if "language_model" in name: return "vlm_embed_norm"
                return "action_heads"
            params = [(_group(n), p) for n, p in m.named_parameters() if p.requires_grad]
            params += [("align_projector", p) for p in align_projector.parameters() if p.requires_grad]
            if P["n"] == 0:
                names = {}
                for n, p in m.named_parameters():
                    names.setdefault(_group(n), []).append(n)
                P["group_examples"] = {g: (len(v), v[:2]) for g, v in names.items()}
                P["trainable_counts"] = {}
                for g, p in params:
                    P["trainable_counts"][g] = P["trainable_counts"].get(g, 0) + p.numel()
            torch.manual_seed(1000 + P["n"])
            noise = m.sample_noise(actions.shape, actions.device)
            tval = m.sample_time(actions.shape[0], actions.device)
            def _run(which):
                optim.zero_grad(set_to_none=True)
                a_l, g_l = model(observation, actions, aff_prompts, aff_processor=aff_processor,
                                 align_proj=align_projector, precomputed_aff_features=precomputed_batch,
                                 noise=noise, time=tval)
                a_l = a_l.mean()
                (a_l if which == "action" else lam * g_l).backward()
                return float(a_l.item()), float(g_l.item())
            a_val, g_val = _run("action")
            stash = [None if p.grad is None else p.grad.detach().float().cpu() for _, p in params]
            a_val2, g_val2 = _run("align")
            stats = {}
            tot = {"aa": 0.0, "gg": 0.0, "ag": 0.0}
            for (g, p), ga in zip(params, stash):
                gg = None if p.grad is None else p.grad.detach().float().cpu()
                s = stats.setdefault(g, {"aa": 0.0, "gg": 0.0, "ag": 0.0})
                aa = float((ga * ga).sum()) if ga is not None else 0.0
                bb = float((gg * gg).sum()) if gg is not None else 0.0
                ab = float((ga * gg).sum()) if (ga is not None and gg is not None) else 0.0
                s["aa"] += aa; s["gg"] += bb; s["ag"] += ab
                if g != "align_projector":  # training clips model.parameters() only
                    tot["aa"] += aa; tot["gg"] += bb; tot["ag"] += ab
            del stash
            optim.zero_grad(set_to_none=True)
            P["batches"].append({"action_loss": a_val, "align_loss": g_val, "align_loss_check": g_val2,
                                 "cache_hit": precomputed_batch is not None, "groups": stats, "model_total": tot})
            P["n"] += 1
            logging.info(f"PROBE batch {P['n']}: action_loss={a_val:.5f} align_loss={g_val:.5f} "
                         f"|g_action|={tot['aa']**0.5:.4f} |lam*g_align|={tot['gg']**0.5:.4f}")
            if P["n"] >= int(os.environ.get("PROBE_BATCHES", "8")):
                out = {"checkpoint": os.environ.get("PROBE_LABEL"), "lambda": lam,
                       "align_loss_coeff_config": float(config.align_loss_coeff),
                       "clip_norm": float(config.optimizer.clip_gradient_norm),
                       "group_examples": P["group_examples"], "trainable_counts": P["trainable_counts"],
                       "batches": P["batches"]}
                Path(os.environ["PROBE_OUT"]).write_text(json.dumps(out, indent=1))
                logging.info(f"PROBE wrote {os.environ['PROBE_OUT']}")
                sys.exit(0)
            continue
            # One metrics record per optimizer step (not once per parameter).
            if is_main:
                infos.append({
                    "loss": loss.item(), "action_loss": action_losses.item(),
                    "align_loss": align_loss.item(), "learning_rate": optim.param_groups[0]["lr"],
                    "grad_norm": float(grad_norm),
                })

            if is_main and (global_step % config.log_interval == 0):
                elapsed = time.time() - start_time

                # Average stats over log interval
                avg_action_loss = sum(info["action_loss"] for info in infos) / len(infos)
                avg_align_loss = sum(info["align_loss"] for info in infos) / len(infos)
                avg_loss = sum(info["loss"] for info in infos) / len(infos)
                avg_lr = sum(info["learning_rate"] for info in infos) / len(infos)

                avg_grad_norm = None
                if any("grad_norm" in info for info in infos):
                    vals = [
                        info["grad_norm"] for info in infos if "grad_norm" in info and info["grad_norm"] is not None
                    ]
                    if len(vals) > 0:
                        avg_grad_norm = sum(vals) / len(vals)
                logging.info(
                    f"step={global_step} action_loss={avg_action_loss:.4f} align_loss={avg_align_loss:.4f} loss={avg_loss:.4f} lr={avg_lr:.2e} grad_norm={avg_grad_norm:.2f} time={elapsed:.1f}s"
                    if avg_grad_norm is not None
                    else f"step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} time={elapsed:.1f}s"
                )

                # Log to wandb
                if config.wandb_enabled and len(infos) > 0:
                    log_payload = {
                        "action_loss": avg_action_loss,
                        "align_loss": avg_align_loss,
                        "loss": avg_loss,
                        "learning_rate": avg_lr,
                        "step": global_step,
                        "time_per_step": elapsed / config.log_interval,
                    }
                    if avg_grad_norm is not None:
                        log_payload["grad_norm"] = avg_grad_norm
                    wandb.log(log_payload, step=global_step)

                start_time = time.time()
                infos = []  # Reset stats collection

            global_step += 1
            # Save checkpoint using the new mechanism
            save_checkpoint(model, align_projector, optim, global_step, config, is_main, data_config)

            # Update progress bar
            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(
                    {
                        "action_loss": f"{action_losses.item():.4f}",
                        "align_loss": f"{align_loss.item():.4f}",
                        "loss": f"{loss.item():.4f}",
                        "lr": f"{optim.param_groups[0]['lr']:.2e}",
                        "step": global_step,
                    }
                )

    # Close progress bar
    if pbar is not None:
        pbar.close()

    # Finish wandb run
    if is_main and config.wandb_enabled:
        wandb.finish()

    cleanup_ddp()


def main():
    init_logging()
    config = _config.cli()
    train_loop(config)


if __name__ == "__main__":
    main()
