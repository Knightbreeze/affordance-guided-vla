"""Single-GPU LoRA/QLoRA training for both RoboTwin student variants."""

import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoProcessor

from .data import Collator
from .data import RobotwinDataset
from .data import digest_file
from .data import camera_keys_checked
from .runtime import build_student
from .runtime import load_backbone
from .runtime import load_bundle_config
from .runtime import load_modules
from .runtime import save_bundle
from .runtime import validate_architecture


def to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def learning_rate_at_step(peak, warmup_steps, step):
    """Linear warmup by optimizer update, then constant; resumption uses the saved step."""
    if peak <= 0 or warmup_steps < 0 or step < 1:
        raise ValueError("Invalid learning rate, warmup or optimizer step")
    return peak * min(step / warmup_steps, 1.0) if warmup_steps else peak


def configure_determinism(enabled):
    if enabled:
        if torch.cuda.is_initialized() and os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
            raise ValueError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before initializing CUDA")
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


@torch.no_grad()
def evaluate(model, loader, device, max_batches=16):
    model.eval()
    metrics = {"loss": 0.0, "action_loss": 0.0, "align_loss": 0.0}
    samples = 0
    for index, raw_batch in enumerate(loader):
        if index >= max_batches:
            break
        batch = to_device(raw_batch, device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            result = model(batch)
        size = batch["input_ids"].shape[0]
        for key in metrics:
            metrics[key] += float(result[key]) * size
        samples += size
    model.train()
    return {key: value / samples for key, value in metrics.items()}


def train(config, resume=None, *, metrics_path=None):
    config = dict(config)
    configure_determinism(config.get("deterministic", False))
    cameras = camera_keys_checked(config.get("camera_keys"))
    validate_architecture(config, allow_missing=True)
    previous = load_bundle_config(resume) if resume else None
    for key in (
        "steps",
        "batch_size",
        "grad_accumulation",
        "save_every",
        "eval_every",
        "eval_batches",
    ):
        if config[key] < 1:
            raise ValueError(f"{key} must be positive")
    learning_rate_at_step(config["learning_rate"], config.get("warmup_steps", 0), 1)
    device = torch.device(config.get("device", "cuda"))
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda:0")
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA training requires a CUDA GPU; use --device cpu for local checks")
        torch.cuda.set_device(device)
    output = Path(config["output"])
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    else:
        output.mkdir(parents=True, exist_ok=True)
    config["train_manifest_sha256"] = digest_file(config["train_manifest"])
    config["val_manifest_sha256"] = digest_file(config["val_manifest"]) if config.get("val_manifest") else None
    config["statistics_sha256"] = digest_file(config["statistics"])
    statistics = json.loads(Path(config["statistics"]).read_text())
    stats = statistics[config["dataset_key"]]
    if len(stats["action"]["q01"]) != config["action_dim"]:
        raise ValueError("Action dimension differs from statistics")
    if config["align_coeff"] > 0 and not config["teacher_cache"]:
        raise ValueError("Run cache-teacher first, or set --align-coeff 0 for the matched baseline")
    if config["teacher_cache"]:
        config["teacher_cache_metadata"] = json.loads((Path(config["teacher_cache"]) / "metadata.json").read_text())
    if resume:
        for key, value in config.items():
            if (
                key
                not in (
                    "steps",
                    "output",
                    "device",
                    "eval_every",
                    "eval_batches",
                    "save_every",
                )
                and previous.get(key) != value
            ):
                raise ValueError(f"Resume configuration mismatch: {key}")
    processor = AutoProcessor.from_pretrained(config["base_model"], revision=config["revision"], trust_remote_code=True)
    datasets = [
        RobotwinDataset(
            config[f"{split}_manifest"],
            processor,
            stats,
            config["variant"],
            config["chunk_size"],
            config["teacher_cache"] if config["align_coeff"] else None,
            camera_keys=cameras,
        )
        if config.get(f"{split}_manifest") else None
        for split in ("train", "val")
    ]
    train_episodes = {row["hdf5"] for row in datasets[0].rows}
    if datasets[1] is not None and train_episodes & {row["hdf5"] for row in datasets[1].rows}:
        raise ValueError("Training and validation must use different trajectories")
    backbone = load_backbone(config, str(device), Path(resume) / "adapter" if resume else None, train=True)
    model = build_student(backbone, config, device)
    native = backbone.get_base_model()
    patch_grid = native.vision_backbone.featurizer.patch_embed.grid_size
    if patch_grid[0] != patch_grid[1]:
        raise ValueError("Teacher distillation requires a square OpenVLA patch grid")
    if config["align_coeff"] and datasets[0].cache_metadata["cache_grid"] != patch_grid[0]:
        raise ValueError(f"Cache teacher features at --cache-grid {patch_grid[0]} to avoid repeated spatial pooling")
    collator = Collator(
        processor.tokenizer,
        native.config.text_config.max_position_embeddings - patch_grid[0] ** 2 * len(cameras),
    )
    validation = DataLoader(datasets[1], batch_size=config["batch_size"], collate_fn=collator) if datasets[1] is not None else None
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"])
    start_step = 0
    if resume:
        load_modules(model, resume)
        state = torch.load(Path(resume) / "training_state.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
    model.train()
    (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(
        json.dumps(
            {
                "variant": config["variant"],
                "trainable_parameters": sum(p.numel() for p in parameters),
                "train_frames": len(datasets[0]),
                "val_frames": len(datasets[1]) if datasets[1] is not None else 0,
                "camera_keys": cameras,
            }
        ),
        flush=True,
    )
    drop_last = config.get("drop_last", False)
    batches_per_epoch = (
        len(datasets[0]) if drop_last else len(datasets[0]) + config["batch_size"] - 1
    ) // config["batch_size"]
    if not batches_per_epoch:
        raise ValueError("Training needs at least one complete batch with drop_last enabled")
    micro_step = start_step * config["grad_accumulation"]
    epoch, skip = divmod(micro_step, batches_per_epoch)

    def batches():
        nonlocal epoch, skip
        while True:
            generator = torch.Generator().manual_seed(config["seed"] + epoch)
            loader = DataLoader(
                datasets[0],
                batch_size=config["batch_size"],
                shuffle=True,
                generator=generator,
                collate_fn=collator,
                drop_last=drop_last,
            )
            for index, raw_batch in enumerate(loader):
                if index >= skip:
                    yield raw_batch
            epoch += 1
            skip = 0

    iterator = iter(batches())
    optimizer.zero_grad(set_to_none=True)
    metrics_path = Path(metrics_path) if metrics_path is not None else output / "metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("a") as log:
        for step in range(start_step + 1, config["steps"] + 1):
            learning_rate = learning_rate_at_step(config["learning_rate"], config.get("warmup_steps", 0), step)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            metrics = dict.fromkeys(("loss", "action_loss", "align_loss"), 0.0)
            for _ in range(config["grad_accumulation"]):
                batch = to_device(next(iterator), device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    result = model(batch)
                    loss = result["loss"] / config["grad_accumulation"]
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite training loss at step {step}")
                loss.backward()
                for key in metrics:
                    metrics[key] += float(result[key].detach()) / config["grad_accumulation"]
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            record = {"step": step, "train": metrics, "grad_norm": float(grad_norm), "learning_rate": learning_rate,
                      "batch_size": int(batch["input_ids"].shape[0]),
                      "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None}
            if validation is not None and (step % config["eval_every"] == 0 or step == config["steps"]):
                record["val"] = evaluate(model, validation, device, config["eval_batches"])
            line = json.dumps(record)
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()
            if step % config["save_every"] == 0 or step == config["steps"]:
                save_bundle(
                    model,
                    processor,
                    config,
                    statistics,
                    output / f"step-{step:06d}",
                    step,
                    optimizer,
                )
