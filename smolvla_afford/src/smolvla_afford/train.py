"""Matched SFT using official preprocessing, flow loss, AdamW and LR schedule."""

import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

from .checkpoint import save_checkpoint
from .data import PairedDataset, batch_indices
from .model import build_from_recipe
from .provenance import sha256, write_json
from .runtime import guard


def setup(recipe):
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 120 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    )
    seed = recipe["training"]["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2)
    # Deterministic CUDA math makes the restart test meaningful; no TF32 shortcuts.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = build_from_recipe(recipe).cuda()
    model.policy.config.device = "cuda"
    model.policy.config.n_action_steps = recipe["evaluation"]["execution_horizon"]
    assert model.policy.config.chunk_size == 50 and model.policy.config.n_action_steps == 8
    data = PairedDataset(recipe, require_teacher=recipe["alignment"]["coefficient"] > 0)
    pre, post = make_smolvla_pre_post_processors(model.policy.config, data.stats)
    t = recipe["training"]
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=t["learning_rate"],
        betas=tuple(t["betas"]),
        eps=t["eps"],
        weight_decay=t["weight_decay"],
    )
    scheduler = CosineDecayWithWarmupSchedulerConfig(
        num_warmup_steps=t["warmup_steps"],
        num_decay_steps=t["scheduler_decay_steps"],
        peak_lr=t["learning_rate"],
        decay_lr=t["scheduler_decay_lr"],
    ).build(optimizer, t["steps"])
    return model, data, pre, post, optimizer, scheduler


def update(recipe, model, data, pre, optimizer, scheduler, step):
    ids = batch_indices(
        len(data), recipe["training"]["effective_batch_size"], step, recipe["training"]["seed"]
    )
    raw, teacher, identities = data.batch(ids)
    batch = pre(raw)
    batch_size = recipe["training"]["effective_batch_size"]
    assert batch["action"].shape == (batch_size, 50, 14)
    assert batch["observation.state"].shape == (batch_size, 14)
    if teacher is not None:
        teacher = teacher.cuda(non_blocking=False)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, metrics = model(batch, teacher)
    assert torch.isfinite(loss), metrics
    loss.backward()
    names = []
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert param.requires_grad and torch.isfinite(param.grad).all(), name
            if param.grad.abs().max().item() > 0:
                names.append(name)
    assert any("lora_B" in n for n in names) and any("lm_expert" in n for n in names)
    if teacher is not None:
        assert any("alignment." in n for n in names)
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad],
        recipe["training"]["gradient_clip_norm"],
        error_if_nonfinite=True,
    )
    used_lr = optimizer.param_groups[0]["lr"]
    optimizer.step()
    scheduler.step()
    return {
        **metrics,
        "gradient_norm": float(norm),
        "learning_rate": used_lr,
        "next_learning_rate": optimizer.param_groups[0]["lr"],
        "step": step + 1,
        "batch_indices": ids,
        "binding_sha256s": [x["binding_sha256"] for x in identities],
        "nonzero_gradient_tensors": len(names),
        "teacher_used": teacher is not None,
    }


def train(recipe_path, receipt_root):
    recipe = json.loads(Path(recipe_path).read_text())
    root = Path(receipt_root)
    root.mkdir(parents=True, exist_ok=False)
    write_json(
        root / "intent.json",
        {"recipe": recipe, "recipe_sha256": sha256(recipe_path), "resource": guard(gpu=True)},
        exclusive=True,
    )
    model, data, pre, post, optimizer, scheduler = setup(recipe)
    write_json(root / "trainables.json", model.trainable_manifest(), exclusive=True)
    started = time.monotonic()
    checkpoint_root = Path(recipe["output_root"])
    assert not checkpoint_root.exists(), "Refuse overwrite/replay of a training output"
    for step in range(recipe["training"]["steps"]):
        tick = time.monotonic()
        metrics = update(recipe, model, data, pre, optimizer, scheduler, step)
        metrics.update(seconds=time.monotonic() - tick, elapsed_seconds=time.monotonic() - started)
        with (root / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(metrics) + "\n")
            f.flush()
        write_json(root / "status.json", {"status": "training", **metrics})
        if step == 0 or (step + 1) % 100 == 0:
            guard(gpu=True)
            print(json.dumps({"task": recipe["task"], "variant": recipe["variant"], **metrics}), flush=True)
        if step + 1 in recipe["training"]["checkpoint_steps"]:
            ckpt = save_checkpoint(checkpoint_root, step + 1, model, optimizer, scheduler, recipe, pre, post)
            write_json(
                root / "last-checkpoint.json",
                {"path": str(ckpt), "step": step + 1, "complete_sha256": sha256(ckpt / "complete.json")},
            )
    write_json(
        root / "status.json",
        {
            "status": "completed",
            "steps": recipe["training"]["steps"],
            "elapsed_seconds": time.monotonic() - started,
            "resource": guard(gpu=True),
        },
    )
    del model, data, pre, post, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--recipe", required=True)
    p.add_argument("--receipt-root", required=True)
    a = p.parse_args()
    try:
        train(a.recipe, a.receipt_root)
    except BaseException as exc:
        root = Path(a.receipt_root)
        if root.exists():
            write_json(root / "failure.json", {"type": type(exc).__name__, "message": str(exc)})
        raise


if __name__ == "__main__":
    main()
