"""Construction/gradient check on synthetic inputs, NOT a training or evaluation run."""

import argparse
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from smolvla_afford.model import build_from_recipe

p = argparse.ArgumentParser()
p.add_argument("--config", required=True, type=Path)
p.add_argument("--output", required=True, type=Path)
p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
p.add_argument("--construct-only", action="store_true")
p.add_argument("--max-gpu-memory-gib", type=float)
a = p.parse_args()
cfg = json.loads(a.config.read_text())
torch.set_num_threads(2)
torch.manual_seed(1000)
if a.max_gpu_memory_gib is not None:
    if a.device != "cuda" or a.max_gpu_memory_gib <= 0:
        raise ValueError("A positive GPU memory budget requires CUDA")
    budget = int(a.max_gpu_memory_gib * 2**30)
    total_memory = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(budget / total_memory, 1.0), 0)
start = time.monotonic()
model = build_from_recipe(cfg).to(a.device)
assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)
policy = model.policy
targets = sorted(policy.model.vlm_with_expert.vlm.peft_config["default"].target_modules)
manifest = model.trainable_manifest()
report = {
    "kind": "model_build_synthetic_smoke_not_training_not_rollout",
    "strict_official_checkpoint_loaded": True,
    "variant": cfg["variant"],
    "alignment_coefficient": model.align_coeff,
    "backbone_lora_targets": targets,
    "trainable_parameters": sum(x["numel"] for x in manifest.values()),
    "all_trainable_parameters_fp32": True,
    "trainable_manifest": manifest,
    "teacher_loaded": False,
    "device": a.device,
    "gpu_memory_budget_gib": a.max_gpu_memory_gib,
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "step_id": os.environ.get("SLURM_STEP_ID"),
}
if not a.construct_only:
    tokenizer = AutoTokenizer.from_pretrained(cfg["vlm_assets"], local_files_only=True)
    lang = tokenizer(
        ["Use the hammer to beat the block."],
        padding="max_length",
        max_length=48,
        truncation=True,
        return_tensors="pt",
    )
    batch = {key: torch.rand(1, 3, 224, 224, device=a.device) for key in policy.config.image_features}
    batch.update(
        {
            "observation.state": torch.zeros(1, 14, device=a.device),
            "action": torch.rand(1, 50, 14, device=a.device),
            "observation.language.tokens": lang["input_ids"].to(a.device),
            "observation.language.attention_mask": lang["attention_mask"].bool().to(a.device),
            "action_is_pad": torch.zeros(1, 50, dtype=torch.bool, device=a.device),
        }
    )
    is_afford = model.align_coeff > 0
    teacher = torch.randn(1, 256, 16, 16, device=a.device, requires_grad=True) if is_afford else None
    model.train()
    with torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
        loss, metrics = model(batch, teacher)
    assert torch.isfinite(loss)
    loss.backward()
    grads = {
        name: float(param.grad.float().norm())
        for name, param in model.named_parameters()
        if param.grad is not None
    }
    assert all(torch.isfinite(torch.tensor(v)) for v in grads.values())
    assert any("lora_B" in n and v > 0 for n, v in grads.items())
    assert any("lm_expert" in n and v > 0 for n, v in grads.items())
    if is_afford:
        assert any("alignment.projector" in n and v > 0 for n, v in grads.items())
        assert teacher.grad is None
    else:
        assert all(p.grad is None and not p.requires_grad for p in model.alignment.parameters())
        assert metrics["alignment_loss"] == 0.0 and metrics["total_loss"] == metrics["action_loss"]
    assert all(
        p.grad is None
        for n, p in model.policy.model.vlm_with_expert.vlm.named_parameters()
        if "lora_" not in n
    )
    report.update(
        metrics=metrics,
        nonzero_backbone_lora_gradient=True,
        nonzero_expert_gradient=True,
        nonzero_alignment_projector_gradient=is_afford,
        frozen_teacher_target=True if is_afford else None,
        baseline_alignment_head_frozen=not is_afford,
        gradient_norms={n: v for n, v in grads.items() if "lora_B" in n or "alignment.projector" in n},
        frozen_base_no_gradient=True,
    )
    if is_afford:
        # Isolate the auxiliary objective: total-loss gradients alone would not prove
        # that the alignment supervision reaches the backbone adapters.
        model.zero_grad(set_to_none=True)
        model.capture.begin()
        try:
            with torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
                unused_action_loss, _ = policy(batch)
                visual = model.capture.end(camera_index=0)
                alignment_only = model.alignment(visual, teacher)
            del unused_action_loss
            alignment_only.backward()
            align_grads = {
                n: float(p.grad.float().norm()) for n, p in model.named_parameters() if p.grad is not None
            }
            assert any("lora_B" in n and v > 0 for n, v in align_grads.items())
            assert all(torch.isfinite(torch.tensor(v)) for v in align_grads.values())
            expert_grad_norms = [
                float(p.grad.float().norm())
                for p in policy.model.vlm_with_expert.lm_expert.parameters()
                if p.grad is not None
            ]
            assert all(v == 0.0 for v in expert_grad_norms), expert_grad_norms
            assert teacher.grad is None
            report.update(
                alignment_only_reaches_backbone_lora=True,
                alignment_only_expert_has_no_nonzero_gradient=True,
                alignment_only_expert_allocated_gradient_tensors=len(expert_grad_norms),
                alignment_only_expert_max_gradient_norm=max(expert_grad_norms, default=0.0),
                alignment_only_lora_gradient_norms={
                    n: v for n, v in align_grads.items() if "lora_B" in n
                },
                alignment_only_loss=float(alignment_only.detach()),
            )
        finally:
            model.capture.clear()
    model.zero_grad(set_to_none=True)
    model.align_coeff = 0.0
    with torch.no_grad(), torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
        baseline_loss, baseline_metrics = model(batch)
    assert torch.isfinite(baseline_loss) and baseline_metrics["alignment_loss"] == 0.0
    assert baseline_metrics["total_loss"] == baseline_metrics["action_loss"]
    report.update(baseline_without_teacher_finite=True, baseline_loss_is_action_loss=True)
    model.align_coeff = cfg["alignment"]["coefficient"]
    model.eval()
    with torch.no_grad(), torch.autocast(a.device, dtype=torch.bfloat16, enabled=a.device == "cuda"):
        actions = model.predict_action_chunk(batch)
    assert actions.shape == (1, 50, 14) and torch.isfinite(actions).all()
    report.update(
        inference_shape=list(actions.shape),
        inference_finite=True,
        teacher_free_inference=True,
        inference_alignment_coefficient=model.align_coeff,
        gpu_peak_bytes=torch.cuda.max_memory_allocated() if a.device == "cuda" else None,
    )
report["elapsed_seconds"] = time.monotonic() - start
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps({k: v for k, v in report.items() if k != "trainable_manifest"}, indent=2))
