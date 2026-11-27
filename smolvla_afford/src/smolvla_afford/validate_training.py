"""Real-data optimizer, exact-input binding and restart validation before SFT."""

import argparse
import gc
import json
from pathlib import Path

import torch

from .checkpoint import load_checkpoint, save_checkpoint
from .data import batch_indices
from .provenance import sha256, write_json
from .runtime import guard
from .train import setup, update


def validate(recipe_path, output):
    recipe = json.loads(Path(recipe_path).read_text())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    resource = guard(gpu=True)
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 120 * 1024**3 / torch.cuda.get_device_properties(0).total_memory)
    )
    model, data, pre, post, opt, sched = setup(recipe)
    names = model.trainable_manifest()
    assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)
    batch_size = recipe["training"]["effective_batch_size"]
    raw, _, identities = data.batch(batch_indices(len(data), batch_size, 0, recipe["training"]["seed"]))
    expected = raw["action"].clone()
    processed = pre(raw)
    restored = post(processed["action"]).cpu()
    assert torch.allclose(restored, expected, rtol=1e-5, atol=1e-5)
    before = model.policy.model.action_out_proj.weight.detach().cpu().clone()
    seen_shapes = []
    hook = model.alignment.register_forward_pre_hook(
        lambda module, args: seen_shapes.append([list(x.shape) for x in args])
    )
    first = update(recipe, model, data, pre, opt, sched, 0)
    hook.remove()
    if recipe["alignment"]["coefficient"] > 0:
        assert seen_shapes == [[[batch_size, 64, 960], [batch_size, 256, 8, 8]]], seen_shapes
    assert not torch.equal(before, model.policy.model.action_out_proj.weight.detach().cpu())
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    saved = save_checkpoint(output / "checkpoints", 1, model, opt, sched, recipe, pre, post)
    second = update(recipe, model, data, pre, opt, sched, 1)
    expected_params = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    del model, opt, sched, pre, post, data
    gc.collect()
    torch.cuda.empty_cache()
    model, data, pre, post, opt, sched = setup(recipe)
    assert load_checkpoint(saved, model, opt, sched, recipe) == 1
    replay = update(recipe, model, data, pre, opt, sched, 1)
    assert replay["batch_indices"] == second["batch_indices"]
    assert (
        replay["learning_rate"] == second["learning_rate"]
        and replay["next_learning_rate"] == second["next_learning_rate"]
    )
    assert abs(replay["total_loss"] - second["total_loss"]) < 1e-5
    difference = 0.0
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        actual = param.detach().cpu()
        expected = expected_params[name]
        difference = max(difference, (actual - expected).abs().max().item())
        assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6), name
    raw, _, _ = data.batch([0])
    inputs = pre(raw)
    inputs.pop("action")
    inputs.pop("action_is_pad")
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        actions = model.predict_action_chunk(inputs)
    assert actions.shape == (1, 50, 14) and torch.isfinite(actions).all()
    physical = post(actions).cpu()
    execution = physical[:, : recipe["evaluation"]["execution_horizon"]]
    assert (
        execution.shape == (1, 8, 14)
        and torch.equal(execution, physical[:, :8])
        and torch.isfinite(physical).all()
    )
    result = {
        "status": "passed",
        "task": recipe["task"],
        "variant": recipe["variant"],
        "recipe_sha256": sha256(recipe_path),
        "resource": resource,
        "real_batch_size": batch_size,
        "train_chunk": 50,
        "execute_steps": 8,
        "normalization_roundtrip": True,
        "first_update": first,
        "second_update": second,
        "replayed_second_update": replay,
        "resume_max_parameter_difference": difference,
        "checkpoint_readback_verified": True,
        "checkpoint": str(saved),
        "checkpoint_manifest_sha256": sha256(saved / "complete.json"),
        "teacher_free_inference_shape": list(actions.shape),
        "execution_shape": list(execution.shape),
        "native_actions_unchanged": True,
        "trainable_parameters": sum(x["numel"] for x in names.values()),
        "trainables": names,
        "binding_examples": identities[:2],
        "max_allocated_GiB": torch.cuda.max_memory_allocated() / 1024**3,
    }
    write_json(output / "verification.json", result, exclusive=True)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k
                not in ["trainables", "first_update", "second_update", "replayed_second_update", "resource"]
            }
        ),
        flush=True,
    )
    del model, opt, sched, pre, post, data, expected_params
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--recipes-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    a = p.parse_args()
    results = []
    for path in sorted(a.recipes_root.glob("*/*.json")):
        results.append(validate(path, a.output_root / (path.parent.name + "--" + path.stem)))
    assert len(results) == 10
    write_json(
        a.output_root / "verification.json",
        {"status": "passed", "cases": results, "count": 10},
        exclusive=True,
    )


if __name__ == "__main__":
    main()
