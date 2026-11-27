"""Explicit, separate-process validation of full-size BF16 OpenVLA-OFT training.

Run only after reserving an idle GPU. This script does not select or reserve one.
Each GPU mode must be a fresh process; the final check uses CPU only:

  validate_7b.py probe  --base-model BASE --data DATA --teacher-cache CACHE --output PROBE
  validate_7b.py train  --base-model BASE --data DATA --teacher-cache CACHE --output CONTINUOUS
  validate_7b.py resume --base-model BASE --data DATA --teacher-cache CACHE --output RESUMED \
      --resume CONTINUOUS/step-000001
  validate_7b.py check --continuous CONTINUOUS --resumed RESUMED --output COMPARISON

DATA must contain train.jsonl, val.jsonl and stats.json (or dataset_statistics.json).
CACHE must already contain real SAM3 features. No assets are downloaded here.
Passing this check establishes short-step software behavior, not task success.
"""

# Lazy imports make --help and CPU comparison independent of CUDA initialization.
# ruff: noqa: PLC0415
import argparse
from datetime import UTC
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback


def emit(phase, **values):
    print(json.dumps({"phase": phase, **values}), flush=True)


def execution_settings():
    """Inspect flags without importing torch or initializing CUDA as a side effect."""
    torch = sys.modules.get("torch")
    return {
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "deterministic_algorithms_enabled": torch.are_deterministic_algorithms_enabled() if torch else None,
        "deterministic_algorithms_warn_only": (
            torch.is_deterministic_algorithms_warn_only_enabled() if torch else None
        ),
        "cudnn_benchmark": torch.backends.cudnn.benchmark if torch else None,
        "cudnn_deterministic": torch.backends.cudnn.deterministic if torch else None,
    }


def write_report(output, report):
    output.mkdir(parents=True, exist_ok=True)
    report["finished_utc"] = datetime.now(UTC).isoformat()
    (output / "validation-7b-report.json").write_text(json.dumps(report, indent=2) + "\n")
    emit("report", status=report["status"], path=str(output / "validation-7b-report.json"))


def recipe(args):
    from openvla.runtime import DEFAULT_REVISION
    from openvla.runtime import OFT_ARCHITECTURE

    for name in ("base_model", "data", "teacher_cache"):
        value = getattr(args, name)
        if value is None or not value.is_dir():
            raise ValueError(f"--{name.replace('_', '-')} must name an existing local directory")
    statistics_path = args.data / "stats.json"
    if not statistics_path.is_file():
        statistics_path = args.data / "dataset_statistics.json"
    statistics = json.loads(statistics_path.read_text())
    dataset_key = args.dataset_key
    if dataset_key is None:
        if len(statistics) != 1:
            raise ValueError("Specify --dataset-key when statistics contains multiple datasets")
        dataset_key = next(iter(statistics))
    if dataset_key not in statistics:
        raise ValueError(f"Missing dataset statistics: {dataset_key}")
    metadata = json.loads((args.teacher_cache / "metadata.json").read_text())
    if "fixture" in metadata or metadata.get("real_weights") is False:
        raise ValueError("A synthetic teacher cache is not valid for real-model validation")
    for key in ("sam3_checkpoint_sha256", "bpe_sha256"):
        value = metadata.get(key, "")
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value.lower()):
            raise ValueError(f"Teacher cache must record its source {key}")
    if metadata.get("cache_grid") != 16 or metadata.get("feature_dim") != 256:
        raise ValueError("Expected a real SAM3 cache with 256 channels on a 16 x 16 grid")
    return {
        "variant": "oft",
        "oft_architecture": OFT_ARCHITECTURE,
        "base_model": str(args.base_model.resolve()),
        "revision": DEFAULT_REVISION,
        "train_manifest": str((args.data / "train.jsonl").resolve()),
        "val_manifest": str((args.data / "val.jsonl").resolve()),
        "statistics": str(statistics_path.resolve()),
        "dataset_key": dataset_key,
        "teacher_cache": str(args.teacher_cache.resolve()),
        "output": str(args.output.resolve()),
        "device": args.device,
        "load_in_4bit": False,
        "action_dim": 14,
        "chunk_size": 30,
        "align_layer": 16,
        "align_coeff": 0.1,
        "head_width": 4096,
        "lora_rank": 32,
        "lora_targets": "all-linear",
        "learning_rate": 2e-4,
        "batch_size": 1,
        "grad_accumulation": 1,
        "steps": 2,
        "save_every": 1,
        "eval_every": 1,
        "eval_batches": 1,
        "seed": args.seed,
    }, metadata


def preflight(config):
    import torch
    from transformers import AutoConfig

    from openvla.data import digest_file
    from openvla.data import load_rows

    model_config = AutoConfig.from_pretrained(
        config["base_model"], revision=config["revision"], trust_remote_code=True, local_files_only=True
    )
    if model_config.text_config.hidden_size != 4096 or model_config.text_config.num_hidden_layers != 32:
        raise ValueError("This validator requires the full 32-layer, 4096-wide OpenVLA-7B backbone")
    train_rows = load_rows(config["train_manifest"])
    val_rows = load_rows(config["val_manifest"])
    if len(train_rows) < 2 or not val_rows:
        raise ValueError("Validation needs at least two training frames and a nonempty validation trajectory")
    if {row["hdf5"] for row in train_rows} & {row["hdf5"] for row in val_rows}:
        raise ValueError("Training and validation trajectories overlap")
    device = torch.device(config["device"])
    if device.type != "cuda":
        raise ValueError("The full-model modes require an explicitly reserved CUDA GPU")
    if device.index is None:
        device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise ValueError("A BF16-capable CUDA GPU is required")
    torch.cuda.set_device(device)
    torch.empty((), device=device)  # Initialize allocator before resetting counters.
    if not torch.cuda.is_bf16_supported():
        raise ValueError("The selected CUDA GPU must support BF16")
    torch.manual_seed(config["seed"])
    torch.cuda.reset_peak_memory_stats(device)
    return device, {
        "train_frames": len(train_rows),
        "val_frames": len(val_rows),
        "train_manifest_sha256": digest_file(config["train_manifest"]),
        "val_manifest_sha256": digest_file(config["val_manifest"]),
        "statistics_sha256": digest_file(config["statistics"]),
        "base_config_sha256": digest_file(Path(config["base_model"]) / "config.json"),
        "model_width": 4096,
        "model_layers": 32,
        "gpu": torch.cuda.get_device_name(device),
        "device": str(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "execution_settings": execution_settings(),
        "versions": {
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
            "peft": __import__("peft").__version__,
        },
    }


def memory_report(device):
    import torch

    torch.cuda.synchronize(device)
    return {
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
    }


def gradient_report(named_parameters):
    import torch

    report = {"parameters": 0, "with_gradient": 0, "nonzero_gradients": 0, "finite": True, "max_abs": 0.0}
    examples = []
    for name, parameter in named_parameters:
        report["parameters"] += 1
        if parameter.grad is None:
            continue
        report["with_gradient"] += 1
        gradient = parameter.grad.detach()
        finite = bool(torch.isfinite(gradient).all())
        report["finite"] &= finite
        if finite:
            maximum = float(gradient.abs().max())
            report["max_abs"] = max(report["max_abs"], maximum)
            if maximum > 0:
                report["nonzero_gradients"] += 1
                if len(examples) < 6:
                    examples.append(name)
    report["nonzero_examples"] = examples
    return report


def gradient_groups(model):
    parameters = list(model.named_parameters())
    return {
        "lora": [(name, value) for name, value in parameters if "lora_" in name],
        "language_lora": [(name, value) for name, value in parameters if "lora_" in name and "language_model" in name],
        "alignment_projector": [(name, value) for name, value in parameters if name.startswith("align_projector.")],
        "action_head": [(name, value) for name, value in parameters if name.startswith("action_head.")],
    }


def require_gradients(report, names):
    for name in names:
        if not report[name]["finite"] or report[name]["nonzero_gradients"] == 0:
            raise ValueError(f"Expected a finite, nonzero {name} gradient: {report[name]}")


def probe(args):
    import torch
    from transformers import AutoProcessor

    from openvla.data import Collator
    from openvla.data import RobotwinDataset
    from openvla.data import prompt_ids
    from openvla.runtime import build_student
    from openvla.runtime import load_backbone
    from openvla.train import to_device

    config, metadata = recipe(args)
    device, provenance = preflight(config)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "mode": "probe", "config": config, "provenance": provenance}
    report["teacher_cache_metadata"] = metadata
    start_time = time.perf_counter()
    processor = AutoProcessor.from_pretrained(config["base_model"], trust_remote_code=True, local_files_only=True)
    statistics = json.loads(Path(config["statistics"]).read_text())
    dataset = RobotwinDataset(
        config["train_manifest"], processor, statistics[config["dataset_key"]], "oft", 30, config["teacher_cache"]
    )
    emit("load_full_7b", recipe=config)
    backbone = load_backbone(config, str(device), train=True)
    model = build_student(backbone, config, device)
    native = backbone.get_base_model()
    if native.config.text_config.hidden_size != 4096 or native.config.text_config.num_hidden_layers != 32:
        raise ValueError("Loaded model does not have the expected full 7B architecture")
    if any(parameter.requires_grad for name, parameter in backbone.named_parameters() if "lora_" not in name):
        raise ValueError("Unexpected trainable base weight outside the LoRA adapters")
    projection = native.language_model.model.layers[0].self_attn.q_proj
    base_projection = projection.get_base_layer() if hasattr(projection, "get_base_layer") else projection
    if base_projection.weight.dtype != torch.bfloat16 or getattr(native, "is_loaded_in_4bit", False):
        raise ValueError("The base model must be BF16 without 4-bit quantization")
    report["model"] = {
        "base_projection_dtype": str(base_projection.weight.dtype),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "all_parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    collator = Collator(processor.tokenizer, native.config.text_config.max_position_embeddings - 256)
    batch = to_device(collator([dataset[0]]), device)
    batch["teacher_features"] = batch["teacher_features"].detach().clone().requires_grad_(requires_grad=True)
    report["sample"] = {
        "episode_index": dataset.rows[0]["episode_index"],
        "frame_index": dataset.rows[0]["frame_index"],
        "instruction": dataset.rows[0]["instruction"],
        "aff_prompt": dataset.rows[0]["aff_prompt"],
        "teacher_feature_shape": list(batch["teacher_features"].shape),
        "valid_action_steps": int(batch["action_valid"].sum()),
    }
    groups = gradient_groups(model)

    emit("alignment_only_backward")
    model.train()
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(batch)
    if not bool(torch.isfinite(result["align_loss"])):
        raise ValueError("Nonfinite alignment loss")
    result["align_loss"].backward()
    alignment = {name: gradient_report(parameters) for name, parameters in groups.items()}
    alignment["teacher_feature_grad_is_none"] = batch["teacher_features"].grad is None
    alignment["loss"] = float(result["align_loss"].detach())
    emit("alignment_only_result", report=alignment)
    require_gradients(alignment, ("lora", "language_lora", "alignment_projector"))
    if alignment["action_head"]["with_gradient"] or not alignment["teacher_feature_grad_is_none"]:
        raise ValueError("Alignment-only backward must not reach the action head or cached teacher features")
    report["alignment_only"] = alignment
    del result
    model.zero_grad(set_to_none=True)

    emit("instruction_sensitivity")
    model.eval()
    inference = {key: batch[key] for key in ("input_ids", "attention_mask", "pixel_values", "action_start")}
    alternate = dict(inference)
    alternate_ids = prompt_ids(processor.tokenizer, args.alternate_instruction)
    alternate_start = len(alternate_ids)
    alternate_ids += [processor.tokenizer.vocab_size - 1] * 420 + [processor.tokenizer.eos_token_id]
    alternate["input_ids"] = torch.tensor([alternate_ids], device=device)
    alternate["attention_mask"] = torch.ones_like(alternate["input_ids"], dtype=torch.bool)
    alternate["action_start"] = torch.tensor([alternate_start], device=device)
    if dataset.rows[0]["instruction"].strip() == args.alternate_instruction.strip():
        raise ValueError("Choose an alternate instruction different from the probe sample's instruction")
    visual = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for observation in (inference, alternate):
            # Inspect the actual aligned Llama layer instead of vocabulary outputs.
            prediction, hidden, patches = model._oft_forward(observation)  # noqa: SLF001
            visual.append(hidden[config["align_layer"]][:, 1 : 1 + patches].float().cpu())
            del prediction, hidden
    difference = (visual[0] - visual[1]).abs()
    report["instruction_sensitivity"] = {
        "original_instruction": dataset.rows[0]["instruction"],
        "alternate_instruction": args.alternate_instruction,
        "visual_max_abs_diff": float(difference.max()),
        "visual_mean_abs_diff": float(difference.mean()),
    }
    if not bool(torch.isfinite(difference).all()) or float(difference.max()) <= 1e-5:
        raise ValueError("OFT visual features did not respond to the changed instruction")
    del visual, difference

    emit("joint_loss_backward_and_optimizer_step")
    model.train()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["learning_rate"])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        result = model(batch)
    losses = {key: float(result[key].detach()) for key in ("loss", "action_loss", "align_loss")}
    if not all(math.isfinite(value) for value in losses.values()):
        raise ValueError(f"Nonfinite joint losses: {losses}")
    result["loss"].backward()
    gradients = {name: gradient_report(values) for name, values in groups.items()}
    emit("joint_backward_result", losses=losses, gradients=gradients)
    require_gradients(gradients, tuple(groups))
    if batch["teacher_features"].grad is not None:
        raise ValueError("Joint backward reached detached teacher features")
    # Snapshot one small, nonzero-gradient parameter per group on CPU. The
    # preceding audit checks every gradient, without cloning the entire 7B model.
    snapshots = {}
    for group, values in groups.items():
        candidates = [(name, value) for name, value in values if value.grad is not None and bool(value.grad.any())]
        name, parameter = min(candidates, key=lambda item: item[1].numel())
        snapshots[group] = (name, parameter, parameter.detach().float().cpu().clone())
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    updates = {}
    for group, (name, parameter, before) in snapshots.items():
        delta = (parameter.detach().float().cpu() - before).abs()
        updates[group] = {
            "parameter": name,
            "max_abs_update": float(delta.max()),
            "finite": bool(delta.isfinite().all()),
        }
        if not updates[group]["finite"] or updates[group]["max_abs_update"] <= 0:
            raise ValueError(f"The {group} parameter did not receive a finite update: {updates[group]}")
    report["joint_step"] = {"losses": losses, "gradients": gradients, "grad_norm": float(norm), "updates": updates}
    report.update(status="passed", elapsed_seconds=time.perf_counter() - start_time, **memory_report(device))
    report["limitations"] = [
        "Teacher features are from an existing cache; this process does not rerun SAM3.",
        "Cache metadata identifies source assets but does not independently attest how the cache was generated.",
        "One optimizer probe is not a task-success evaluation or a converged training run.",
    ]
    return report


def run_training(args):
    from openvla.runtime import load_bundle_config
    from openvla.train import train

    config, metadata = recipe(args)
    device, provenance = preflight(config)
    resume = None
    if args.mode == "resume":
        if args.resume is None:
            raise ValueError("resume mode requires --resume pointing to the continuous step-000001 bundle")
        resume = args.resume.resolve()
        load_bundle_config(resume)
        complete = json.loads((resume / "complete.json").read_text())
        if complete["step"] != 1:
            raise ValueError("Resume validation must restart from step 1")
    start_time = time.perf_counter()
    emit("production_train", mode=args.mode, recipe=config, resume=str(resume) if resume else None)
    train(config, resume=resume)
    expected_steps = [2] if resume else [1, 2]
    metrics = [json.loads(line) for line in (args.output / "metrics.jsonl").read_text().splitlines() if line.strip()]
    if [record["step"] for record in metrics] != expected_steps:
        raise ValueError("Training did not produce exactly the expected optimizer steps")
    for record in metrics:
        numbers = [record["grad_norm"], *record["train"].values(), *record["val"].values()]
        if not all(math.isfinite(value) for value in numbers) or record["grad_norm"] <= 0:
            raise ValueError(f"Nonfinite or zero-gradient training record: {record}")
    for step in expected_steps:
        path = args.output / f"step-{step:06d}"
        load_bundle_config(path)
        if json.loads((path / "complete.json").read_text())["step"] != step:
            raise ValueError(f"Wrong checkpoint step in {path}")
    return {
        "status": "passed",
        "mode": args.mode,
        "config": config,
        "provenance": provenance,
        "teacher_cache_metadata": metadata,
        "resume": str(resume) if resume else None,
        "metrics": metrics,
        "elapsed_seconds": time.perf_counter() - start_time,
        **memory_report(device),
        "limitations": ["Two real-weight training steps do not establish convergence or task success."],
    }


def tensor_difference(left, right, atol, rtol):
    import torch

    result = {"passed": False, "exact": False, "max_abs_diff": 0.0, "max_rel_diff": 0.0}
    if left.shape != right.shape or left.dtype != right.dtype:
        return {
            **result,
            "error": f"Tensor shape/dtype differs: {left.shape}/{left.dtype}, {right.shape}/{right.dtype}",
        }
    result["exact"] = bool(torch.equal(left, right))
    result["passed"] = True
    left, right = left.reshape(-1), right.reshape(-1)
    for start in range(0, left.numel(), 1_000_000):
        a, b = left[start : start + 1_000_000].double(), right[start : start + 1_000_000].double()
        if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
            return {**result, "passed": False, "error": "Nonfinite tensor values"}
        difference = (a - b).abs()
        result["max_abs_diff"] = max(result["max_abs_diff"], float(difference.max()))
        relative = difference / torch.maximum(a.abs(), b.abs()).clamp_min(1e-12)
        result["max_rel_diff"] = max(result["max_rel_diff"], float(relative.max()))
        tolerance = atol + rtol * b.abs() if left.is_floating_point() else 0
        result["passed"] &= bool((difference <= tolerance).all())
    return result


def compare_trees(left, right, atol, rtol, prefix="root"):
    import torch

    results = []
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        results.append({"path": prefix, **tensor_difference(left, right, atol, rtol)})
    elif isinstance(left, dict) and isinstance(right, dict):
        if left.keys() != right.keys():
            results.append({"path": prefix, "passed": False, "error": "Dictionary keys differ"})
        else:
            for key in left:
                results.extend(compare_trees(left[key], right[key], atol, rtol, f"{prefix}.{key}"))
    elif isinstance(left, list | tuple) and isinstance(right, type(left)):
        if len(left) != len(right):
            results.append({"path": prefix, "passed": False, "error": "Sequence lengths differ"})
        else:
            for index, (a, b) in enumerate(zip(left, right, strict=True)):
                results.extend(compare_trees(a, b, atol, rtol, f"{prefix}[{index}]"))
    elif type(left) is not type(right) or left != right:
        results.append({"path": prefix, "passed": False, "error": "Structure or scalar differs"})
    return results


def comparison_summary(results):
    return {
        "passed": all(item["passed"] for item in results),
        "comparisons": len(results),
        "all_tensors_exact": all(item.get("exact", item["passed"]) for item in results),
        "max_abs_diff": max((item.get("max_abs_diff", 0) for item in results), default=0),
        "max_rel_diff": max((item.get("max_rel_diff", 0) for item in results), default=0),
        "failures": [item for item in results if not item["passed"]][:25],
        "largest_differences": sorted(results, key=lambda item: item.get("max_abs_diff", 0), reverse=True)[:10],
    }


def check(args):
    from safetensors import safe_open
    import torch

    from openvla.runtime import load_bundle_config

    if args.continuous is None or args.resumed is None:
        raise ValueError("check mode requires --continuous and --resumed training output directories")
    checkpoints = [directory.resolve() / "step-000002" for directory in (args.continuous, args.resumed)]
    configurations = [load_bundle_config(path) for path in checkpoints]
    for config in configurations:
        if config["variant"] != "oft" or config["steps"] != 2 or config["load_in_4bit"]:
            raise ValueError("Expected two-step, unquantized OFT checkpoint bundles")
    config_results = compare_trees(
        {key: value for key, value in configurations[0].items() if key not in ("output", "device")},
        {key: value for key, value in configurations[1].items() if key not in ("output", "device")},
        0,
        0,
        "run_config",
    )
    sections = {"configuration": comparison_summary(config_results)}
    for relative in ("afford_modules.safetensors", "adapter/adapter_model.safetensors"):
        results = []
        with (
            safe_open(str(checkpoints[0] / relative), framework="pt", device="cpu") as a,
            safe_open(str(checkpoints[1] / relative), framework="pt", device="cpu") as b,
        ):
            if set(a.keys()) != set(b.keys()):
                results.append({"path": relative, "passed": False, "error": "Tensor key sets differ"})
            else:
                # safe_open exposes keys(), not dictionary iteration. The
                # generator materializes only one tensor pair at a time.
                results.extend(
                    {"path": key, **tensor_difference(a.get_tensor(key), b.get_tensor(key), args.atol, args.rtol)}
                    for key in a.keys()  # noqa: SIM118
                )
        sections[relative] = comparison_summary(results)
    states = [torch.load(path / "training_state.pt", map_location="cpu", weights_only=True) for path in checkpoints]
    sections["step"] = {
        "passed": all(state["step"] == 2 for state in states),
        "values": [state["step"] for state in states],
    }
    sections["optimizer"] = comparison_summary(
        compare_trees(
            states[0]["optimizer"], states[1]["optimizer"], args.optimizer_atol, args.optimizer_rtol, "optimizer"
        )
    )
    sections["rng"] = comparison_summary(
        compare_trees(
            {key: states[0][key] for key in ("torch_rng", "cuda_rng")},
            {key: states[1][key] for key in ("torch_rng", "cuda_rng")},
            0,
            0,
            "rng",
        )
    )
    return {
        "status": "passed" if all(section["passed"] for section in sections.values()) else "failed",
        "mode": "check",
        "device": "cpu",
        "checkpoints": [str(path) for path in checkpoints],
        "tolerances": {
            "weights": {"atol": args.atol, "rtol": args.rtol},
            "optimizer": {"atol": args.optimizer_atol, "rtol": args.optimizer_rtol},
            "rng_and_steps": "exact",
        },
        "comparisons": sections,
        "limitations": ["Numeric parity within the recorded tolerances does not establish task success."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("probe", "train", "resume", "check", "compare"))
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--teacher-cache", type=Path)
    parser.add_argument("--dataset-key")
    parser.add_argument(
        "--output", type=Path, required=True, help="A new output directory; existing paths are rejected"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--deterministic", action="store_true",
        help="Diagnostic: require deterministic algorithms and record flags; the training recipe is unchanged",
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--continuous", type=Path)
    parser.add_argument("--resumed", type=Path)
    parser.add_argument("--alternate-instruction", default="Place the object in the basket using the other arm.")
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--optimizer-atol", type=float, default=1e-8)
    parser.add_argument("--optimizer-rtol", type=float, default=1e-3)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory; refusing to mix reports or overwrite checkpoints")
    tolerances = (args.atol, args.rtol, args.optimizer_atol, args.optimizer_rtol)
    if any(not math.isfinite(value) or value < 0 for value in tolerances):
        parser.error("Comparison tolerances must be finite and nonnegative")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if args.mode in ("check", "compare"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    setup_completed = False
    try:
        if args.deterministic:
            # Set cuBLAS policy before importing torch or making any CUDA call.
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            import torch

            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        setup_completed = True
        if args.mode in ("check", "compare"):
            report = check(args)
        elif args.mode == "probe":
            report = probe(args)
        else:
            report = run_training(args)
    except Exception as error:
        report = {"status": "failed", "mode": args.mode, "error": repr(error), "traceback": traceback.format_exc()}
        report["execution_settings"] = {
            "deterministic_requested": args.deterministic,
            "setup_completed": setup_completed,
            **execution_settings(),
        }
        write_report(args.output, report)
        raise
    report["execution_settings"] = {
        "deterministic_requested": args.deterministic,
        "setup_completed": setup_completed,
        **execution_settings(),
    }
    write_report(args.output, report)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
