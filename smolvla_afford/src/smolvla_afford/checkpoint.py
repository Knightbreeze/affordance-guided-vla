"""Complete immutable checkpoints with optimizer, scheduler, RNG and effective recipe."""

import json
import os
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_model, save_model

from .provenance import sha256, write_json


def rng_state():
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def save_checkpoint(root, step, model, optimizer, scheduler, recipe, preprocessor, postprocessor):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    final = root / f"step-{step:06d}"
    temporary = root / f".step-{step:06d}-writing"
    temporary.mkdir(exist_ok=False)
    state = rng_state()
    save_model(model, str(temporary / "model.safetensors"))
    torch.save(
        {
            "step": step,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": state,
            "recipe": recipe,
        },
        temporary / "training_state.pt",
    )
    write_json(temporary / "recipe.json", recipe, exclusive=True)
    model.policy.config.save_pretrained(temporary / "policy_config")
    preprocessor.save_pretrained(temporary / "processors", config_filename="preprocessor.json")
    postprocessor.save_pretrained(temporary / "processors", config_filename="postprocessor.json")
    shutil.copyfile(
        Path(recipe["data"]["training_root_v3"]) / "meta/stats.json", temporary / "dataset_stats.json"
    )
    shutil.copyfile(recipe["data"]["split_manifest"], temporary / "split.json")
    manifest = {
        "step": step,
        "files": {str(p.relative_to(temporary)): sha256(p) for p in temporary.rglob("*") if p.is_file()},
        "base_checkpoint": recipe["checkpoint"],
        "run_identity": recipe["run_identity"],
    }
    write_json(temporary / "complete.json", manifest, exclusive=True)
    if final.exists():
        raise FileExistsError(final)
    os.rename(temporary, final)
    return final


def load_checkpoint(path, model, optimizer=None, scheduler=None, recipe=None):
    path = Path(path)
    manifest = json.loads((path / "complete.json").read_text())
    for name, digest in manifest["files"].items():
        assert sha256(path / name) == digest, name
    state = torch.load(path / "training_state.pt", map_location="cpu", weights_only=False)
    if recipe is not None:
        assert state["recipe"] == recipe, "Resume recipe changed"
    missing, extra = load_model(model, str(path / "model.safetensors"), strict=True)
    assert not missing and not extra
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore_rng(state["rng"])
    return state["step"]
