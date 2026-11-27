"""CPU checks against OFT behavior and pinned upstream reference definitions.

The tiny model uses real Hugging Face Llama attention and real PEFT adapters.
It replaces only the expensive vision backbone and does not download weights.
"""
# ruff: noqa: SLF001 - assert internal token layout and the pinned HF attention backend

import ast
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from peft import LoraConfig
from peft import PeftModel
from peft import get_peft_model
import pytest
from test_students import TinyPrismatic
from test_students import batch
import torch
from torch import nn
from torch.nn import functional
from transformers import LlamaForCausalLM

from openvla.model import AffordOpenVLA
from openvla.model import OFTActionHead
from openvla.runtime import load_modules
from openvla.runtime import save_bundle


def tiny_native(implementation="sdpa"):
    native = TinyPrismatic()
    native.config.text_config._attn_implementation = implementation
    native.language_model = LlamaForCausalLM(native.config.text_config)
    return native


def tiny_student(variant="oft", chunk=2, *, lora=False):
    native = tiny_native("sdpa" if variant == "oft" else "eager")
    if lora:
        native.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        native = get_peft_model(native, LoraConfig(r=2, target_modules=["q_proj", "v_proj"], lora_dropout=0))
    return AffordOpenVLA(native, variant, 14, chunk, align_layer=1, head_width=48)


def clone_batch(inputs):
    return {key: value.detach().clone() for key, value in inputs.items()}


@pytest.mark.parametrize("variant", ["oft", "openvla"])
@torch.no_grad()
def test_later_instruction_conditions_only_bidirectional_visual_tokens(variant):
    torch.manual_seed(11)
    chunk = 2 if variant == "oft" else 1
    model = tiny_student(variant, chunk).eval()
    inputs = batch(chunk)
    changed = clone_batch(inputs)
    for row, start in enumerate(inputs["action_start"].tolist()):
        changed["input_ids"][row, 1:start] += 31
    captured = []
    hook = model.align_projector.register_forward_pre_hook(
        lambda _module, args: captured.append(args[0].detach().clone())
    )
    try:
        model(inputs)
        model(changed)
    finally:
        hook.remove()
    difference = (captured[0] - captured[1]).abs().max().item()
    if variant == "oft":
        assert difference > 1e-5, "OFT visual tokens must attend to the later language instruction"
    else:
        assert difference == 0, "Original autoregressive OpenVLA must retain its causal mask"


@torch.no_grad()
def test_oft_padding_cannot_change_visual_features_or_actions():
    torch.manual_seed(12)
    model = tiny_student().eval()
    inputs = batch(2)
    expected, hidden, patches = model._oft_forward(inputs)
    changed = clone_batch(inputs)
    changed["input_ids"][~inputs["attention_mask"]] = 12345
    actual, altered_hidden, _ = model._oft_forward(changed)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(altered_hidden[1][:, 1 : 1 + patches], hidden[1][:, 1 : 1 + patches])
    single = {key: value[:1] for key, value in inputs.items()}
    length = int(inputs["attention_mask"][0].sum())
    for key in ("input_ids", "attention_mask", "labels"):
        single[key] = single[key][:, :length]
    single_actions, single_hidden, _ = model._oft_forward(single)
    torch.testing.assert_close(single_actions, expected[:1], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(single_hidden[1][:, 1 : 1 + patches], hidden[1][:1, 1 : 1 + patches])


@torch.no_grad()
def test_oft_zero_action_inputs_and_official_shifted_hidden_selection():
    torch.manual_seed(13)
    model = tiny_student().eval()
    native = model.backbone
    inputs = batch(2)
    seen = {}

    def capture_transformer_input(_module, _args, kwargs):
        seen["embeddings"] = kwargs["inputs_embeds"].clone()

    def capture_head_input(_module, args):
        seen["head_input"] = args[0].clone()

    handles = [
        native.language_model.model.register_forward_pre_hook(capture_transformer_input, with_kwargs=True),
        model.action_head.register_forward_pre_hook(capture_head_input),
    ]
    try:
        actions, hidden, patches = model._oft_forward(inputs)
    finally:
        for handle in handles:
            handle.remove()
    embeddings = native.get_input_embeddings()(inputs["input_ids"])
    torch.testing.assert_close(seen["embeddings"][:, 0], embeddings[:, 0])
    projected = native.projector(native.vision_backbone(inputs["pixel_values"]))
    torch.testing.assert_close(seen["embeddings"][:, 1 : 1 + patches], projected)
    for row, start in enumerate(inputs["action_start"].tolist()):
        slots = seen["embeddings"][row, start + patches : start + patches + 28]
        assert torch.count_nonzero(slots) == 0
        torch.testing.assert_close(seen["embeddings"][row, 1 + patches : start + patches], embeddings[row, 1:start])
        torch.testing.assert_close(seen["embeddings"][row, start + patches + 28], embeddings[row, start + 28])

    # Independent upstream trainer selection: shift labels by one, remove visual
    # prefix and the final output, then select the current+future action labels.
    # https://github.com/moojink/openvla-oft/blob/e4287e94541f459edc4feabc4e181f537cd569a8/vla-scripts/finetune.py
    official_action_mask = inputs["labels"][:, 1:] > 31743
    official_text_hidden = hidden[-1][:, patches:-1]
    expected_hidden = official_text_hidden[official_action_mask].reshape(2, 28, 32)
    torch.testing.assert_close(seen["head_input"], expected_hidden)

    changed = clone_batch(inputs)
    for row, start in enumerate(inputs["action_start"].tolist()):
        changed["input_ids"][row, start : start + 28] = torch.arange(28) + 100
    changed["labels"].fill_(42)
    altered, altered_hidden, _ = model._oft_forward(changed)
    torch.testing.assert_close(altered, actions, rtol=0, atol=0)
    torch.testing.assert_close(altered_hidden[1], hidden[1], rtol=0, atol=0)


@pytest.mark.parametrize("padded", [False, True])
@torch.no_grad()
def test_oft_matches_official_last_row_sdpa_algorithm(padded):
    """Compare full Llama outputs with the official fork's attention algorithm.

    The oracle feeds stock Llama its ordinary 2-D padding mask. At the SDPA
    boundary it applies the official fork's last-causal-row broadcast and
    is_causal=False. The implementation under test supplies its own 4-D mask.
    """
    torch.manual_seed(14)
    model = tiny_student().eval()
    inputs = batch(2)
    if not padded:
        inputs = {key: value[1:] for key, value in inputs.items()}
    reference = copy.deepcopy(model.backbone.language_model.model).eval()
    captured = {}

    def capture_input(_module, _args, kwargs):
        captured["embeddings"] = kwargs["inputs_embeds"].clone()

    hook = model.backbone.language_model.model.register_forward_pre_hook(capture_input, with_kwargs=True)
    try:
        _, actual_hidden, patches = model._oft_forward(inputs)
    finally:
        hook.remove()
    attention = inputs["attention_mask"]
    ordinary_mask = torch.cat(
        (attention[:, :1], torch.ones((attention.shape[0], patches), dtype=torch.bool), attention[:, 1:]), dim=1
    )
    original_sdpa = functional.scaled_dot_product_attention
    calls = []

    def official_sdpa(query, key, value, *, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        # Algorithm from Apache-2.0 transformers-openvla-oft, commit
        # bc339d9ad707454c0c115970db43c260067c61ab, modeling_llama.py:719-731.
        if attn_mask is not None:
            width = attn_mask.shape[-1]
            last_row = attn_mask[:, :, -1, :].clone()
            attn_mask = last_row.unsqueeze(2).expand(-1, -1, width, -1)
        calls.append(attn_mask)
        return original_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=False, **kwargs)

    with patch.object(functional, "scaled_dot_product_attention", side_effect=official_sdpa):
        expected = reference(
            inputs_embeds=captured["embeddings"],
            attention_mask=ordinary_mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
    assert len(calls) == 2, "The oracle must execute real SDPA for both Llama layers"
    for actual, oracle in zip(actual_hidden, expected.hidden_states, strict=True):
        torch.testing.assert_close(actual, oracle, atol=2e-6, rtol=2e-5)


def official_head(action_dim, chunk):
    fixture = Path(__file__).with_name("fixtures") / "official_oft_action_heads.py.txt"
    tree = ast.parse(fixture.read_text())
    names = {"MLPResNetBlock", "MLPResNet", "L1RegressionActionHead"}
    definitions = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    assert {node.name for node in definitions} == names
    namespace = {"nn": nn, "ACTION_DIM": action_dim, "NUM_ACTIONS_CHUNK": chunk}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(fixture), "exec"), namespace)
    return namespace["L1RegressionActionHead"](input_dim=32, hidden_dim=48, action_dim=action_dim)


@pytest.mark.parametrize(("action_dim", "chunk"), [(7, 8), (14, 25), (14, 30)])
def test_action_head_matches_pinned_official_definition(action_dim, chunk):
    torch.manual_seed(15)
    actual = OFTActionHead(32, action_dim, chunk, hidden_dim=48)
    oracle = official_head(action_dim, chunk)
    mapping = {
        "net.0": "model.layer_norm1",
        "net.1": "model.fc1",
        "net.3.ffn.0": "model.mlp_resnet_blocks.0.ffn.0",
        "net.3.ffn.1": "model.mlp_resnet_blocks.0.ffn.1",
        "net.4.ffn.0": "model.mlp_resnet_blocks.1.ffn.0",
        "net.4.ffn.1": "model.mlp_resnet_blocks.1.ffn.1",
        "net.5": "model.layer_norm2",
        "net.6": "model.fc2",
    }
    state = actual.state_dict()
    converted = {
        f"{right}.{suffix}": state[f"{left}.{suffix}"]
        for left, right in mapping.items()
        for suffix in ("weight", "bias")
    }
    assert len(converted) == len(state) == len(oracle.state_dict())
    oracle.load_state_dict(converted, strict=True)
    inputs = torch.randn(2, chunk * action_dim, 32, requires_grad=True)
    reference_inputs = inputs.detach().clone().requires_grad_()
    output = actual(inputs)
    reference_output = oracle.predict_action(reference_inputs)
    torch.testing.assert_close(output, reference_output, rtol=0, atol=0)
    weights = torch.randn_like(output)
    (output * weights).sum().backward()
    (reference_output * weights).sum().backward()
    torch.testing.assert_close(inputs.grad, reference_inputs.grad, rtol=0, atol=0)


def test_alignment_alone_reaches_lora_with_gradient_checkpointing():
    torch.manual_seed(16)
    model = tiny_student(lora=True).train()
    inputs = batch(2)
    model(inputs)["align_loss"].backward()
    assert model.align_projector.net[0].weight.grad.abs().sum() > 0
    first_layer = [
        parameter for name, parameter in model.backbone.named_parameters() if "layers.0." in name and "lora_B" in name
    ]
    assert first_layer
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in first_layer)
    assert inputs["teacher_features"].grad is None
    assert all(parameter.grad is None for parameter in model.action_head.parameters())
    assert all(
        parameter.grad is None for name, parameter in model.backbone.named_parameters() if "layers.1." in name
    ), "Aligning layer 1 must not acquire a hidden dependency on later layers"


def test_oft_prediction_checkpoint_and_optimizer_resume_parity(tmp_path):
    torch.manual_seed(17)
    native = tiny_native()
    initial_base = copy.deepcopy(native.state_dict())
    backbone = get_peft_model(native, LoraConfig(r=2, target_modules=["q_proj", "v_proj"], lora_dropout=0))
    model = AffordOpenVLA(backbone, "oft", 14, 2, align_layer=1, head_width=48)
    inputs = batch(2)
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=1e-3)

    def step(student, optim):
        student.train()
        optim.zero_grad(set_to_none=True)
        student(inputs)["loss"].backward()
        optim.step()

    step(model, optimizer)
    model.eval()
    expected = model(inputs)["actions"].detach()
    inference = {key: inputs[key] for key in ("input_ids", "attention_mask", "pixel_values", "action_start")}
    np.testing.assert_allclose(model.predict_normalized(inference), expected.numpy(), rtol=0, atol=0)
    destination = tmp_path / "step-1"
    processor = SimpleNamespace(save_pretrained=lambda path: path.mkdir(parents=True))
    save_bundle(model, processor, {"variant": "oft"}, {}, destination, 1, optimizer)

    # A new base and adapter instance catches failures hidden by reloading only
    # the new modules into the already-trained object.
    fresh_native = tiny_native()
    fresh_native.load_state_dict(initial_base)
    loaded_backbone = PeftModel.from_pretrained(fresh_native, destination / "adapter", is_trainable=True)
    restored = AffordOpenVLA(loaded_backbone, "oft", 14, 2, align_layer=1, head_width=48)
    load_modules(restored, destination)
    restored.eval()
    np.testing.assert_allclose(restored.predict_normalized(inference), expected.numpy(), rtol=0, atol=0)
    torch.testing.assert_close(restored(inputs)["align_loss"], model(inputs)["align_loss"], rtol=0, atol=0)
    restored_optimizer = torch.optim.AdamW(
        [parameter for parameter in restored.parameters() if parameter.requires_grad], lr=1e-3
    )
    training_state = torch.load(destination / "training_state.pt", weights_only=True)
    restored_optimizer.load_state_dict(training_state["optimizer"])
    step(model, optimizer)
    torch.set_rng_state(training_state["torch_rng"])
    step(restored, restored_optimizer)
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(parameter, dict(restored.named_parameters())[name], rtol=0, atol=0)
