from types import SimpleNamespace

from peft import LoraConfig
from peft import get_peft_model
import pytest
import torch
from torch import nn
from transformers import LlamaConfig
from transformers import LlamaForCausalLM
from transformers import PretrainedConfig

from openvla.model import AffordOpenVLA
from openvla.model import AlignmentProjector
from openvla.runtime import load_modules
from openvla.runtime import save_bundle


class TinyPrismatic(nn.Module):
    """Exercise real HF Llama and LoRA with the documented Prismatic token layout."""

    def __init__(self):
        super().__init__()
        text = LlamaConfig(
            vocab_size=32000,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=256,
            pad_token_id=0,
        )
        self.config = PretrainedConfig()
        self.config.text_config = text
        self.language_model = LlamaForCausalLM(text)
        self.vision_backbone = nn.Sequential(nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(2))
        self.projector = PatchProjector()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def forward(self, input_ids, attention_mask, pixel_values, labels, **kwargs):
        patches = self.projector(self.vision_backbone(pixel_values))
        embeddings = self.get_input_embeddings()(input_ids)
        embeddings = torch.cat((embeddings[:, :1], patches, embeddings[:, 1:]), 1)
        attention = torch.cat(
            (
                attention_mask[:, :1],
                torch.ones(patches.shape[:2], dtype=torch.bool),
                attention_mask[:, 1:],
            ),
            1,
        )
        labels = torch.cat((labels[:, :1], torch.full(patches.shape[:2], -100), labels[:, 1:]), 1)
        result = self.language_model(
            inputs_embeds=embeddings,
            attention_mask=attention,
            labels=labels,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        result.projector_features = patches
        return result


class PatchProjector(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 32)

    def forward(self, inputs):
        return self.linear(inputs.transpose(1, 2))


def batch(chunk_size=1):
    count = chunk_size * 14
    start = torch.tensor([4, 6])
    length = 6 + count + 1
    ids = torch.zeros((2, length), dtype=torch.long)
    attention = torch.zeros_like(ids, dtype=torch.bool)
    labels = torch.full_like(ids, -100)
    for i, offset in enumerate(start.tolist()):
        ids[i, :offset] = torch.arange(offset) + 1
        ids[i, offset : offset + count] = 31999
        ids[i, offset + count] = 2
        labels[i, offset : offset + count + 1] = ids[i, offset : offset + count + 1]
        attention[i, : offset + count + 1] = True
    return {
        "input_ids": ids,
        "attention_mask": attention,
        "labels": labels,
        "pixel_values": torch.randn(2, 3, 8, 8),
        "action_start": start,
        "actions": torch.randn(2, chunk_size, 14).clamp(-1, 1),
        "action_valid": torch.ones(2, chunk_size, dtype=torch.bool),
        "teacher_features": torch.randn(2, 256, 4, 4, requires_grad=True),
    }


@pytest.mark.parametrize(("variant", "chunk"), [("openvla", 1), ("oft", 3)])
def test_joint_loss_gradients_and_lora(variant, chunk):
    torch.manual_seed(5)
    native = TinyPrismatic()
    native.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    backbone = get_peft_model(native, LoraConfig(r=2, target_modules=["q_proj", "v_proj"]))
    model = AffordOpenVLA(backbone, variant, 14, chunk, align_layer=1, head_width=48)
    inputs = batch(chunk)
    result = model(inputs)
    result["loss"].backward()
    assert torch.isfinite(result["loss"])
    assert model.align_projector.net[0].weight.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in backbone.named_parameters() if "lora_B" in n)
    assert inputs["teacher_features"].grad is None
    if variant == "oft":
        assert result["actions"].shape == (2, chunk, 14)
        assert model.action_head.net[-1].weight.grad.abs().sum() > 0


def test_oft_no_action_label_leakage_and_padding():
    model = AffordOpenVLA(TinyPrismatic(), "oft", 14, 2, align_layer=1, head_width=48).eval()
    inputs = batch(2)
    original = model(inputs)["actions"]
    altered = {k: v.clone() for k, v in inputs.items()}
    for i, start in enumerate(inputs["action_start"].tolist()):
        altered["input_ids"][i, start : start + 28] = torch.randint(10, 30000, (28,))
    altered["labels"].fill_(123)
    assert torch.equal(original, model(altered)["actions"])
    # Running the first sample alone must match its right-padded batch output.
    single = {k: v[:1] for k, v in inputs.items()}
    length = int(inputs["action_start"][0]) + 28 + 1
    for key in ("input_ids", "labels", "attention_mask"):
        single[key] = single[key][:, :length]
    torch.testing.assert_close(original[:1], model(single)["actions"], atol=2e-6, rtol=2e-5)


def test_oft_masks_end_of_episode_targets():
    model = AffordOpenVLA(TinyPrismatic(), "oft", 14, 2, align_layer=1, head_width=48).eval()
    inputs = batch(2)
    inputs["action_valid"][:, -1] = False
    first = model(inputs)["action_loss"]
    inputs["actions"][:, -1] = 10000
    torch.testing.assert_close(first, model(inputs)["action_loss"])


def test_visual_alignment_skips_bos():
    model = AffordOpenVLA(TinyPrismatic(), "oft", 14, 1, align_layer=1, head_width=48)
    inputs = batch()
    _, hidden, patches = model._oft_forward(inputs)  # noqa: SLF001 - verify internal visual token positions
    expected = model.align_projector(hidden[1][:, 1 : 1 + patches], inputs["teacher_features"])
    torch.testing.assert_close(model(inputs)["align_loss"], expected)


@pytest.mark.parametrize(("variant", "chunk"), [("openvla", 1), ("oft", 2)])
def test_checkpoint_modules_and_optimizer_roundtrip(tmp_path, variant, chunk):
    model = AffordOpenVLA(
        get_peft_model(TinyPrismatic(), LoraConfig(r=2, target_modules=["q_proj", "v_proj"])),
        variant,
        14,
        chunk,
        align_layer=1,
        head_width=48,
    )
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
    inputs = batch(chunk)
    model(inputs)["loss"].backward()
    optimizer.step()
    model.eval()
    expected = model(inputs)["loss"].detach().clone()
    processor = SimpleNamespace(save_pretrained=lambda path: path.mkdir(parents=True))
    destination = tmp_path / "step-1"
    save_bundle(model, processor, {"variant": variant}, {}, destination, 1, optimizer)
    with torch.no_grad():
        for p in model.align_projector.parameters():
            p.zero_()
        if model.action_head is not None:
            for p in model.action_head.parameters():
                p.zero_()
    load_modules(model, destination)
    torch.testing.assert_close(expected, model(inputs)["loss"])
    state = torch.load(destination / "training_state.pt", weights_only=True)
    assert state["step"] == 1
    optimizer.load_state_dict(state["optimizer"])
    assert (destination / "adapter/adapter_model.safetensors").is_file()


def test_baseline_needs_no_teacher():
    model = AffordOpenVLA(TinyPrismatic(), "oft", 14, 1, align_layer=1, align_coeff=0, head_width=48)
    inputs = batch()
    del inputs["teacher_features"]
    result = model(inputs)
    assert result["align_loss"] == 0
    assert not any(p.requires_grad for p in model.align_projector.parameters())


def test_alignment_rejects_nan():
    with pytest.raises(ValueError, match="finite"):
        AlignmentProjector(32)(torch.ones(1, 4, 32), torch.full((1, 256, 2, 2), float("nan")))
