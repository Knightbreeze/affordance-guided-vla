"""Verify the ablation preserves initialization and excludes teacher supervision."""
from peft import LoraConfig, get_peft_model
import torch

from openvla.model import AffordOpenVLA
from test_students import TinyPrismatic, batch


def test_matched_threecam_baseline_initialization_and_action_only_update():
    def build(coefficient):
        torch.manual_seed(42)
        native = TinyPrismatic()
        backbone = get_peft_model(native, LoraConfig(
            r=2, lora_alpha=16, lora_dropout=0,
            target_modules=["q_proj", "v_proj", "linear"],
        ))
        return AffordOpenVLA(backbone, "oft", 14, 2, align_layer=1,
                            align_coeff=coefficient, head_width=48, num_images=3)

    affordance = build(0.25)
    baseline = build(0.0)
    for key, tensor in affordance.state_dict().items():
        torch.testing.assert_close(tensor, baseline.state_dict()[key], atol=0, rtol=0)
    inputs = batch(2)
    inputs["pixel_values"] = torch.randn(2, 3, 3, 8, 8)
    del inputs["teacher_features"]
    calls = []
    handle = baseline.align_projector.register_forward_hook(lambda *args: calls.append(True))
    result = baseline(inputs)
    handle.remove()
    assert calls == []
    assert result["align_loss"].item() == 0.0
    torch.testing.assert_close(result["loss"], result["action_loss"], atol=0, rtol=0)
    with torch.no_grad():
        torch.testing.assert_close(
            result["actions"], affordance._oft_forward(inputs)[0], atol=0, rtol=0)

    before = {name: p.detach().clone() for name, p in baseline.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW([p for p in baseline.parameters() if p.requires_grad], lr=5e-5)
    result["loss"].backward()
    assert all(not p.requires_grad and p.grad is None for p in baseline.align_projector.parameters())
    for component in ("lora_B", "action_head"):
        assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                   for name, p in baseline.named_parameters() if component in name)
    optimizer.step()
    for component in ("lora_B", "action_head"):
        assert any(not torch.equal(p, before[name])
                   for name, p in baseline.named_parameters() if component in name and name in before)
    for key, tensor in baseline.align_projector.state_dict().items():
        torch.testing.assert_close(tensor, affordance.align_projector.state_dict()[key], atol=0, rtol=0)
