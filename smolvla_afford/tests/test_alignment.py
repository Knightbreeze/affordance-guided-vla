import pytest
import torch

from smolvla_afford.alignment import SpatialAlignment


def test_alignment_updates_student_but_never_teacher():
    torch.manual_seed(42)
    module = SpatialAlignment(24, 8)
    student = torch.randn(2, 16, 24, requires_grad=True)
    teacher = torch.randn(2, 8, 8, 8, requires_grad=True)
    loss = module(student, teacher)
    loss.backward()
    assert torch.isfinite(loss) and student.grad.abs().sum() > 0
    assert teacher.grad is None
    assert module.projector[0].weight.grad.abs().sum() > 0


def test_geometry_and_nonfinite_inputs_fail():
    module = SpatialAlignment(24, 8)
    with pytest.raises(ValueError, match="square"):
        module(torch.randn(1, 15, 24), torch.randn(1, 8, 4, 4))
    with pytest.raises(ValueError, match="Non-finite"):
        module(torch.full((1, 16, 24), float("nan")), torch.randn(1, 8, 4, 4))
