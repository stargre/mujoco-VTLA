import pytest


def test_dpo_reference_and_policy_gradients():
    torch = pytest.importorskip("torch")
    from vtla.losses import dpo_loss
    pc = torch.tensor([-.5], requires_grad=True)
    pr = torch.tensor([-1.5], requires_grad=True)
    rc = torch.tensor([-.5]); rr = torch.tensor([-1.5])
    loss = dpo_loss(pc, pr, rc, rr)
    assert loss.item() == pytest.approx(.693147, abs=1e-5)
    loss.backward()
    assert pc.grad.item() < 0 and pr.grad.item() > 0
    assert rc.grad is None and rr.grad is None
