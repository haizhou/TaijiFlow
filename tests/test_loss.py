"""损失与指标（任务书 §9 第 2 条）。"""
import pytest
import torch

from taijiflow.losses.masked_metrics import masked_mae, masked_mape, masked_rmse
from taijiflow.losses.taiji_losses import (boundary_smoothness, focal_bce_with_logits,
                                           polarity_bce, shock_weights)


def test_masked_mae_ignores_masked():
    pred = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    true = torch.tensor([[1.5, 0.0], [3.0, 100.0]])
    mask = torch.tensor([[True, False], [True, False]])
    assert torch.isclose(masked_mae(pred, true, mask), torch.tensor(0.25))


def test_masked_all_invalid_no_nan():
    pred, true = torch.ones(2, 2), torch.zeros(2, 2)
    mask = torch.zeros(2, 2, dtype=torch.bool)
    for fn in (masked_mae, masked_rmse, masked_mape):
        assert torch.isfinite(fn(pred, true, mask))


def test_focal_bce_finite_and_ignores():
    logits = torch.randn(4, 8) * 10
    target = (torch.rand(4, 8) > 0.9).float()
    ignore = torch.rand(4, 8) > 0.5
    loss = focal_bce_with_logits(logits, target, ignore)
    assert torch.isfinite(loss)


def test_polarity_bce_deadband():
    p = torch.full((2, 3), 0.9)
    dv = torch.tensor([[0.1, 2.0, -2.0], [0.05, 0.2, -0.1]])
    valid = torch.ones(2, 3, dtype=torch.bool)
    loss = polarity_bce(p, dv, valid, deadband=0.5)
    assert torch.isfinite(loss)
    # deadband 内全部剔除时不产生 NaN
    loss2 = polarity_bce(p, dv * 0.01, valid, deadband=0.5)
    assert torch.isfinite(loss2)


def test_boundary_smoothness_rejects_learnable_w():
    theta = torch.randn(2, 5, 4, 5)
    w = torch.rand(2, 4, 4, requires_grad=True)  # 模型可学习的 w 必须被拒绝(任务书 §5)
    with pytest.raises(AssertionError):
        boundary_smoothness(theta, w)


def test_shock_weights_data_only():
    dv = torch.rand(2, 4, 8)
    adj = torch.rand(8, 8)
    w = shock_weights(dv, adj, tau=1.0)
    assert w.shape == (2, 4, 8)
    assert not w.requires_grad
    assert (w > 0).all() and (w <= 1).all()
