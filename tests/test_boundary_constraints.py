"""边界数值约束：尺度恒正、无 NaN、消融行为（任务书 §9 第 3 条）。"""
import torch

from taijiflow.models.taiji_boundary import BNEG, BPOS, C, RNEG, RPOS, BoundaryNet


def test_scales_positive_and_finite():
    torch.manual_seed(0)
    net = BoundaryNet(16, r_min=0.1)
    feats = torch.randn(4, 8, 16) * 100  # 极端输入
    theta = net(feats)
    assert theta.shape == (4, 8, 5)
    assert torch.isfinite(theta).all()
    assert (theta[..., RNEG] >= 0.1).all()
    assert (theta[..., RPOS] >= 0.1).all()


def test_center_is_bounded():
    """动态中心必须有界：|c| ≤ center_max（任务书 §3.1）。"""
    torch.manual_seed(0)
    net = BoundaryNet(16, center_max=0.3)
    theta = net(torch.randn(4, 8, 16) * 100)
    assert (theta[..., C].abs() <= 0.3 + 1e-6).all()


def test_symmetric_ablation():
    net = BoundaryNet(16, asymmetric=False)
    theta = net(torch.randn(2, 8, 16))
    assert torch.allclose(theta[..., RNEG], theta[..., RPOS])


def test_fixed_ablation():
    net = BoundaryNet(16, dynamic=False)
    theta = net(torch.randn(2, 8, 16))
    assert (theta[..., C] == 0).all()
    assert torch.allclose(theta[..., RNEG], theta[..., RPOS])
    # b 门控为全局参数,梯度可达
    theta[..., BNEG].sum().backward()
    assert net.b.grad is not None
