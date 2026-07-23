"""TaijiResidual（任务书 §11）：零初始化恒等、冻结基线、同构对照、修正约束。"""
import pytest
import torch
import torch.nn as nn

from conftest import make_speed
from torch.utils.data import DataLoader

from taijiflow.data.dataset import TrafficWindows
from taijiflow.models.graph_wavenet import GraphWaveNet
from taijiflow.models.taiji_projection import project_polarity
from taijiflow.models.taiji_residual import TaijiResidual
from taijiflow.training.trainer import Trainer


def _base(supports):
    p_fwd, p_bwd = supports
    return GraphWaveNet(8, 3, p_fwd=p_fwd, p_bwd=p_bwd, residual_channels=8,
                        dilation_channels=8, skip_channels=16, end_channels=32,
                        adaptive_dim=4)


def _resid(supports, branch="taiji", **kw):
    p_fwd, p_bwd = supports
    torch.manual_seed(0)
    return TaijiResidual(8, 3, p_fwd, p_bwd, base=_base(supports), branch=branch,
                         hidden_dim=16, msg_dim=16, adaptive_dim=4, **kw)


def _x(b=2, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(b, 12, 8, 3)
    x[..., -1] = 1.0
    return x


def _randomize_heads(m, std=0.5):
    """零初始化下修正恒为 0,测干预/重投影前需注入非零权重。"""
    for head in (m.gate_head, m.amp_head):
        nn.init.normal_(head.weight, std=std)
        nn.init.constant_(head.bias, -1.0)


@pytest.mark.parametrize("branch", ["taiji", "free", "mlp"])
def test_init_exactly_equals_base(supports, branch):
    """零初始化(W=0,双支路抵消)下 V̂ 必须精确等于冻结基线（任务书 §11.1）。"""
    m = _resid(supports, branch=branch).eval()
    x = _x()
    with torch.no_grad():
        out = m(x)
        base = m.base(x)["pred"]
    assert torch.allclose(out["pred"], base, atol=1e-6)
    assert out["correction"].abs().max().item() < 1e-6


@pytest.mark.parametrize("branch", ["taiji", "free", "mlp"])
def test_forward_backward_base_frozen(supports, branch):
    m = _resid(supports, branch=branch)
    if branch != "mlp":
        _randomize_heads(m)
    out = m(_x())
    (out["pred"].abs().mean() + out["delta_d"].abs().mean()).backward()
    for p in m.base.parameters():
        assert p.grad is None  # 冻结基线不得有梯度
    grads = [p.grad for n, p in m.named_parameters()
             if p.requires_grad and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_base_batchnorm_stats_frozen(supports):
    """train() 模式下基线 BatchNorm 运行统计不得更新（train() 已重载）。"""
    m = _resid(supports).train()
    assert not m.base.training
    rm = m.base.bns[0].running_mean.clone()
    m(_x())
    assert torch.equal(m.base.bns[0].running_mean, rm)


def test_taiji_free_param_parity(supports):
    """同构对照：可训练参数量差必须 < 2%（任务书 §11.2）。"""
    def trainable(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)
    nt, nf = trainable(_resid(supports, branch="taiji")), trainable(_resid(supports, branch="free"))
    assert abs(nt - nf) / nt < 0.02, f"taiji={nt} free={nf}"


def test_correction_bounded_by_c_max(supports):
    m = _resid(supports, c_max=0.5)
    _randomize_heads(m, std=2.0)
    nn.init.constant_(m.amp_head.bias, 2.0)  # 逼大幅度
    with torch.no_grad():
        c = m(_x())["correction"]
    assert (c.abs() <= 0.5 + 1e-5).all()


def test_reprojection_uses_corrected_chain(supports):
    """状态必须跟踪修正后的最终速度链（任务书 §11.1）。"""
    m = _resid(supports).eval()
    _randomize_heads(m)
    x = _x()
    with torch.no_grad():
        out = m(x)
    v_prev = x[:, -1, :, 0]
    _, u_prev = project_polarity(v_prev - x[:, -2, :, 0], out["theta_seq"][:, 0])
    for k in range(12):
        d = out["pred"][:, k] - v_prev
        p, u = project_polarity(d, out["theta_seq"][:, k + 1])
        assert torch.allclose(out["z_seq"][:, k + 1, :, 0], p, atol=1e-5)
        assert torch.allclose(out["z_seq"][:, k + 1, :, 1], torch.tanh(u - u_prev), atol=1e-5)
        u_prev = u
        v_prev = out["pred"][:, k]


@pytest.mark.parametrize("mode", ["permute", "permute_polarity", "permute_motion",
                                  "permute_future", "mean", "permute_boundary"])
def test_interventions_change_prediction(supports, mode):
    m = _resid(supports).eval()
    _randomize_heads(m)
    x = _x(b=4, seed=3)
    torch.manual_seed(0)
    with torch.no_grad():
        base = m(x)["pred"]
        hit = m(x, explicit_mode=mode)["pred"]
    assert not torch.allclose(base, hit), f"{mode} 干预未影响预测"


def test_c_max_in_state_dict(supports):
    m = _resid(supports)
    m.c_max.fill_(0.7)
    sd = m.state_dict()
    assert "c_max" in sd
    m2 = _resid(supports)
    m2.load_state_dict(sd)
    assert m2.c_max.item() == pytest.approx(0.7)


def test_sparse_warmup_schedule(supports, tmp_path):
    speed = make_speed(t=200, n=8)
    train = TrafficWindows(speed, split="train")
    m = _resid(supports)
    tr = Trainer(m, train.scaler,
                 cfg_training={"epochs": 1, "sparse_warmup": {"zero_until": 5, "ramp_until": 15}},
                 cfg_loss={"forecast_weight": 1.0, "sparse_weight": 1e-3},
                 out_dir=str(tmp_path), deadband=train.deadband)
    assert tr._sparse_lambda(0) == 0.0
    assert tr._sparse_lambda(4) == 0.0
    assert tr._sparse_lambda(10) == pytest.approx(5e-4)
    assert tr._sparse_lambda(15) == pytest.approx(1e-3)
    assert tr._sparse_lambda(50) == pytest.approx(1e-3)
    # 冻结基线不进优化器
    n_opt = sum(p.numel() for g in tr.opt.param_groups for p in g["params"])
    n_trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert n_opt == n_trainable


def test_trainer_epoch_with_sparse_loss(supports, tmp_path):
    import numpy as np
    speed = make_speed(t=200, n=8)
    train = TrafficWindows(speed, split="train")
    dl = DataLoader(train, batch_size=16, shuffle=True)
    m = _resid(supports)
    tr = Trainer(m, train.scaler, cfg_training={"epochs": 1, "sparse_warmup": {"zero_until": 0, "ramp_until": 1}},
                 cfg_loss={"forecast_weight": 1.0, "sparse_weight": 1e-4},
                 out_dir=str(tmp_path), deadband=train.deadband)
    loss = tr.train_epoch(dl, epoch=2, progress=False)
    assert np.isfinite(loss)
