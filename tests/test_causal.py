"""TaijiFlow-Causal（任务书 §12）：并行/串行等价、零初始化、防泄漏、干预、同构。"""
import numpy as np
import pytest
import torch
import torch.nn as nn

from taijiflow.models.causal_attention import CausalTemporalAttention
from taijiflow.models.taiji_causal import TaijiCausal
from taijiflow.training.trainer import Trainer


def _model(supports, branch="taiji", **kw):
    p_fwd, p_bwd = supports
    torch.manual_seed(0)
    defaults = dict(num_nodes=8, in_dim=3, p_fwd=p_fwd, p_bwd=p_bwd,
                    d_model=32, heads=2, attn_layers=2, dropout=0.0,
                    msg_dim=16, adaptive_dim=4, prefix_noise_std=0.0)
    defaults.update(kw)
    return TaijiCausal(branch=branch, **defaults)


def _x(b=2, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(b, 12, 8, 3)
    x[..., 1] = torch.rand(b, 12, 8)  # tod ∈ [0,1)
    x[..., 2] = 1.0                   # valid
    return x


def _y(b=2, seed=1):
    torch.manual_seed(seed)
    return torch.randn(b, 12, 8)


def _randomize_heads(m, std=0.5):
    for head in (m.gate_head, m.amp_head):
        nn.init.normal_(head.weight, std=std)
        nn.init.constant_(head.bias, -1.0)


def test_parallel_sequential_tf_equivalence(supports):
    """并行 causal TF 必须与串行 teacher forcing 逐位一致（causal decoder 经典 bug 源）。"""
    m = _model(supports)
    _randomize_heads(m)
    m.train()
    x, y = _x(), _y()
    out_p = m(x, y_norm=y, ss_prob=1.0, parallel=True)
    out_s = m(x, y_norm=y, ss_prob=1.0, parallel=False)  # rand<1.0 恒真,确定性
    assert torch.allclose(out_p["pred"], out_s["pred"], atol=1e-5)
    assert torch.allclose(out_p["z_seq"], out_s["z_seq"], atol=1e-5)
    assert torch.allclose(out_p["theta_seq"], out_s["theta_seq"], atol=1e-5)


def test_eval_ignores_y_norm(supports):
    """推理恒为自回归,y_norm 不得影响输出（泄漏红线）。"""
    m = _model(supports).eval()
    x = _x()
    with torch.no_grad():
        a = m(x)["pred"]
        b = m(x, y_norm=_y() * 100, ss_prob=0.9)["pred"]
    assert torch.allclose(a, b)


@pytest.mark.parametrize("branch", ["taiji", "free"])
def test_zero_init_correction_is_zero(supports, branch):
    m = _model(supports, branch=branch).eval()
    with torch.no_grad():
        out = m(_x())
    assert out["delta_d"].abs().max().item() < 1e-6


@pytest.mark.parametrize("branch", ["taiji", "free", "none"])
def test_forward_backward(supports, branch):
    m = _model(supports, branch=branch)
    if branch != "none":
        _randomize_heads(m)
    m.train()
    out = m(_x(), y_norm=_y(), ss_prob=1.0)
    assert out["pred"].shape == (2, 12, 8)
    (out["pred"].abs().mean() + out["delta_d"].abs().mean()).backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_sequential_shapes_and_rollout(supports):
    m = _model(supports).eval()
    with torch.no_grad():
        out = m(_x(), max_rollout=5)
    assert out["pred"].shape == (2, 5, 8)
    assert out["z_seq"].shape == (2, 5, 8, 4)
    assert out["theta_seq"].shape == (2, 5, 8, 6)


@pytest.mark.parametrize("mode", ["permute", "permute_level", "permute_trend",
                                  "permute_motion", "permute_future", "mean",
                                  "permute_boundary"])
def test_interventions_change_prediction(supports, mode):
    m = _model(supports).eval()
    _randomize_heads(m)
    x = _x(b=4, seed=3)
    torch.manual_seed(0)
    with torch.no_grad():
        base = m(x)["pred"]
        hit = m(x, explicit_mode=mode)["pred"]
    assert not torch.allclose(base, hit), f"{mode} 干预未影响预测"


def test_taiji_free_param_parity(supports):
    def trainable(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)
    nt = trainable(_model(supports, branch="taiji"))
    nf = trainable(_model(supports, branch="free"))
    assert abs(nt - nf) / nt < 0.02, f"taiji={nt} free={nf}"


def test_anchor_in_state_dict(supports):
    m = _model(supports)
    m.set_level_anchor(np.full(8, -0.5, np.float32))
    sd = m.state_dict()
    m2 = _model(supports)
    m2.load_state_dict(sd)
    assert torch.allclose(m2.boundary.anchor_v, torch.full((8,), -0.5))


def test_causal_mask_and_window():
    attn = CausalTemporalAttention(4, d_model=16, heads=2, layers=1, window=4)
    m = attn._mask(6, torch.device("cpu"))
    assert m[0, 1] and not m[1, 0]          # 因果:看不到未来
    assert m[5, 1] and not m[5, 2]          # 带状:|i−j|≥4 被遮
    full = CausalTemporalAttention(4, d_model=16, heads=2, layers=1)._mask(6, torch.device("cpu"))
    assert not full[5, 0]                   # 无窗口限制时可见全部过去


def test_ss_hold_schedule(supports, tmp_path):
    from conftest import make_speed
    from taijiflow.data.dataset import TrafficWindows
    ds = TrafficWindows(make_speed(t=200, n=8), split="train")
    tr = Trainer(_model(supports), ds.scaler,
                 cfg_training={"epochs": 1,
                               "scheduled_sampling": {"start": 1.0, "hold_epochs": 25,
                                                      "end_epoch": 50}},
                 out_dir=str(tmp_path), deadband=ds.deadband)
    assert tr._ss_prob(0) == 1.0 and tr._ss_prob(24) == 1.0   # 阶段一:并行 TF
    assert 0.0 < tr._ss_prob(30) < 1.0                        # 阶段二:退火
    assert tr._ss_prob(50) == 0.0
