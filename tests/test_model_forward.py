"""模型前向/反向、重投影语义、严格通路、依赖度干预、同步采样（任务书 §9）。"""
import pytest
import torch

from conftest import build_taiji
from taijiflow.models.graph_wavenet import GraphWaveNet
from taijiflow.models.taiji_projection import project_polarity


def _x(b=2, t=12, n=8, f=3, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(b, t, n, f)
    x[..., -1] = 1.0  # valid 掩码通道
    return x


def _check_backward(model, out):
    out["pred"].abs().mean().backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"{name} 梯度非有限"


def test_graphwavenet_forward_backward(supports):
    p_fwd, p_bwd = supports
    model = GraphWaveNet(8, 3, p_fwd=p_fwd, p_bwd=p_bwd,
                         residual_channels=8, dilation_channels=8,
                         skip_channels=16, end_channels=32, adaptive_dim=4)
    out = model(_x())
    assert out["pred"].shape == (2, 12, 8)
    _check_backward(model, out)


@pytest.mark.parametrize("kw", [
    dict(rollout="joint", tier="bottleneck"),
    dict(rollout="joint", tier="explicit"),
    dict(rollout="joint", tier="unconstrained"),
    dict(rollout="joint", tier="bottleneck", decoder_context=True),
    dict(rollout="static", tier="bottleneck"),
    dict(rollout="joint", ordinary_latent=True),
    dict(rollout="joint", use_future_gate=False),
    dict(rollout="joint", separate_up_down=False),
    dict(rollout="joint", dynamic_boundary=False, asymmetric_boundary=False),
])
def test_taijiflow_variants_forward_backward(supports, kw):
    model = build_taiji(supports, **kw)
    out = model(_x())
    assert out["pred"].shape == (2, 12, 8)
    assert torch.isfinite(out["pred"]).all()
    _check_backward(model, out)


def test_joint_rollout_shapes(supports):
    model = build_taiji(supports, rollout="joint", tier="bottleneck")
    out = model(_x())
    assert out["z_seq"].shape == (2, 13, 8, 7)      # z_dim = 3 + 4
    assert out["theta_seq"].shape == (2, 13, 8, 5)
    assert out["gate_logits"].shape == (2, 13, 8, 1)


def test_rollout_curriculum(supports):
    model = build_taiji(supports)
    out = model(_x(), max_rollout=3)
    assert out["pred"].shape == (2, 3, 8)


def test_reprojection_semantics(supports):
    """滚动中显式极性与运动分量必须由解码速度重建（语义重投影）。"""
    model = build_taiji(supports, rollout="joint", tier="bottleneck").eval()
    x = _x()
    with torch.no_grad():
        out = model(x)
    v_prev = x[:, -1, :, 0]
    _, u_prev = project_polarity(v_prev - x[:, -2, :, 0], out["theta_seq"][:, 0])
    for k in range(12):
        d1 = out["pred"][:, k] - v_prev
        p, u = project_polarity(d1, out["theta_seq"][:, k + 1])
        assert torch.allclose(out["z_seq"][:, k + 1, :, 0], p, atol=1e-5)
        assert torch.allclose(out["z_seq"][:, k + 1, :, 1],
                              torch.tanh(u - u_prev), atol=1e-5)
        u_prev = u
        v_prev = out["pred"][:, k]


def test_explicit_dims_in_range(supports):
    model = build_taiji(supports).eval()
    with torch.no_grad():
        z = model(_x())["z_seq"]
    assert (z[..., 0] >= 0).all() and (z[..., 0] <= 1).all()    # p_state
    assert (z[..., 1] >= -1).all() and (z[..., 1] <= 1).all()   # q_motion
    assert (z[..., 2] >= 0).all() and (z[..., 2] <= 1).all()    # g_future


def test_strict_decoder_has_no_context_path(supports):
    """严格通路：Decoder 只读 (Q_k, v̂_{k-1}, k)；跨步记忆 = Z 残差维（任务书 §3.2）。"""
    m = build_taiji(supports)  # decoder_context 默认 False
    q_dim, emb = 16, 8
    assert m.decoder.mlp[0].in_features == q_dim + 1 + emb
    assert m.transition.cell.hidden_size == m.residual_dim  # GRU 隐状态 ⊂ Z
    mc = build_taiji(supports, decoder_context=True)
    assert mc.decoder.mlp[0].in_features == q_dim + 1 + 16 + emb  # + hidden_dim


def test_explicit_tier_is_memoryless(supports):
    m = build_taiji(supports, tier="explicit")
    assert m.residual_dim == 0 and m.z_dim == 3
    assert m.transition.cell is None  # 无记忆前馈


@pytest.mark.parametrize("mode", [
    "permute", "permute_polarity", "permute_motion", "permute_future",
    "mean", "zero_residual", "permute_boundary",
])
def test_interventions_change_prediction(supports, mode):
    """细粒度依赖度干预机制必须起作用（任务书 §3.4）。"""
    model = build_taiji(supports).eval()
    x = _x(b=4, seed=3)
    torch.manual_seed(0)
    with torch.no_grad():
        base = model(x)["pred"]
        hit = model(x, explicit_mode=mode)["pred"]
    assert not torch.allclose(base, hit), f"{mode} 干预未影响预测"


def test_scheduled_sampling_train_only(supports):
    """推理路径不得使用 y_norm（泄漏红线，任务书 §8）。"""
    model = build_taiji(supports).eval()
    x = _x()
    y_fake = torch.randn(2, 12, 8) * 100
    with torch.no_grad():
        a = model(x)["pred"]
        b = model(x, y_norm=y_fake, ss_prob=0.9)["pred"]  # eval 模式必须忽略
    assert torch.allclose(a, b)


def test_scheduled_sampling_graph_synchronized(supports, monkeypatch):
    """coin 必须是 [B,1]：同一样本同一步整张图共用同一选择（任务书 §3.2）。"""
    calls = []
    orig = torch.rand

    def spy(*args, **kwargs):
        t = orig(*args, **kwargs)
        calls.append(tuple(t.shape))
        return t

    monkeypatch.setattr(torch, "rand", spy)
    model = build_taiji(supports).train()
    x = _x()
    model(x, y_norm=torch.randn(2, 12, 8), ss_prob=0.5)
    coin_shapes = [s for s in calls if len(s) == 2 and s[0] == 2]
    assert len(coin_shapes) == 12
    assert all(s == (2, 1) for s in coin_shapes), "coin 必须按图同步,不得逐节点采样"
