"""KV Cache 等价性（任务书 §12 P0）：cache 路径必须与 naive 路径数学等价。

dropout=0 下测试(开启 dropout 时两条路径随机数消耗顺序不同,非 bitwise 一致是正常的,
不代表 cache 错误)。
"""
import pytest
import torch
import torch.nn as nn

from taijiflow.models.causal_attention import CausalTemporalAttention
from taijiflow.models.taiji_causal import TaijiCausal


def _model(supports, **kw):
    p_fwd, p_bwd = supports
    torch.manual_seed(0)
    defaults = dict(num_nodes=8, in_dim=3, p_fwd=p_fwd, p_bwd=p_bwd,
                    d_model=32, heads=2, attn_layers=2, dropout=0.0,
                    msg_dim=16, adaptive_dim=4, prefix_noise_std=0.0)
    defaults.update(kw)
    return TaijiCausal(**defaults)


def _x(b=2, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(b, 12, 8, 3)
    x[..., 1] = torch.rand(b, 12, 8)
    x[..., 2] = 1.0
    return x


def _randomize(m, std=0.5):
    for head in (m.gate_head, m.amp_head):
        nn.init.normal_(head.weight, std=std)
        nn.init.constant_(head.bias, -1.0)


@pytest.mark.parametrize("window", [None, 4])
def test_attention_prefill_step_equals_full(window):
    """注意力层:prefill + 逐步 step 必须等于一次性 full forward。"""
    torch.manual_seed(0)
    attn = CausalTemporalAttention(4, d_model=16, heads=2, layers=2,
                                   dropout=0.0, window=window).eval()
    tokens = torch.randn(2, 20, 3, 4)
    with torch.no_grad():
        full = attn(tokens)
        out_p, cache = attn.prefill(tokens[:, :12])
        outs = [out_p[:, -1]]
        for p in range(12, 20):
            o, cache = attn.step(tokens[:, p], cache, p)
            outs.append(o)
    got = torch.stack(outs, dim=1)  # 位置 11..19
    assert torch.allclose(full[:, 11:], got, atol=1e-5), f"window={window} 不等价"


def test_local4_cache_actually_truncated():
    """Local-4 必须真实裁剪 K/V,不是仅靠 mask（否则没有加速）。"""
    attn = CausalTemporalAttention(4, d_model=16, heads=2, layers=2,
                                   dropout=0.0, window=4).eval()
    tokens = torch.randn(1, 12, 3, 4)
    with torch.no_grad():
        _, cache = attn.prefill(tokens)
        assert cache[0][0].shape[2] == 3  # 只留 window−1 个过去位置
        for p in range(12, 18):
            _, cache = attn.step(tokens[:, 0], cache, p)
            assert cache[0][0].shape[2] == 3


@pytest.mark.parametrize("window", [None, 4])
def test_model_cached_equals_naive(supports, window):
    """完整模型:cache 路径与 naive 路径的全部输出逐项一致。"""
    m = _model(supports, attn_window=window).eval()
    _randomize(m)
    x = _x()
    with torch.no_grad():
        out_c = m(x)  # 默认走 cache 路径
        out_n = m._forward_sequential_naive(x, None, 0.0, "normal", None)
    for key in ("pred", "delta_d", "z_seq", "theta_seq", "gates"):
        assert torch.allclose(out_c[key], out_n[key], atol=1e-5), f"{key} 不等价(window={window})"


def test_gradient_equivalence(supports):
    """dropout=0 下两条路径的参数梯度必须一致（cache 不得 detach）。"""
    m = _model(supports)
    _randomize(m)
    m.train()
    x = _x()

    m._forward_sequential_naive(x, None, 0.0, "normal", None)["pred"].abs().mean().backward()
    ref = {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}
    m.zero_grad(set_to_none=True)

    m(x)["pred"].abs().mean().backward()
    got = {n: p.grad for n, p in m.named_parameters() if p.grad is not None}
    assert set(ref) == set(got)
    for n in ref:
        assert torch.allclose(ref[n], got[n], atol=1e-5, rtol=1e-3), f"{n} 梯度不等价"


def test_parallel_tf_still_equals_cached_sequential(supports):
    """两阶段训练的基石:并行 TF == cache 串行 TF(回归保护)。"""
    m = _model(supports)
    _randomize(m)
    m.train()
    x = _x()
    torch.manual_seed(1)
    y = torch.randn(2, 12, 8)
    out_p = m(x, y_norm=y, ss_prob=1.0, parallel=True)
    out_s = m(x, y_norm=y, ss_prob=1.0, parallel=False)
    assert torch.allclose(out_p["pred"], out_s["pred"], atol=1e-5)


def test_resume_from_last_checkpoint(supports, tmp_path):
    import numpy as np
    from torch.utils.data import DataLoader
    from conftest import make_speed
    from taijiflow.data.dataset import TrafficWindows
    from taijiflow.training.trainer import Trainer

    ds = TrafficWindows(make_speed(t=150, n=8), split="train")
    dl = DataLoader(ds, batch_size=16)
    m = _model(supports)
    tr1 = Trainer(m, ds.scaler, cfg_training={"epochs": 2, "patience": 10},
                  out_dir=str(tmp_path), deadband=ds.deadband)
    tr1.fit(dl, dl, progress=False)
    assert (tmp_path / "last.pt").exists()

    m2 = _model(supports)
    tr2 = Trainer(m2, ds.scaler, cfg_training={"epochs": 4, "patience": 10},
                  out_dir=str(tmp_path), deadband=ds.deadband)
    hist = tr2.fit(dl, dl, progress=False, resume=True)
    assert hist[0]["epoch"] == 2  # 从第 3 个 epoch 继续,而不是从头
    assert np.isfinite(hist[-1]["mae_avg"])
