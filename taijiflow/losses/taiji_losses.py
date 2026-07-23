"""辅助损失（任务书 §5）。第一阶段默认全部权重为 0。"""
import torch
import torch.nn.functional as F


def focal_bce_with_logits(logits, target, ignore=None, alpha=0.25, gamma=2.0):
    """转向损失：focal BCE，应对事件类别不平衡。"""
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = torch.where(target > 0.5, p, 1.0 - p)
    at = torch.where(target > 0.5, torch.full_like(p, alpha), torch.full_like(p, 1.0 - alpha))
    loss = at * (1.0 - pt).pow(gamma) * ce
    if ignore is not None:
        keep = (~ignore).float()
        return (loss * keep).sum() / keep.sum().clamp(min=1.0)
    return loss.mean()


def polarity_bce(p_state, dv_true, valid_pair, deadband):
    """极性一致性：p_state ∈ (0,1) 对 (Δv > 0) 的 BCE。

    |Δv| ≤ deadband（训练集分位数）或无效对不参与，避免把噪声波动强制分类。
    """
    target = (dv_true > 0).float()
    keep = (valid_pair & (dv_true.abs() > deadband)).float()
    p = p_state.clamp(1e-6, 1.0 - 1e-6)
    loss = -(target * p.log() + (1.0 - target) * (1.0 - p).log())
    return (loss * keep).sum() / keep.sum().clamp(min=1.0)


def boundary_smoothness(theta_seq, w=None):
    """冲击条件化边界平滑：Σ w_t‖Θ_t − Θ_{t-1}‖₁。

    theta_seq: [B, K+1, N, 5]；w: [B, K, N]，必须是数据的固定函数（不可对模型参数求导）。
    """
    diff = (theta_seq[:, 1:] - theta_seq[:, :-1]).abs().sum(-1)
    if w is not None:
        assert not w.requires_grad, "w_t 必须与模型参数无关（任务书 §5）"
        diff = diff * w
    return diff.mean()


def shock_weights(dv_abs, adj_norm, tau):
    """w_t = exp(−邻域|Δv|/τ)。纯数据函数，no_grad。

    dv_abs: [B, K, N] 观测速度变化幅度（原始单位）；adj_norm: [N, N] 行归一化邻接；
    tau: 训练集统计确定的温度。
    """
    with torch.no_grad():
        agg = torch.einsum("bkn,mn->bkm", dv_abs, adj_norm)
        return torch.exp(-agg / max(tau, 1e-6))
