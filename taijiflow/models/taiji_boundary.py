"""动态太极边界 Θ = {c, r⁻, r⁺, b⁻, b⁺}（任务书 §3.1）。

- 动态中心有界：c = center_max·tanh(·)，center_max 从训练集统计确定
  （约 1–2 倍 deadband，标准化单位）——限制 c 作为自由编码通道的带宽；
- dynamic=False：固定太极消融（c=0，r⁻=r⁺=softplus(标量)，b 为全局参数）；
- asymmetric=False：对称边界消融（r⁺ 恒等于 r⁻）；
- r 经 softplus + r_min 恒为正。
通道顺序常量：C, RNEG, RPOS, BNEG, BPOS。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

C, RNEG, RPOS, BNEG, BPOS = range(5)

# v5 二维相空间边界通道（任务书 §12）
PH_CV, PH_RVN, PH_RVP, PH_CD, PH_RDN, PH_RDP = range(6)


class PhaseBoundaryNet(nn.Module):
    """v5 二维相空间边界 Θ = {c_v, r_v⁻, r_v⁺, c_d, r_d⁻, r_d⁺}（任务书 §12）。

    - 水平中心锚定：c_v = anchor_n + κ_v·tanh(·)，anchor_n 为 per-sensor 训练段
      分位速度（标准化单位，buffer 随 ckpt 保存）——解决 c 的可辨识性；
    - 趋势中心有界：c_d = κ_d·tanh(·)；尺度 softplus + r_min 恒正。
    """

    def __init__(self, in_dim, num_nodes, hidden=64, r_min=0.1, kappa_v=1.0, kappa_d=0.5):
        super().__init__()
        self.r_min = r_min
        self.kappa_v = kappa_v
        self.kappa_d = kappa_d
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 6))
        self.register_buffer("anchor_v", torch.zeros(num_nodes))

    def forward(self, feats):
        """feats: [B, N, in_dim]（N 必须与 anchor 对齐）→ Θ [B, N, 6]。"""
        raw = self.mlp(feats)
        c_v = self.anchor_v + self.kappa_v * torch.tanh(raw[..., 0])
        c_d = self.kappa_d * torch.tanh(raw[..., 3])
        r = [F.softplus(raw[..., i]) + self.r_min for i in (1, 2, 4, 5)]
        return torch.stack([c_v, r[0], r[1], c_d, r[2], r[3]], dim=-1)


class BoundaryNet(nn.Module):
    def __init__(self, in_dim, hidden=64, r_min=0.1, dynamic=True, asymmetric=True,
                 center_max=0.5):
        super().__init__()
        self.r_min = r_min
        self.dynamic = dynamic
        self.asymmetric = asymmetric
        self.center_max = center_max
        if dynamic:
            self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 5))
        else:
            self.r_raw = nn.Parameter(torch.zeros(1))
            self.b = nn.Parameter(torch.zeros(2))

    def forward(self, feats):
        """feats: [B, N, in_dim] → Θ [B, N, 5]。"""
        b_, n_ = feats.shape[0], feats.shape[1]
        if not self.dynamic:
            r = (F.softplus(self.r_raw) + self.r_min).expand(b_, n_)
            zero = feats.new_zeros(b_, n_)
            return torch.stack([zero, r, r,
                                self.b[0].expand(b_, n_), self.b[1].expand(b_, n_)], dim=-1)
        raw = self.mlp(feats)
        c = self.center_max * torch.tanh(raw[..., 0])
        r_neg = F.softplus(raw[..., 1]) + self.r_min
        r_pos = F.softplus(raw[..., 2]) + self.r_min if self.asymmetric else r_neg
        return torch.stack([c, r_neg, r_pos, raw[..., 3], raw[..., 4]], dim=-1)
