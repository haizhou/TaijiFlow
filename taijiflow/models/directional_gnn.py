"""方向化图消息（任务书 §3、§6.3）。

P_bwd（行归一化 Wᵀ）汇聚上游邻居 → m_up；
P_fwd（行归一化 W）汇聚下游邻居 → m_down。
separate_up_down=False 时两方向共用对称化矩阵（No-Direction 消融）；
adaptive_dim>0 时加自适应邻接（上游用其转置）。

注意（任务书 §6.3）：方向性本身不是卖点，增量在于 m_up/m_down 调制边界 Θ。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DirectionalMessages(nn.Module):
    def __init__(self, in_dim, msg_dim, p_fwd, p_bwd, order=2,
                 num_nodes=None, adaptive_dim=0, separate_up_down=True):
        super().__init__()
        p_fwd = torch.as_tensor(p_fwd, dtype=torch.float32)
        p_bwd = torch.as_tensor(p_bwd, dtype=torch.float32)
        if not separate_up_down:
            sym = p_fwd + p_bwd
            sym = sym / sym.sum(1, keepdim=True).clamp(min=1e-8)
            p_fwd = p_bwd = sym
        self.register_buffer("p_fwd", p_fwd)
        self.register_buffer("p_bwd", p_bwd)
        self.order = order
        self.separate_up_down = separate_up_down
        self.adaptive = adaptive_dim > 0
        if self.adaptive:
            assert num_nodes is not None
            self.e1 = nn.Parameter(torch.randn(num_nodes, adaptive_dim) * 0.1)
            self.e2 = nn.Parameter(torch.randn(num_nodes, adaptive_dim) * 0.1)
        mult = order * (2 if self.adaptive else 1)
        self.lin_up = nn.Linear(in_dim * mult, msg_dim)
        self.lin_down = nn.Linear(in_dim * mult, msg_dim)

    def _diffuse(self, s, p):
        outs, cur = [], s
        for _ in range(self.order):
            cur = torch.einsum("vw,bwd->bvd", p, cur)
            outs.append(cur)
        return outs

    def forward(self, s):
        """s: [B, N, D] → (m_up, m_down)，各 [B, N, msg_dim]。"""
        up_feats = self._diffuse(s, self.p_bwd)
        down_feats = self._diffuse(s, self.p_fwd)
        if self.adaptive:
            adp = F.softmax(F.relu(self.e1 @ self.e2.t()), dim=1)
            if not self.separate_up_down:
                adp = 0.5 * (adp + adp.t())
            up_feats += self._diffuse(s, adp.t())
            down_feats += self._diffuse(s, adp)
        m_up = F.relu(self.lin_up(torch.cat(up_feats, dim=-1)))
        m_down = F.relu(self.lin_down(torch.cat(down_feats, dim=-1)))
        return m_up, m_down
