"""太极状态转移（任务书 §3.2）。

跨步记忆 = Z 的残差维本身：GRUCell 的隐状态维度就是 residual_dim，
Z 之外不存在任何跨步侧信道（H_t 初始化的 32 维 GRU 隐状态已废除）。
R=0（explicit 档）时转移为无记忆前馈。

另输出：
- g_logit：未来极性门控 logit（Phase 1 无监督，只称"门控"不称"概率"）；
- Q_k：无记忆工作表示（宽度 q_dim），是 Decoder 的唯一状态入口——
  M、Θ 只能经此影响预测，不得直连 Decoder（严格动力学通路）。
"""
import torch
import torch.nn as nn


class TaijiTransition(nn.Module):
    def __init__(self, z_dim, msg_dim, theta_dim=5, residual_dim=4, q_dim=32):
        super().__init__()
        self.residual_dim = residual_dim
        in_dim = z_dim + 2 * msg_dim + theta_dim
        self.cell = nn.GRUCell(in_dim, residual_dim) if residual_dim > 0 else None
        full = in_dim + residual_dim
        self.gate_head = nn.Linear(full, 1)
        self.q_net = nn.Sequential(nn.Linear(full, q_dim), nn.ReLU(), nn.Linear(q_dim, q_dim))

    def forward(self, z, m_up, m_down, theta, r_prev):
        """z [B,N,z]; r_prev [B,N,R]（= Z 的残差维）→ (r_k, g_logit [B,N,1], q [B,N,q_dim])。"""
        b_, n_ = z.shape[0], z.shape[1]
        inp = torch.cat([z, m_up, m_down, theta], dim=-1)
        if self.cell is not None:
            r = self.cell(inp.reshape(b_ * n_, -1),
                          r_prev.reshape(b_ * n_, -1)).reshape(b_, n_, -1)
        else:
            r = z.new_zeros(b_, n_, 0)
        full = torch.cat([inp, r], dim=-1)
        return r, self.gate_head(full), self.q_net(full)
