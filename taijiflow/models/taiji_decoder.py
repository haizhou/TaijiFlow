"""速度解码器（任务书 §3.2、§3.3）。

严格动力学通路（主模型）：Δv̂ = MLP(Q_k, v̂_{k-1}, k-embedding)。
不读 H_t、不直读 M_k / Θ_k——它们必须经 Transition 汇入 Q_k。
decoder_context=True（宽松消融 Taiji-Bottleneck-with-Context）时额外读冻结的 H_t。
"""
import torch
import torch.nn as nn


class SpeedDecoder(nn.Module):
    def __init__(self, q_dim, horizon=12, hidden=64, emb_dim=8, context_dim=0):
        super().__init__()
        self.k_emb = nn.Embedding(horizon, emb_dim)
        self.mlp = nn.Sequential(
            nn.Linear(q_dim + 1 + context_dim + emb_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, 1))

    def forward(self, q, v_prev, k, context=None):
        """q: [B,N,q_dim]；v_prev: [B,N]；context: 冻结 H_t（仅消融）→ Δv̂ [B,N]。"""
        feats = [q, v_prev.unsqueeze(-1)]
        if context is not None:
            feats.append(context)
        emb = self.k_emb.weight[k].expand(q.shape[0], q.shape[1], -1)
        return self.mlp(torch.cat(feats + [emb], dim=-1)).squeeze(-1)


class StaticHead(nn.Module):
    """版本 A：静态邻域一次性多步预测（消融 / 低成本原型，不受严格通路约束）。"""

    def __init__(self, in_dim, horizon=12, hidden=128):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, horizon))

    def forward(self, feats):
        """feats: [B, N, in_dim] → Δv̂ [B, K, N]（相对 v_t 的增量）。"""
        return self.mlp(feats).permute(0, 2, 1)
