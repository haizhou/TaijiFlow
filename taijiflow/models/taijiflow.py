"""TaijiFlow 主模型组装（任务书 §3，v3 严格动力学版）。

显式太极状态（3 维，无冗余）：
  p_state  = σ(u)                 当前极性（相对动态边界的单调双极语义）
  q_motion = tanh(u_k − u_{k-1})  相位运动（阴/阳 × 向外扩/向内收 四象限）
  g_future = σ(gate logit)        未来极性门控（Phase 1 无监督，不称"概率"）
Z = [p_state, q_motion, g_future, r₁..r_R]，z_dim = 3 + R。

严格动力学通路（主模型）：
  步 k 的一切 = f(全图 Z_{k-1}, v̂_{k-1}, k)。
  跨步记忆只存在于 Z 的残差维（= GRU 隐状态，无侧信道）；
  Decoder 只读 (Q_k, v̂_{k-1}, k)，M/Θ 经 Transition 汇入 Q_k；
  H_t 只用于初始化 Z_t / Θ_t / g_0。
decoder_context=True：宽松消融（Decoder 额外读冻结 H_t），不是论文主模型。

- rollout='static'：版本 A（一次性多步，消融/原型）；
- ordinary_latent=True：归因基线（同骨架同维自由状态，GRU 隐状态=整个 Z）；
- tier：explicit（R=0，无记忆前馈转移）/ bottleneck（主模型 R=4）/ unconstrained（R=32）。
- explicit_mode 干预（任务书 §3.4，仅评估用）：作用于每个滚动步、在 DirectionalGNN_z
  之前，打乱会传播进消息/边界/转移/预测：
  normal | permute（3 显式维）| permute_polarity | permute_motion | permute_future
  | mean | zero_residual | permute_boundary（Θ 沿 batch 置换）。

scheduled sampling 全图同步（任务书 §3.2）：coin 形状 [B,1]，同一样本同一步
所有节点共用同一选择；仅训练用，推理 ε=0。

约定：内部一律标准化速度单位；valid 掩码是输入 x 的最后一个特征通道。
"""
import torch
import torch.nn as nn

from .temporal_encoder import TemporalEncoder
from .directional_gnn import DirectionalMessages
from .taiji_boundary import BoundaryNet, BNEG
from .taiji_projection import project_polarity
from .taiji_transition import TaijiTransition
from .taiji_decoder import SpeedDecoder, StaticHead

_TIER_RESIDUAL = {"explicit": 0, "bottleneck": 4, "unconstrained": 32}
_PERMUTE_SLICES = {"permute": (0, 3), "permute_polarity": (0, 1),
                   "permute_motion": (1, 2), "permute_future": (2, 3)}
_MODES = {"normal", "mean", "zero_residual", "permute_boundary"} | set(_PERMUTE_SLICES)


class TaijiFlow(nn.Module):
    def __init__(self, num_nodes, in_dim, p_fwd, p_bwd, horizon=12,
                 hidden_dim=32, msg_dim=32, q_dim=32,
                 tier="bottleneck", residual_dim=None, rollout="joint",
                 ordinary_latent=False, decoder_context=False,
                 separate_up_down=True, adaptive_dim=10,
                 dynamic_boundary=True, asymmetric_boundary=True,
                 use_future_gate=True, r_min=0.1, center_max=0.5):
        super().__init__()
        assert tier in _TIER_RESIDUAL and rollout in ("joint", "static")
        self.horizon = horizon
        self.tier = tier
        self.rollout = rollout
        self.ordinary_latent = ordinary_latent
        self.decoder_context = decoder_context
        self.use_future_gate = use_future_gate
        R = _TIER_RESIDUAL[tier] if residual_dim is None else residual_dim
        if tier == "explicit":
            R = 0
        self.residual_dim = R
        self.z_dim = 3 + R

        gnn_kw = dict(p_fwd=p_fwd, p_bwd=p_bwd, order=2, num_nodes=num_nodes,
                      adaptive_dim=adaptive_dim, separate_up_down=separate_up_down)
        bnd_kw = dict(r_min=r_min, dynamic=dynamic_boundary,
                      asymmetric=asymmetric_boundary, center_max=center_max)
        self.encoder = TemporalEncoder(in_dim, hidden_dim)
        self.dir_h = DirectionalMessages(hidden_dim, msg_dim, **gnn_kw)
        ctx_dim = hidden_dim + 2 * msg_dim
        if ordinary_latent:
            self.lat0 = nn.Linear(ctx_dim, self.z_dim)
        else:
            self.boundary0 = BoundaryNet(ctx_dim, **bnd_kw)
            if use_future_gate:
                self.gate0 = nn.Linear(ctx_dim + 2, 1)
            if R > 0:
                self.res0 = nn.Linear(hidden_dim, R)
            self.boundary_roll = BoundaryNet(self.z_dim + 2 * msg_dim, **bnd_kw)

        self.dir_z = DirectionalMessages(self.z_dim, msg_dim, **gnn_kw)
        self.transition = TaijiTransition(
            self.z_dim, msg_dim, theta_dim=5,
            residual_dim=(self.z_dim if ordinary_latent else R), q_dim=q_dim)
        self.decoder = SpeedDecoder(q_dim, horizon=horizon,
                                    context_dim=hidden_dim if decoder_context else 0)
        if rollout == "static":
            self.static_head = StaticHead(ctx_dim + self.z_dim, horizon=horizon)

    # ---- 依赖度干预（任务书 §3.4）----
    def _explicit_transform(self, z, mode):
        if mode in ("normal", "permute_boundary"):
            return z
        if mode == "zero_residual":
            return torch.cat([z[..., :3], torch.zeros_like(z[..., 3:])], dim=-1)
        if mode == "mean":
            m = z[..., :3].mean(dim=0, keepdim=True).expand(z.shape[0], -1, -1)
            return torch.cat([m, z[..., 3:]], dim=-1)
        a, b = _PERMUTE_SLICES[mode]
        idx = torch.randperm(z.shape[0], device=z.device)
        z2 = z.clone()
        z2[..., a:b] = z[idx][..., a:b]
        return z2

    def _theta_transform(self, theta, mode):
        if mode == "permute_boundary":
            return theta[torch.randperm(theta.shape[0], device=theta.device)]
        return theta

    def forward(self, x, y_norm=None, ss_prob=0.0, explicit_mode="normal", max_rollout=None):
        """x: [B, T, N, F]（最后一个特征通道 = valid 掩码）。

        y_norm: [B, K, N] 标准化真值，仅训练时 scheduled sampling 用
        （推理必须为 None 或 ss_prob=0；泄漏的定义是测试时输入含未来信息，任务书 §8）。
        返回 pred [B, K, N]（标准化单位）及 z / Θ / gate 序列。
        """
        assert explicit_mode in _MODES, f"未知 explicit_mode: {explicit_mode}"
        B, _, N, _ = x.shape
        K = min(max_rollout or self.horizon, self.horizon)
        v_t = x[:, -1, :, 0]
        d1_t = v_t - x[:, -2, :, 0]
        d1_prev = x[:, -2, :, 0] - x[:, -3, :, 0]

        H = self.encoder(x)
        mu, md = self.dir_h(H)
        ctx = torch.cat([H, mu, md], dim=-1)

        u_prev = None
        if self.ordinary_latent:
            z = torch.tanh(self.lat0(ctx))
            theta0 = x.new_zeros(B, N, 5)
            g0_logit = x.new_zeros(B, N, 1)
        else:
            theta0 = self._theta_transform(self.boundary0(ctx), explicit_mode)
            p0, u0 = project_polarity(d1_t, theta0)
            _, u_m1 = project_polarity(d1_prev, theta0)  # t-1 复用 Θ_t（历史逐步边界暂不生成）
            qm0 = torch.tanh(u0 - u_m1)
            if self.use_future_gate:
                g0_logit = self.gate0(torch.cat([ctx, theta0[..., BNEG:]], dim=-1))
                g0 = torch.sigmoid(g0_logit)
            else:
                g0_logit = x.new_zeros(B, N, 1)
                g0 = x.new_zeros(B, N, 1)
            r0 = torch.tanh(self.res0(H)) if self.residual_dim > 0 else x.new_zeros(B, N, 0)
            z = torch.cat([p0.unsqueeze(-1), qm0.unsqueeze(-1), g0, r0], dim=-1)
            u_prev = u0
        z = self._explicit_transform(z, explicit_mode)

        if self.rollout == "static":
            dv = self.static_head(torch.cat([ctx, z], dim=-1))  # [B, horizon, N]
            pred = v_t.unsqueeze(1) + dv[:, :K]
            return {"pred": pred, "z_seq": z.unsqueeze(1),
                    "theta_seq": theta0.unsqueeze(1), "gate_logits": g0_logit.unsqueeze(1)}

        use_tf = self.training and y_norm is not None and ss_prob > 0
        v_prev = v_t
        preds, zs, thetas, gates = [], [z], [theta0], [g0_logit]

        for k in range(K):
            mu_k, md_k = self.dir_z(z)
            if self.ordinary_latent:
                theta_k = x.new_zeros(B, N, 5)
            else:
                theta_k = self._theta_transform(
                    self.boundary_roll(torch.cat([z, mu_k, md_k], dim=-1)), explicit_mode)
            r_prev = z if self.ordinary_latent else z[..., 3:]
            r_k, g_logit, q = self.transition(z, mu_k, md_k, theta_k, r_prev)
            if not self.use_future_gate:
                g_logit = torch.zeros_like(g_logit)

            dv_k = self.decoder(q, v_prev, k, context=H if self.decoder_context else None)
            v_k = v_prev + dv_k
            preds.append(v_k)

            # scheduled sampling：全图同步 coin [B,1]，同一样本同一步所有节点共用
            if use_tf:
                coin = (torch.rand(B, 1, device=x.device) < ss_prob).float()
                v_used = coin * y_norm[:, k] + (1.0 - coin) * v_k
            else:
                v_used = v_k

            if self.ordinary_latent:
                z = r_k  # 自由潜在状态（GRU 隐状态即整个 Z，保持骨架一致）
            else:
                # 语义重投影：显式维由解码速度重建的差分构造，不允许自由生成
                p_k, u_k = project_polarity(v_used - v_prev, theta_k)
                qm_k = torch.tanh(u_k - u_prev)
                u_prev = u_k
                g_k = torch.sigmoid(g_logit) if self.use_future_gate else torch.zeros_like(g_logit)
                z = torch.cat([p_k.unsqueeze(-1), qm_k.unsqueeze(-1), g_k, r_k], dim=-1)
            z = self._explicit_transform(z, explicit_mode)
            v_prev = v_used
            zs.append(z)
            thetas.append(theta_k)
            gates.append(g_logit)

        return {"pred": torch.stack(preds, dim=1),          # [B, K, N]
                "z_seq": torch.stack(zs, dim=1),            # [B, K+1, N, z_dim]
                "theta_seq": torch.stack(thetas, dim=1),    # [B, K+1, N, 5]
                "gate_logits": torch.stack(gates, dim=1)}   # [B, K+1, N, 1]
