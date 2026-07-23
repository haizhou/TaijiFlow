"""TaijiResidual（任务书 §11，v4）：冻结强基线 + 显式太极状态的趋势残差修正器。

    V̂_k = V̂_base_k + C_k
    δd_k = G⁺_k·A⁺_k − G⁻_k·A⁻_k        趋势增量：转阳门只能上调斜率，转阴门只能下调
    C_k  = c_max·tanh(Σ_{j≤k} δd_j / c_max)   有界累积，c_max 由训练集残差统计确定（buffer 随 ckpt 保存）

约束（防旁路，任务书 §11）：
- 门控/幅度头只读 [s_{k-1}, Θ_k, e_k]，s = [p_state, q_motion, g_future] 3 维显式状态；
- 禁止读取基础模型隐藏态、原始速度历史、自由残差向量、自由 Transition 隐状态；
- 基础模型永远冻结且强制 eval（BatchNorm 统计不更新，train() 已重载）；
- 状态由**修正后**速度链重投影更新（跟踪模型真实输出轨迹）。

零初始化：gate/amp 末层 W=0、bias=gate_bias/amp_bias（默认 −4/−8）。
W=0 时 G⁺A⁺ 与 G⁻A⁻ 逐点相等而抵消 → 初始修正精确为 0，V̂ ≡ V̂_base（有单元测试）；
梯度经 softplus′(amp_bias)·σ(gate_bias) 仍非零。若阶段一学习停滞，可上调 bias（配置项）。

branch：
  taiji — 语义重投影更新（正式模型）；
  free  — 严格同构对照：同维自由状态由同规模 Transition 自由更新，其余全部相同；
  mlp   — 无图无滚动对照：编码器直接输出 12 步残差（回答"滚动是否必要"）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .temporal_encoder import TemporalEncoder
from .directional_gnn import DirectionalMessages
from .taiji_boundary import BoundaryNet, BNEG
from .taiji_projection import project_polarity

_PERMUTE_SLICES = {"permute": (0, 3), "permute_polarity": (0, 1),
                   "permute_motion": (1, 2), "permute_future": (2, 3)}
_MODES = {"normal", "mean", "permute_boundary", "zero_residual"} | set(_PERMUTE_SLICES)


def _zero_head(linear: nn.Linear, bias: float):
    nn.init.zeros_(linear.weight)
    nn.init.constant_(linear.bias, bias)


class TaijiResidual(nn.Module):
    def __init__(self, num_nodes, in_dim, p_fwd, p_bwd, base: nn.Module, horizon=12,
                 branch="taiji", hidden_dim=32, msg_dim=32, emb_dim=8,
                 adaptive_dim=10, separate_up_down=True, r_min=0.1, center_max=0.5,
                 c_max=1.0, amp_bias=-8.0, gate_bias=-4.0):
        super().__init__()
        assert branch in ("taiji", "free", "mlp")
        self.branch = branch
        self.horizon = horizon
        self.base = base
        for p_ in self.base.parameters():
            p_.requires_grad_(False)
        self.base.eval()
        self.register_buffer("c_max", torch.tensor(float(c_max)))

        self.encoder = TemporalEncoder(in_dim, hidden_dim)
        if branch == "mlp":
            self.mlp_head = nn.Sequential(nn.Linear(hidden_dim, 128), nn.ReLU(),
                                          nn.Linear(128, horizon))
            _zero_head(self.mlp_head[-1], 0.0)
            return

        gnn_kw = dict(p_fwd=p_fwd, p_bwd=p_bwd, order=2, num_nodes=num_nodes,
                      adaptive_dim=adaptive_dim, separate_up_down=separate_up_down)
        self.dir_h = DirectionalMessages(hidden_dim, msg_dim, **gnn_kw)
        self.dir_z = DirectionalMessages(3, msg_dim, **gnn_kw)
        ctx_dim = hidden_dim + 2 * msg_dim
        if branch == "taiji":
            self.boundary0 = BoundaryNet(ctx_dim, r_min=r_min, center_max=center_max)
            self.boundary_roll = BoundaryNet(3 + 2 * msg_dim, r_min=r_min, center_max=center_max)
            self.g0_head = nn.Linear(ctx_dim + 2, 1)
        else:  # free：同构对照,θ 生成网与 BoundaryNet 同尺寸但无约束
            self.state0 = nn.Linear(ctx_dim, 3)
            self.theta0_net = nn.Sequential(nn.Linear(ctx_dim, 64), nn.ReLU(), nn.Linear(64, 5))
            self.theta_roll = nn.Sequential(nn.Linear(3 + 2 * msg_dim, 64), nn.ReLU(), nn.Linear(64, 5))
            self.trans_free = nn.Linear(1 + 5 + 3, 3)

        head_in = 3 + 5 + emb_dim
        self.k_emb = nn.Embedding(horizon, emb_dim)
        self.gate_head = nn.Linear(head_in, 2)   # [G⁺, G⁻] logits
        self.amp_head = nn.Linear(head_in, 2)    # [A⁺, A⁻] raw
        _zero_head(self.gate_head, gate_bias)
        _zero_head(self.amp_head, amp_bias)
        if branch == "taiji":
            self.g_head = nn.Linear(head_in, 1)  # g_future 更新,只读同样受限的输入

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()  # 基础模型永远 eval:BatchNorm 统计不得更新
        return self

    @torch.no_grad()
    def fit_c_max(self, loader, device, max_batches=50, q=0.95):
        """c_max = 训练集 |残差| 的 q 分位数（标准化单位）。只用训练集（任务书 §8）。"""
        vals = []
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            x = batch["x"].to(device)
            base = self.base(x)["pred"]
            r = (batch["y_norm"].to(device) - base).abs()
            vals.append(r[batch["y_mask"].to(device)].cpu())
        self.c_max.fill_(max(torch.quantile(torch.cat(vals), q).item(), 1e-3))
        return self.c_max.item()

    # ---- 依赖度干预 ----
    def _transform(self, s, mode):
        if mode in ("normal", "permute_boundary", "zero_residual"):
            return s  # zero_residual 对本模型是空操作(无残差维),保留以兼容接口
        if mode == "mean":
            return s.mean(dim=0, keepdim=True).expand_as(s)
        a, b = _PERMUTE_SLICES[mode]
        idx = torch.randperm(s.shape[0], device=s.device)
        s2 = s.clone()
        s2[..., a:b] = s[idx][..., a:b]
        return s2

    def _theta(self, theta, mode):
        if mode == "permute_boundary":
            return theta[torch.randperm(theta.shape[0], device=theta.device)]
        return theta

    def forward(self, x, explicit_mode="normal", **kwargs):
        assert explicit_mode in _MODES, f"未知 explicit_mode: {explicit_mode}"
        with torch.no_grad():
            base = self.base(x)["pred"].detach()  # [B, K, N] 标准化单位
        b_, _, n_, _ = x.shape
        H = self.encoder(x)

        if self.branch == "mlp":
            C = self.mlp_head(H).permute(0, 2, 1)  # [B, K, N]
            return {"pred": base + C, "correction": C, "delta_d": C, "base_pred": base}

        mu, md = self.dir_h(H)
        ctx = torch.cat([H, mu, md], dim=-1)
        v_t = x[:, -1, :, 0]
        if self.branch == "taiji":
            theta0 = self._theta(self.boundary0(ctx), explicit_mode)
            p0, u0 = project_polarity(v_t - x[:, -2, :, 0], theta0)
            _, u_m1 = project_polarity(x[:, -2, :, 0] - x[:, -3, :, 0], theta0)
            qm0 = torch.tanh(u0 - u_m1)
            g0 = torch.sigmoid(self.g0_head(torch.cat([ctx, theta0[..., BNEG:]], dim=-1))).squeeze(-1)
            s = torch.stack([p0, qm0, g0], dim=-1)
            u_prev = u0
        else:
            theta0 = self._theta(self.theta0_net(ctx), explicit_mode)
            s = torch.tanh(self.state0(ctx))
            u_prev = None
        s = self._transform(s, explicit_mode)

        cum = torch.zeros(b_, n_, device=x.device)
        v_prev = v_t
        preds, dds, cors, gates_seq = [], [], [], []
        states, thetas = [s], [theta0]

        for k in range(self.horizon):
            mu_k, md_k = self.dir_z(s)
            zin = torch.cat([s, mu_k, md_k], dim=-1)
            theta_k = self._theta(
                self.boundary_roll(zin) if self.branch == "taiji" else self.theta_roll(zin),
                explicit_mode)
            e = self.k_emb.weight[k].expand(b_, n_, -1)
            feats = torch.cat([s, theta_k, e], dim=-1)  # 只含显式状态、边界、跨度
            G = torch.sigmoid(self.gate_head(feats))    # [B, N, 2]
            A = F.softplus(self.amp_head(feats))        # [B, N, 2]
            dd = G[..., 0] * A[..., 0] - G[..., 1] * A[..., 1]
            cum = cum + dd
            c_k = self.c_max * torch.tanh(cum / self.c_max.clamp(min=1e-6))
            v_k = base[:, k] + c_k
            preds.append(v_k)
            dds.append(dd)
            cors.append(c_k)
            gates_seq.append(G)

            # 状态由修正后的最终速度链重投影/更新
            d_hat = v_k - v_prev
            if self.branch == "taiji":
                p_k, u_k = project_polarity(d_hat, theta_k)
                qm_k = torch.tanh(u_k - u_prev)
                u_prev = u_k
                g_k = torch.sigmoid(self.g_head(feats)).squeeze(-1)
                s = torch.stack([p_k, qm_k, g_k], dim=-1)
            else:
                s = torch.tanh(self.trans_free(
                    torch.cat([d_hat.unsqueeze(-1), theta_k, s], dim=-1)))
            s = self._transform(s, explicit_mode)
            v_prev = v_k
            states.append(s)
            thetas.append(theta_k)

        return {"pred": torch.stack(preds, dim=1),        # [B, K, N]
                "correction": torch.stack(cors, dim=1),   # [B, K, N] 水平修正 C_k
                "delta_d": torch.stack(dds, dim=1),       # [B, K, N] 趋势增量(稀疏损失作用于此)
                "base_pred": base,
                "gates": torch.stack(gates_seq, dim=1),   # [B, K, N, 2]
                "z_seq": torch.stack(states, dim=1),
                "theta_seq": torch.stack(thetas, dim=1)}
