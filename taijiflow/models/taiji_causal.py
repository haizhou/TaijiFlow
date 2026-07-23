"""TaijiFlow-Causal（任务书 §12，v5）：GPT 式因果生成 + 太极门控趋势修正。

每个未来步：
  1. 因果时间注意力读取 [真实历史 + 已生成预测] 的完整前缀（序列记忆交还给前缀，
     太极状态不再承担记忆——对 Strict zero_residual D=0.91 的回应）；
  2. 方向图传播（每步重新看到邻居当前预测轨迹）；
  3. 邻居塑造二维相空间边界 Θ = {c_v(锚定), r_v±, c_d, r_d±}；
  4. v5 状态 [p_level, p_trend, q_motion, f_future] 由**最近 4 点平滑斜率**投影
     （与事件定义同算子，不用单步差分）；
  5. 预测 = 基础路 f_base(T, M, e) + 太极门控趋势修正 G⁺A⁺−G⁻A⁻(Z, Θ, e)。

结构性防旁路（信息冗余问题的解法）：Z/Θ 不作为 decoder 普通输入——太极路是**唯一
的门控修正通道**，只读 [Z, Θ, e]，零初始化（W=0 + bias −4/−8 → 初始严格等于纯
causal 基础模型）。branch=free 为严格同构对照（自由状态换太极投影，其余相同）；
branch=none 为纯基础路消融。

训练两阶段（trainer 调度）：ss_prob≥0.999 → 并行 causal teacher forcing（12 位置
一次前向，快）；退火期 → 串行前缀替换，coin [B,1] 全图同步（禁止节点级真假混合，
否则真值经图传播泄给邻居）。推理恒为串行自回归（eval 模式忽略 y_norm）。
并行/串行 TF 等价性有专门测试（causal decoder 最经典的静默 bug 源）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .causal_attention import CausalTemporalAttention
from .directional_gnn import DirectionalMessages
from .taiji_boundary import PhaseBoundaryNet
from .taiji_projection import project_phase2d

# 4 点最小二乘斜率权重(与 events.SLOPE_W4 一致)
_SLOPE_W = (-0.3, -0.1, 0.1, 0.3)
_PERMUTE_SLICES = {"permute": (0, 4), "permute_level": (0, 1), "permute_trend": (1, 2),
                   "permute_motion": (2, 3), "permute_future": (3, 4)}
_MODES = {"normal", "mean", "permute_boundary"} | set(_PERMUTE_SLICES)


def _zero_head(linear: nn.Linear, bias: float):
    nn.init.zeros_(linear.weight)
    nn.init.constant_(linear.bias, bias)


def _slope(values):
    """values: list/tuple of 4 个 [B, N] → 4 点最小二乘斜率。"""
    return sum(w * v for w, v in zip(_SLOPE_W, values))


class TaijiCausal(nn.Module):
    def __init__(self, num_nodes, in_dim, p_fwd, p_bwd, horizon=12, branch="taiji",
                 d_model=64, heads=4, attn_layers=2, attn_window=None, dropout=0.1,
                 msg_dim=32, emb_dim=8, adaptive_dim=10, separate_up_down=True,
                 r_min=0.1, kappa_v=1.0, kappa_d=0.5, c_max=1.0,
                 amp_bias=-8.0, gate_bias=-4.0, prefix_noise_std=0.0,
                 t_in=12, tod_step=1.0 / 288):
        super().__init__()
        assert branch in ("taiji", "free", "none")
        self.branch = branch
        self.horizon = horizon
        self.t_in = t_in
        self.has_tod = in_dim >= 3  # 特征约定 [v, tod, valid]或[v, valid]
        self.tod_step = tod_step
        self.prefix_noise_std = prefix_noise_std
        self.register_buffer("c_max", torch.tensor(float(c_max)))

        tok_dim = in_dim + 1  # + is_generated 标志位
        self.attn = CausalTemporalAttention(tok_dim, d_model, heads, attn_layers,
                                            max_len=t_in + horizon, dropout=dropout,
                                            window=attn_window)
        self.dir_t = DirectionalMessages(d_model, msg_dim, p_fwd=p_fwd, p_bwd=p_bwd,
                                         order=2, num_nodes=num_nodes,
                                         adaptive_dim=adaptive_dim,
                                         separate_up_down=separate_up_down)
        ctx_dim = d_model + 2 * msg_dim
        self.k_emb = nn.Embedding(horizon, emb_dim)
        self.base_head = nn.Sequential(nn.Linear(ctx_dim + emb_dim, 64), nn.ReLU(),
                                       nn.Linear(64, 1))
        if branch == "taiji":
            self.boundary = PhaseBoundaryNet(ctx_dim, num_nodes, r_min=r_min,
                                             kappa_v=kappa_v, kappa_d=kappa_d)
            self.f_head = nn.Linear(3 + 6 + emb_dim, 1)
        elif branch == "free":
            self.theta_net = nn.Sequential(nn.Linear(ctx_dim, 64), nn.ReLU(), nn.Linear(64, 6))
            self.state_lin = nn.Linear(3 + 6, 4)  # [v, β, Δβ] + θ_free → 自由 4 维
        if branch != "none":
            head_in = 4 + 6 + emb_dim  # 只读 [Z, Θ, e],不读 T/M(结构性防旁路)
            self.gate_head = nn.Linear(head_in, 2)
            self.amp_head = nn.Linear(head_in, 2)
            _zero_head(self.gate_head, gate_bias)
            _zero_head(self.amp_head, amp_bias)

    def set_level_anchor(self, values):
        """per-sensor 临界速度锚点（训练段分位数，标准化单位）。"""
        assert self.branch == "taiji"
        self.boundary.anchor_v.copy_(torch.as_tensor(values, dtype=torch.float32,
                                                     device=self.boundary.anchor_v.device))

    # ---- 依赖度干预 ----
    def _transform(self, z, mode):
        if mode in ("normal", "permute_boundary"):
            return z
        if mode == "mean":
            return z.mean(dim=0, keepdim=True).expand_as(z)
        a, b = _PERMUTE_SLICES[mode]
        idx = torch.randperm(z.shape[0], device=z.device)
        z2 = z.clone()
        z2[..., a:b] = z[idx][..., a:b]
        return z2

    def _theta_t(self, theta, mode):
        if mode == "permute_boundary":
            return theta[torch.randperm(theta.shape[0], device=theta.device)]
        return theta

    # ---- 单步预测核心（并行路折叠 batch 复用同一实现）----
    def _predict(self, t_pos, v_cur, beta, beta_prev, e, mode):
        mu, md = self.dir_t(t_pos)
        ctx = torch.cat([t_pos, mu, md], dim=-1)
        b_, n_ = v_cur.shape
        if self.branch == "none":
            z = v_cur.new_zeros(b_, n_, 4)
            theta = v_cur.new_zeros(b_, n_, 6)
            gates = v_cur.new_zeros(b_, n_, 2)
            dd = torch.zeros_like(v_cur)
        else:
            if self.branch == "taiji":
                theta = self._theta_t(self.boundary(ctx), mode)
                p_l, p_t, _, u_d = project_phase2d(v_cur, beta, theta)
                _, _, _, u_d_prev = project_phase2d(v_cur, beta_prev, theta)  # 复用同步 Θ(近似)
                qm = torch.tanh(u_d - u_d_prev)
                f = torch.tanh(self.f_head(torch.cat(
                    [p_l.unsqueeze(-1), p_t.unsqueeze(-1), qm.unsqueeze(-1), theta, e],
                    dim=-1))).squeeze(-1)
                z = torch.stack([p_l, p_t, qm, f], dim=-1)
            else:
                theta = self._theta_t(self.theta_net(ctx), mode)
                z = torch.tanh(self.state_lin(torch.cat(
                    [v_cur.unsqueeze(-1), beta.unsqueeze(-1),
                     (beta - beta_prev).unsqueeze(-1), theta], dim=-1)))
            z = self._transform(z, mode)
            feats = torch.cat([z, theta, e], dim=-1)
            gates = torch.sigmoid(self.gate_head(feats))
            amps = F.softplus(self.amp_head(feats))
            dd = gates[..., 0] * amps[..., 0] - gates[..., 1] * amps[..., 1]
            dd = self.c_max * torch.tanh(dd / self.c_max.clamp(min=1e-6))
        delta_base = self.base_head(torch.cat([ctx, e], dim=-1)).squeeze(-1)
        return v_cur + delta_base + dd, dd, z, theta, gates

    # ---- token 构造 ----
    def _history_tokens(self, x):
        return torch.cat([x, torch.zeros_like(x[..., :1])], dim=-1)  # is_gen=0

    def _future_token(self, v, tod):
        feats = [v.unsqueeze(-1)]
        if self.has_tod:
            feats.append(tod.unsqueeze(-1))
        ones = torch.ones_like(v).unsqueeze(-1)
        feats += [ones, ones]  # valid=1, is_gen=1
        return torch.cat(feats, dim=-1)

    def forward(self, x, y_norm=None, ss_prob=0.0, explicit_mode="normal",
                max_rollout=None, parallel=None):
        """eval 模式恒为串行自回归且忽略 y_norm（泄漏红线）。

        训练时 ss_prob≥0.999 → 并行 causal TF；否则串行前缀替换（coin 全图同步）。
        """
        assert explicit_mode in _MODES, f"未知 explicit_mode: {explicit_mode}"
        use_tf = self.training and y_norm is not None
        if parallel is None:
            parallel = use_tf and ss_prob >= 0.999
        if parallel and use_tf:
            return self._forward_parallel(x, y_norm, explicit_mode, max_rollout)
        return self._forward_sequential(x, y_norm if use_tf else None,
                                        ss_prob if use_tf else 0.0,
                                        explicit_mode, max_rollout)

    def _forward_parallel(self, x, y_norm, mode, max_rollout):
        b_, t_, n_, _ = x.shape
        k_full = self.horizon
        fut_v = y_norm[:, :k_full]
        if self.training and self.prefix_noise_std > 0:
            fut_v = fut_v + torch.randn_like(fut_v) * self.prefix_noise_std
        if self.has_tod:
            tod_last = x[:, -1, :, 1]
            steps = torch.arange(1, k_full + 1, device=x.device, dtype=x.dtype)
            tod_fut = (tod_last.unsqueeze(1) + steps.view(1, -1, 1) * self.tod_step) % 1.0
        toks = [self._history_tokens(x)]
        for k in range(k_full):
            toks.append(self._future_token(
                fut_v[:, k], tod_fut[:, k] if self.has_tod else None).unsqueeze(1))
        tokens = torch.cat(toks, dim=1)                       # [B, t_in+K, N, F+1]
        t_all = self.attn(tokens)
        values = tokens[..., 0]                               # [B, L, N]

        p0 = self.t_in - 1                                    # 位置 p 预测 token p+1
        t_pred = t_all[:, p0: p0 + k_full]                    # [B, K, N, d]
        v_cur = values[:, p0: p0 + k_full]
        beta = torch.stack([_slope([values[:, p + i - 3] for i in range(4)])
                            for p in range(p0, p0 + k_full)], dim=1)
        beta_prev = torch.stack([_slope([values[:, p + i - 4] for i in range(4)])
                                 for p in range(p0, p0 + k_full)], dim=1)
        e = self.k_emb.weight[:k_full].view(1, k_full, 1, -1).expand(b_, -1, n_, -1)

        def fold(t):
            return t.reshape(b_ * k_full, *t.shape[2:])

        pred, dd, z, theta, gates = self._predict(
            fold(t_pred), fold(v_cur), fold(beta), fold(beta_prev), fold(e), mode)

        def unfold(t):
            return t.reshape(b_, k_full, *t.shape[1:])

        out = {"pred": unfold(pred), "delta_d": unfold(dd), "correction": unfold(dd),
               "z_seq": unfold(z), "theta_seq": unfold(theta), "gates": unfold(gates)}
        if max_rollout is not None and max_rollout < k_full:
            out = {k: v[:, :max_rollout] for k, v in out.items()}
        return out

    def _next_token(self, x, y_norm, ss_prob, v_next, k, tod_last):
        """前缀替换:coin [B,1] 全图同步,禁止节点级真假混合(任务书 §12)。"""
        b_ = x.shape[0]
        if y_norm is not None and ss_prob > 0:
            truth = y_norm[:, k - 1]
            if self.training and self.prefix_noise_std > 0:
                truth = truth + torch.randn_like(truth) * self.prefix_noise_std
            coin = (torch.rand(b_, 1, device=x.device) < ss_prob).float()
            v_tok = coin * truth + (1.0 - coin) * v_next
        else:
            v_tok = v_next
        tod_next = ((tod_last + k * self.tod_step) % 1.0) if self.has_tod else None
        return v_tok, self._future_token(v_tok, tod_next)

    def _forward_sequential(self, x, y_norm, ss_prob, mode, max_rollout):
        """KV cache 增量生成:历史一次 prefill,每步只算新 token 的 Q/K/V。

        cache 不 detach,退火期梯度经生成前缀正常回传。与 naive 路径的输出/梯度
        等价性由 tests/test_kv_cache.py 保证。
        """
        b_, t_, n_, _ = x.shape
        k_steps = min(max_rollout or self.horizon, self.horizon)
        t_hist, caches = self.attn.prefill(self._history_tokens(x))
        t_last = t_hist[:, -1]
        vals = [x[:, i, :, 0] for i in range(t_ - 5, t_)]  # 斜率只需最近 5 个值
        tod_last = x[:, -1, :, 1] if self.has_tod else None

        preds, dds, zs, thetas, gates_seq = [], [], [], [], []
        for k in range(1, k_steps + 1):
            e = self.k_emb.weight[k - 1].expand(b_, n_, -1)
            v_next, dd, z, theta, gates = self._predict(
                t_last, vals[-1], _slope(vals[-4:]), _slope(vals[-5:-1]), e, mode)
            preds.append(v_next)
            dds.append(dd)
            zs.append(z)
            thetas.append(theta)
            gates_seq.append(gates)

            v_tok, token = self._next_token(x, y_norm, ss_prob, v_next, k, tod_last)
            if k < k_steps:  # 最后一步的新 token 不再被读取
                t_last, caches = self.attn.step(token, caches, pos=t_ + k - 1)
            vals = (vals + [v_tok])[-5:]

        return {"pred": torch.stack(preds, dim=1), "delta_d": torch.stack(dds, dim=1),
                "correction": torch.stack(dds, dim=1), "z_seq": torch.stack(zs, dim=1),
                "theta_seq": torch.stack(thetas, dim=1),
                "gates": torch.stack(gates_seq, dim=1)}

    def _forward_sequential_naive(self, x, y_norm, ss_prob, mode, max_rollout):
        """无 cache 的参考实现:每步对完整前缀重算注意力。只用于等价性测试。"""
        b_, t_, n_, _ = x.shape
        k_steps = min(max_rollout or self.horizon, self.horizon)
        tokens = [self._history_tokens(x)[:, i] for i in range(t_)]
        values = [x[:, i, :, 0] for i in range(t_)]
        tod_last = x[:, -1, :, 1] if self.has_tod else None

        preds, dds, zs, thetas, gates_seq = [], [], [], [], []
        for k in range(1, k_steps + 1):
            t_all = self.attn(torch.stack(tokens, dim=1))
            e = self.k_emb.weight[k - 1].expand(b_, n_, -1)
            v_next, dd, z, theta, gates = self._predict(
                t_all[:, -1], values[-1], _slope(values[-4:]), _slope(values[-5:-1]), e, mode)
            preds.append(v_next)
            dds.append(dd)
            zs.append(z)
            thetas.append(theta)
            gates_seq.append(gates)
            v_tok, token = self._next_token(x, y_norm, ss_prob, v_next, k, tod_last)
            tokens.append(token)
            values.append(v_tok)

        return {"pred": torch.stack(preds, dim=1), "delta_d": torch.stack(dds, dim=1),
                "correction": torch.stack(dds, dim=1), "z_seq": torch.stack(zs, dim=1),
                "theta_seq": torch.stack(thetas, dim=1),
                "gates": torch.stack(gates_seq, dim=1)}
