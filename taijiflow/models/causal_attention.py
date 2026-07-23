"""因果时间注意力（任务书 §12）。

每个节点内部对时间 token 做 causal self-attention（节点间共享权重），
不做 207×24 全局铺平；节点间交互由每步的方向图传播承担。
attn_window 限制可见窗口（Local-4 消融：window=4 即只看最近 20 分钟）。
"""
import torch
import torch.nn as nn


class _Block(nn.Module):
    def __init__(self, d_model, heads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.ReLU(),
                                 nn.Linear(4 * d_model, d_model), nn.Dropout(dropout))

    def forward(self, h, mask):
        a = self.ln1(h)
        h = h + self.attn(a, a, a, attn_mask=mask, need_weights=False)[0]
        return h + self.ffn(self.ln2(h))

    # ---- KV Cache 增量路径:复用 nn.MultiheadAttention 的权重(checkpoint 兼容) ----
    def _qkv(self, a):
        q, k, v = torch.nn.functional.linear(
            a, self.attn.in_proj_weight, self.attn.in_proj_bias).chunk(3, dim=-1)
        h = self.attn.num_heads
        def split(t):
            b, l, d = t.shape
            return t.view(b, l, h, d // h).transpose(1, 2)  # [B*, H, L, dh]
        return split(q), split(k), split(v)

    def _sdpa(self, q, k, v, mask=None):
        scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
        if mask is not None:
            scores = scores.masked_fill(mask, float("-inf"))
        w = torch.softmax(scores, dim=-1)
        w = torch.nn.functional.dropout(w, p=self.attn.dropout, training=self.training)
        out = w @ v
        b, h, lq, dh = out.shape
        return self.attn.out_proj(out.transpose(1, 2).reshape(b, lq, h * dh))

    def _trim(self, k, v, window):
        """cache 只留 window−1 个过去位置——Local-4 是真实裁剪,不是 mask(任务书 §12)。"""
        if window is None:
            return k, v
        keep = max(window - 1, 0)
        return k[:, :, k.shape[2] - keep:], v[:, :, v.shape[2] - keep:]

    def prefill(self, h, mask, window):
        a = self.ln1(h)
        q, k, v = self._qkv(a)
        h = h + self._sdpa(q, k, v, mask)
        h = h + self.ffn(self.ln2(h))
        return h, self._trim(k, v, window)

    def step(self, h_new, cache, window):
        a = self.ln1(h_new)  # [B*, 1, d]
        q, k, v = self._qkv(a)
        k_all = torch.cat([cache[0], k], dim=2)
        v_all = torch.cat([cache[1], v], dim=2)
        if window is not None:
            k_all, v_all = k_all[:, :, -window:], v_all[:, :, -window:]
        h = h_new + self._sdpa(q, k_all, v_all)  # cache 里只有过去+当前,无需 mask
        h = h + self.ffn(self.ln2(h))
        return h, self._trim(k_all, v_all, window)


class CausalTemporalAttention(nn.Module):
    def __init__(self, in_dim, d_model=64, heads=4, layers=2, max_len=24,
                 dropout=0.1, window=None):
        super().__init__()
        self.inp = nn.Linear(in_dim, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(_Block(d_model, heads, dropout) for _ in range(layers))
        self.window = window

    def _mask(self, length, device):
        m = torch.triu(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1)
        if self.window is not None:  # 带状因果:只看最近 window 个 token
            idx = torch.arange(length, device=device)
            m |= (idx.view(-1, 1) - idx.view(1, -1)) >= self.window
        return m

    def forward(self, tokens):
        """tokens: [B, L, N, F] → [B, L, N, d_model]（因果:位置 p 只见 ≤p）。"""
        b, l, n, _ = tokens.shape
        h = self.inp(tokens) + self.pos.weight[:l].view(1, l, 1, -1)
        h = h.permute(0, 2, 1, 3).reshape(b * n, l, -1)
        mask = self._mask(l, tokens.device)
        for blk in self.blocks:
            h = blk(h, mask)
        return h.reshape(b, n, l, -1).permute(0, 2, 1, 3)

    def prefill(self, tokens):
        """一次性编码历史前缀,返回 (out [B,L,N,d], 各层 KV cache)。梯度不 detach。"""
        b, l, n, _ = tokens.shape
        h = self.inp(tokens) + self.pos.weight[:l].view(1, l, 1, -1)
        h = h.permute(0, 2, 1, 3).reshape(b * n, l, -1)
        mask = self._mask(l, tokens.device)
        caches = []
        for blk in self.blocks:
            h, c = blk.prefill(h, mask, self.window)
            caches.append(c)
        return h.reshape(b, n, l, -1).permute(0, 2, 1, 3), caches

    def step(self, token, caches, pos):
        """增量生成:只算新 token 的 Q/K/V。token [B,N,F] → (out [B,N,d], 新 cache)。"""
        b, n, _ = token.shape
        h = (self.inp(token) + self.pos.weight[pos].view(1, 1, -1)).reshape(b * n, 1, -1)
        new_caches = []
        for blk, c in zip(self.blocks, caches):
            h, c2 = blk.step(h, c, self.window)
            new_caches.append(c2)
        return h.reshape(b, n, -1), new_caches
