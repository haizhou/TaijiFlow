"""门控扩张时间卷积编码器（任务书 §3.1）。

输入 x [B, T, N, F]，输出最后时刻的节点表示 H [B, N, D]。
dilations=(1,2,4,4) 感受野 = 1+1+2+4+4 = 12，恰好覆盖 T_in=12。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim=32, dilations=(1, 2, 4, 4)):
        super().__init__()
        self.start = nn.Conv2d(in_dim, hidden_dim, kernel_size=1)
        self.filters = nn.ModuleList()
        self.gates = nn.ModuleList()
        for d in dilations:
            self.filters.append(nn.Conv2d(hidden_dim, hidden_dim, (1, 2), dilation=(1, d)))
            self.gates.append(nn.Conv2d(hidden_dim, hidden_dim, (1, 2), dilation=(1, d)))
        self.receptive_field = 1 + sum(dilations)
        self.out = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1)

    def forward(self, x):
        h = x.permute(0, 3, 2, 1)  # [B, F, N, T]
        if h.size(3) < self.receptive_field:
            h = F.pad(h, (self.receptive_field - h.size(3), 0))
        h = self.start(h)
        for f, g in zip(self.filters, self.gates):
            res = h
            h = torch.tanh(f(h)) * torch.sigmoid(g(h))
            h = h + res[..., -h.size(3):]
        h = self.out(h)[..., -1]  # [B, D, N]
        return h.transpose(1, 2)  # [B, N, D]
