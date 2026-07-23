"""Graph WaveNet 主基线（任务书 §6.1），紧凑复现。

结构：门控扩张时间卷积 + 扩散图卷积（前向/反向支持 + 自适应邻接）+ skip 连接。
接口与 TaijiFlow 一致：forward(x[B,T,N,F], **kw) → {"pred": [B, out_len, N]}（标准化单位）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _nconv(x, a):
    return torch.einsum("ncvl,vw->ncwl", x, a).contiguous()


class _GCN(nn.Module):
    def __init__(self, c_in, c_out, dropout, support_len, order=2):
        super().__init__()
        self.mlp = nn.Conv2d(c_in * (order * support_len + 1), c_out, kernel_size=1)
        self.dropout = dropout
        self.order = order

    def forward(self, x, supports):
        out = [x]
        for a in supports:
            x1 = _nconv(x, a)
            out.append(x1)
            for _ in range(self.order - 1):
                x1 = _nconv(x1, a)
                out.append(x1)
        h = self.mlp(torch.cat(out, dim=1))
        return F.dropout(h, self.dropout, training=self.training)


class GraphWaveNet(nn.Module):
    def __init__(self, num_nodes, in_dim, out_len=12, p_fwd=None, p_bwd=None,
                 residual_channels=32, dilation_channels=32, skip_channels=128,
                 end_channels=256, blocks=4, layers=2, kernel_size=2,
                 dropout=0.3, adaptive_dim=10):
        super().__init__()
        self.register_buffer("s0", torch.as_tensor(p_fwd, dtype=torch.float32))
        self.register_buffer("s1", torch.as_tensor(p_bwd, dtype=torch.float32))
        self.adaptive = adaptive_dim > 0
        support_len = 2 + (1 if self.adaptive else 0)
        if self.adaptive:
            self.nodevec1 = nn.Parameter(torch.randn(num_nodes, adaptive_dim) * 0.1)
            self.nodevec2 = nn.Parameter(torch.randn(adaptive_dim, num_nodes) * 0.1)

        self.start_conv = nn.Conv2d(in_dim, residual_channels, kernel_size=1)
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.gcns = nn.ModuleList()
        self.bns = nn.ModuleList()

        receptive_field = 1
        for _ in range(blocks):
            additional = kernel_size - 1
            dilation = 1
            for _ in range(layers):
                self.filter_convs.append(nn.Conv2d(residual_channels, dilation_channels,
                                                   (1, kernel_size), dilation=(1, dilation)))
                self.gate_convs.append(nn.Conv2d(residual_channels, dilation_channels,
                                                 (1, kernel_size), dilation=(1, dilation)))
                self.skip_convs.append(nn.Conv2d(dilation_channels, skip_channels, kernel_size=1))
                self.gcns.append(_GCN(dilation_channels, residual_channels, dropout, support_len))
                self.bns.append(nn.BatchNorm2d(residual_channels))
                receptive_field += additional
                dilation *= 2
                additional *= 2
        self.receptive_field = receptive_field

        self.end_conv1 = nn.Conv2d(skip_channels, end_channels, kernel_size=1)
        self.end_conv2 = nn.Conv2d(end_channels, out_len, kernel_size=1)

    def forward(self, x, **kwargs):
        h = x.permute(0, 3, 2, 1)  # [B, F, N, T]
        if h.size(3) < self.receptive_field:
            h = F.pad(h, (self.receptive_field - h.size(3), 0))
        h = self.start_conv(h)

        supports = [self.s0, self.s1]
        if self.adaptive:
            supports = supports + [F.softmax(F.relu(self.nodevec1 @ self.nodevec2), dim=1)]

        skip = 0
        for i in range(len(self.filter_convs)):
            residual = h
            h = torch.tanh(self.filter_convs[i](residual)) * torch.sigmoid(self.gate_convs[i](residual))
            s = self.skip_convs[i](h)
            skip = s if isinstance(skip, int) else s + skip[..., -s.size(3):]
            h = self.gcns[i](h, supports) + residual[..., -h.size(3):]
            h = self.bns[i](h)

        out = F.relu(skip)
        out = F.relu(self.end_conv1(out))
        out = self.end_conv2(out)          # [B, out_len, N, T']
        return {"pred": out[..., -1]}      # [B, out_len, N]
