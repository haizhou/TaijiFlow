"""统一的 METR-LA / PEMS-BAY 滑窗数据集（任务书 §2.2、§7）。

缺失值协议：
- 缺失编码由配置决定（missing_value=0.0 为 METR-LA 约定；NaN 恒视为缺失；
  missing_value=None 表示只有 NaN 是缺失）——不硬编码"0 即缺失"；
- 缺失绝不解释为车辆静止；
- 输入侧仅向前填充（ffill，只用过去；bfill 会泄漏未来，禁止）；
- 序列开头无法填充的点用训练段均值；valid 掩码作为输入的最后一个特征通道；
- 归一化 / deadband / 事件阈值只用训练段有效观测；
- 事件标签基于原始有效观测门控（斜率窗有效点不足即 ignore），不用填充值造趋势。
"""
import numpy as np
import torch
from torch.utils.data import Dataset

from . import events as ev


class Standardizer:
    def __init__(self, mean: float, std: float):
        self.mean = float(mean)
        self.std = float(std) if std > 1e-6 else 1.0

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse(self, x):
        return x * self.std + self.mean


def load_speed_h5(path: str) -> np.ndarray:
    import pandas as pd

    df = pd.read_hdf(path)
    return df.values.astype(np.float32)


def split_bounds(num_samples: int, ratios=(0.7, 0.1, 0.2)):
    train_end = int(num_samples * ratios[0])
    val_end = int(num_samples * (ratios[0] + ratios[1]))
    return train_end, val_end


def forward_fill(speed: np.ndarray, valid: np.ndarray, fallback: float) -> np.ndarray:
    """仅向前填充；开头缺失用 fallback（训练段均值）。"""
    filled = speed.astype(np.float32).copy()
    n = filled.shape[1]
    last = np.full(n, np.nan, dtype=np.float32)
    for t in range(filled.shape[0]):
        ok = valid[t]
        last[ok] = filled[t, ok]
        need = ~ok
        have = need & ~np.isnan(last)
        filled[t, have] = last[have]
        filled[t, need & np.isnan(last)] = fallback
    return filled


class TrafficWindows(Dataset):
    """speed: [T, N]。x: [t_in, N, F]，y: [t_out, N]（原始单位，内部统一 0=缺失）。

    F = [标准化速度, time_of_day(可选), valid 掩码]（valid 恒为最后一个通道）。
    scaler / deadband / δ_n 一律由训练段决定，与 split 参数无关。
    with_turn_labels=True 时额外提供 turn_pos/turn_neg/turn_ignore/trend_sign
    （转向事件评价用）与 fut_pol/fut_ignore（g_future 门控监督用），
    切片覆盖时刻 t..t+t_out（k=0..t_out）。
    """

    def __init__(self, speed, t_in=12, t_out=12, split="train", ratios=(0.7, 0.1, 0.2),
                 steps_per_day=288, add_tod=True, scaler=None, missing_value=0.0,
                 with_turn_labels=False, events_cfg=None):
        assert split in ("train", "val", "test")
        speed = np.asarray(speed, dtype=np.float32)
        self.t_in, self.t_out = t_in, t_out
        self.T, self.N = speed.shape

        finite = np.isfinite(speed)
        if missing_value is None:
            self.valid = finite
        else:
            self.valid = finite & (speed != missing_value)
        self.speed = np.where(self.valid, speed, 0.0).astype(np.float32)  # 内部统一 0=缺失

        num_samples = self.T - t_in - t_out + 1
        assert num_samples > 0, "序列长度不足以构成一个样本"
        train_end, val_end = split_bounds(num_samples, ratios)
        self.train_end, self.val_end = train_end, val_end

        # 训练段 = 训练样本可见的最后一个输入时刻之前的全部观测
        t_max = train_end + t_in
        train_vals = self.speed[:t_max][self.valid[:t_max]]
        assert train_vals.size > 0, "训练段没有有效观测"
        self.scaler = scaler or Standardizer(train_vals.mean(), train_vals.std())

        self.filled = forward_fill(self.speed, self.valid, self.scaler.mean)
        self.norm = self.scaler.transform(self.filled).astype(np.float32)

        # deadband：训练段有效相邻对 |Δv| 的中位数（原始单位）
        dv = np.abs(np.diff(self.speed[:t_max], axis=0))
        pair_ok = self.valid[: t_max - 1] & self.valid[1:t_max]
        self.deadband = float(np.quantile(dv[pair_ok], 0.5)) if pair_ok.any() else 0.5

        self.add_tod = add_tod
        if add_tod:
            self.tod = ((np.arange(self.T) % steps_per_day) / steps_per_day).astype(np.float32)

        starts = {"train": 0, "val": train_end, "test": val_end}
        ends = {"train": train_end, "val": val_end, "test": num_samples}
        self.start, self.end = starts[split], ends[split]

        self.with_turn_labels = with_turn_labels
        if with_turn_labels:
            cfg = events_cfg or {}
            kw = dict(k_window=cfg.get("k_window", 3), k_persist=cfg.get("k_persist", 3),
                      smooth=cfg.get("smooth", 3),
                      min_valid_slope=cfg.get("min_valid_slope", 3))
            delta = ev.per_sensor_delta(
                self.filled, self.valid, t_max,
                q=cfg.get("delta_quantile", 0.6), smooth=kw["smooth"])
            self.event_delta = delta
            self.turn_pos, self.turn_neg, self.turn_ignore, self.trend_sign = ev.turn_labels(
                self.filled, self.valid, delta,
                max_missing_ratio=cfg.get("max_missing_ratio", 0.3), **kw)
            self.fut_pol, self.fut_ignore = ev.future_polarity_labels(
                self.filled, self.valid, delta, **kw)

    def __len__(self):
        return self.end - self.start

    def __getitem__(self, i):
        t0 = self.start + i
        te = t0 + self.t_in
        feats = [self.norm[t0:te, :, None]]
        if self.add_tod:
            feats.append(np.broadcast_to(self.tod[t0:te, None, None], (self.t_in, self.N, 1)))
        feats.append(self.valid[t0:te, :, None].astype(np.float32))
        x = np.concatenate(feats, axis=-1)

        item = {
            "x": torch.from_numpy(np.ascontiguousarray(x)),
            "y": torch.from_numpy(self.speed[te: te + self.t_out].copy()),
            "y_mask": torch.from_numpy(self.valid[te: te + self.t_out].copy()),
            "y_norm": torch.from_numpy(self.norm[te: te + self.t_out].copy()),
        }
        if self.with_turn_labels:
            # k=0..t_out：时刻 t..t+t_out 的标签（t = 最后一个输入时刻）
            sl = slice(te - 1, te + self.t_out)
            for key in ("turn_pos", "turn_neg", "turn_ignore", "trend_sign",
                        "fut_pol", "fut_ignore"):
                item[key] = torch.from_numpy(getattr(self, key)[sl].copy())
        return item
