"""转向事件与未来极性标签（任务书 §4，全项目唯一定义）。

- 序列做窗口 smooth 的因果滑动平均后取 4 点（约 15 分钟）最小二乘斜率；
- 阈值 δ_n 按传感器取训练段 |斜率| 的 q 分位数；
- 斜率窗口内原始有效观测 < min_valid_slope 时该窗口不可用——不允许用 ffill
  填充值制造人工趋势（尤其是假"停滞"）；
- 转向 = 当前趋势显著，且未来 k∈[1,k_window] 出现反向显著趋势并持续 ≥ k_persist 步；
- 未来极性标签（g_future 门控监督用）不要求当前趋势，只看未来窗口方向；
- 标签在全序列上预计算，末尾不足 label_lookahead() 步的时刻一律 ignore；
  标签只作监督目标，绝不进入模型输入（任务书 §8）。
"""
import numpy as np

# x = 0..3 的最小二乘斜率权重
SLOPE_W4 = np.array([-0.3, -0.1, 0.1, 0.3], dtype=np.float32)


def label_lookahead(k_window=3, k_persist=3):
    """事件标签需要读到 t + label_lookahead 的观测（L_event，任务书 §4）。"""
    return k_window + max(3, k_persist)


def trailing_ma(v: np.ndarray, k: int = 3) -> np.ndarray:
    """因果滑动平均（只用过去与当前）。v: [T, N]。"""
    v = v.astype(np.float32)
    out = np.empty_like(v)
    c = np.cumsum(v, axis=0)
    out[k - 1:] = (c[k - 1:] - np.concatenate([np.zeros((1, v.shape[1]), np.float32), c[:-k]], 0)) / k
    for t in range(k - 1):
        out[t] = v[: t + 1].mean(0)
    return out


def trailing_slope(v: np.ndarray) -> np.ndarray:
    """4 点最小二乘斜率，slope[t] 用 v[t-3..t]；前 3 行为 NaN。"""
    T, N = v.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    out[3:] = (SLOPE_W4[0] * v[: T - 3] + SLOPE_W4[1] * v[1: T - 2]
               + SLOPE_W4[2] * v[2: T - 1] + SLOPE_W4[3] * v[3:])
    return out


def per_sensor_delta(speed_filled, valid, t_max, q=0.6, smooth=3):
    """δ_n：训练段（[0, t_max)）每传感器 |slope| 的 q 分位数。"""
    s = trailing_ma(speed_filled[:t_max], smooth)
    sl = np.abs(trailing_slope(s))
    ok = valid[:t_max] & ~np.isnan(sl)
    n = speed_filled.shape[1]
    delta = np.zeros(n, dtype=np.float32)
    for j in range(n):
        vals = sl[ok[:, j], j]
        delta[j] = np.quantile(vals, q) if vals.size > 10 else 0.5
    return delta


def _valid_count4(valid: np.ndarray) -> np.ndarray:
    """vcnt[t] = valid[t-3..t] 中有效观测数（斜率窗口有效性门控用）。"""
    v = valid.astype(np.int32)
    T = v.shape[0]
    out = np.zeros_like(v)
    out[3:] = v[: T - 3] + v[1: T - 2] + v[2: T - 1] + v[3:]
    return out


def _future_trends(beta, d, vcnt, delta, t, k_window, k_persist, min_valid_slope):
    """t 时刻未来窗口检测：返回 (fut_up, fut_down, any_window_ok)，各 [N] bool。"""
    n = beta.shape[1]
    fut_up = np.zeros(n, bool)
    fut_down = np.zeros(n, bool)
    any_ok = np.zeros(n, bool)
    for k in range(1, k_window + 1):
        ok = vcnt[t + k + 3] >= min_valid_slope
        any_ok |= ok
        bn = beta[t + k + 3]  # Slope(s[t+k .. t+k+3])
        seg = d[t + k: t + k + k_persist]
        pos_persist = (seg > 0).sum(0) >= k_persist - 1
        neg_persist = (seg < 0).sum(0) >= k_persist - 1
        fut_up |= ok & (bn > delta) & pos_persist
        fut_down |= ok & (bn < -delta) & neg_persist
    return fut_up, fut_down, any_ok


def turn_labels(speed_filled, valid, delta, k_window=3, k_persist=3, smooth=3,
                max_missing_ratio=0.3, min_valid_slope=3):
    """返回 (turn_pos, turn_neg, ignore, trend_sign)，前三个 [T, N] bool，
    trend_sign [T, N] int8 ∈ {-1, 0, +1} 为 t 时刻显著趋势方向。

    turn_pos[t]（阴转阳）：t 处显著下降，未来出现显著且持续的上升；turn_neg 对称。
    ignore：当前趋势不显著 / 当前斜率窗有效点不足 / 缺失过多 / 未来无可用窗口 / 序列边缘。
    """
    T, N = speed_filled.shape
    s = trailing_ma(speed_filled, smooth)
    beta = trailing_slope(s)
    d = np.diff(s, axis=0)
    vcnt = _valid_count4(valid)

    turn_pos = np.zeros((T, N), bool)
    turn_neg = np.zeros((T, N), bool)
    ignore = np.ones((T, N), bool)
    trend_sign = np.zeros((T, N), np.int8)
    horizon = label_lookahead(k_window, k_persist)

    for t in range(3, T - horizon):
        bp = beta[t]
        trend_sign[t] = (bp > delta).astype(np.int8) - (bp < -delta).astype(np.int8)
        sig = np.abs(bp) > delta
        past_ok = vcnt[t] >= min_valid_slope
        miss = 1.0 - valid[t - 3: t + horizon + 1].mean(0)
        fut_up, fut_down, any_ok = _future_trends(beta, d, vcnt, delta, t,
                                                  k_window, k_persist, min_valid_slope)
        usable = sig & past_ok & (miss <= max_missing_ratio) & any_ok
        ignore[t] = ~usable
        turn_pos[t] = usable & (bp < -delta) & fut_up
        turn_neg[t] = usable & (bp > delta) & fut_down
    return turn_pos, turn_neg, ignore, trend_sign


def future_polarity_labels(speed_filled, valid, delta, k_window=3, k_persist=3,
                           smooth=3, min_valid_slope=3):
    """g_future 门控的监督标签（任务书 §4）：未来窗口显著持续趋势方向。

    返回 (fut_pol, ignore)：fut_pol=1 未来偏阳（上升），=0 未来偏阴（下降）；
    上下同现、方向不明或无可用窗口 → ignore。不要求当前趋势显著。
    """
    T, N = speed_filled.shape
    s = trailing_ma(speed_filled, smooth)
    beta = trailing_slope(s)
    d = np.diff(s, axis=0)
    vcnt = _valid_count4(valid)

    fut_pol = np.zeros((T, N), bool)
    ignore = np.ones((T, N), bool)
    horizon = label_lookahead(k_window, k_persist)

    for t in range(3, T - horizon):
        fut_up, fut_down, any_ok = _future_trends(beta, d, vcnt, delta, t,
                                                  k_window, k_persist, min_valid_slope)
        decided = any_ok & (fut_up ^ fut_down)
        ignore[t] = ~decided
        fut_pol[t] = decided & fut_up
    return fut_pol, ignore


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """PR-AUC（average precision），事件指标主指标。"""
    scores = np.asarray(scores, np.float64).ravel()
    labels = np.asarray(labels, np.float64).ravel()
    if labels.sum() == 0:
        return float("nan")
    order = np.argsort(-scores)
    l = labels[order]
    tp = np.cumsum(l)
    fp = np.cumsum(1 - l)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / l.sum()
    dr = np.diff(np.concatenate([[0.0], recall]))
    return float((precision * dr).sum())
