"""转向事件与未来极性标签（任务书 §4、§9）。"""
import numpy as np

from taijiflow.data.events import (average_precision, future_polarity_labels,
                                   label_lookahead, per_sensor_delta,
                                   trailing_slope, turn_labels)


def _v_shape(t=60):
    """传感器0：清晰 V 型（降30步升30步）；传感器1：恒定（无趋势）。"""
    v0 = np.concatenate([60 - np.arange(30, dtype=np.float32),
                         30 + np.arange(1, 31, dtype=np.float32)])
    v1 = np.full(t, 60.0, dtype=np.float32)
    return np.stack([v0, v1], axis=1)


DELTA = np.array([0.5, 0.5], np.float32)


def test_v_shape_detected_as_turn_pos():
    sp = _v_shape()
    valid = np.ones_like(sp, bool)
    tp, tn, ig, trend = turn_labels(sp, valid, DELTA)
    assert tp[24:32, 0].any()          # 谷底附近检出阴转阳
    assert not tp[:, 1].any() and not tn[:, 1].any()
    assert not tp[5:15, 0].any()       # 下降段中段不误报
    assert (trend[10:20, 0] == -1).all()  # 下降段趋势符号为负


def test_flat_sensor_ignored():
    sp = _v_shape()
    valid = np.ones_like(sp, bool)
    _, _, ig, trend = turn_labels(sp, valid, DELTA)
    assert ig[10:40, 1].all()          # 趋势不显著 → 不参与转向监督
    assert (trend[10:40, 1] == 0).all()


def test_tail_is_ignored():
    """末尾不足 label_lookahead 步的时刻必须全部 ignore（任务书 §4 L_event）。"""
    sp = _v_shape()
    valid = np.ones_like(sp, bool)
    _, _, ig, _ = turn_labels(sp, valid, DELTA)
    lookahead = label_lookahead(3, 3)
    assert ig[-lookahead:].all() and ig[:3].all()
    fp, fig = future_polarity_labels(sp, valid, DELTA)
    assert fig[-lookahead:].all()


def test_missing_window_excluded():
    sp = _v_shape()
    valid = np.ones_like(sp, bool)
    valid[26:32, 0] = False  # 谷底附近大量缺失
    tp, _, ig, _ = turn_labels(sp, valid, DELTA)
    assert ig[27, 0]
    assert not tp[27, 0]


def test_sparse_slope_window_excluded():
    """缺失比例低于阈值但斜率窗有效点不足 → 仍须 ignore（不用填充值造趋势）。"""
    sp = _v_shape()
    valid = np.ones_like(sp, bool)
    valid[29:32, 0] = False  # t=27 的所有未来斜率窗有效点均 < 3,总缺失比例仍 < 0.3
    _, _, ig, _ = turn_labels(sp, valid, DELTA)
    assert ig[27, 0]


def test_future_polarity_labels():
    sp = _v_shape()
    valid = np.ones_like(sp, bool)
    fp, fig = future_polarity_labels(sp, valid, DELTA)
    assert not fig[10, 0] and not fp[10, 0]   # 下降段中段:未来仍降 → 0
    assert not fig[28, 0] and fp[28, 0]       # 谷底:未来转升 → 1
    assert fig[10:40, 1].all()                # 恒定传感器:方向不明 → ignore


def test_per_sensor_delta_positive(speed):
    valid = speed > 0
    d = per_sensor_delta(speed, valid, t_max=300)
    assert d.shape == (8,)
    assert (d > 0).all()


def test_slope_sign():
    v = np.arange(20, dtype=np.float32)[:, None]
    sl = trailing_slope(v)
    assert np.allclose(sl[3:], 1.0, atol=1e-5)


def test_average_precision_perfect():
    scores = np.array([0.9, 0.8, 0.1, 0.2])
    labels = np.array([1.0, 1.0, 0.0, 0.0])
    assert average_precision(scores, labels) == 1.0
