"""无未来泄漏（任务书 §8、§9 第 2 条）。"""
import numpy as np

from taijiflow.data.dataset import TrafficWindows, forward_fill


def test_future_change_does_not_affect_input(speed):
    ds1 = TrafficWindows(speed, split="train")
    i = 5
    te = ds1.start + i + 12  # 该样本第一个目标时刻
    speed2 = speed.copy()
    speed2[te:] = np.clip(speed2[te:] * 2.0, 0, 120)  # 篡改未来(0*2=0,缺失位置自动保持)
    ds2 = TrafficWindows(speed2, split="train", scaler=ds1.scaler)
    assert np.allclose(ds1[i]["x"].numpy(), ds2[i]["x"].numpy())


def test_scaler_ignores_test_region(speed):
    ds1 = TrafficWindows(speed, split="train")
    speed2 = speed.copy()
    t_max = ds1.train_end + 12
    speed2[t_max + 20:] = np.clip(speed2[t_max + 20:] + 30, 0, 200)
    ds2 = TrafficWindows(speed2, split="train")
    assert abs(ds1.scaler.mean - ds2.scaler.mean) < 1e-6
    assert abs(ds1.scaler.std - ds2.scaler.std) < 1e-6


def test_forward_fill_never_uses_future():
    sp = np.array([[50.0], [0.0], [70.0]], dtype=np.float32)
    filled = forward_fill(sp, sp > 0, fallback=60.0)
    assert filled[1, 0] == 50.0  # 用过去,不是未来的 70


def test_leading_missing_uses_fallback():
    sp = np.array([[0.0], [0.0], [40.0]], dtype=np.float32)
    filled = forward_fill(sp, sp > 0, fallback=60.0)
    assert filled[0, 0] == 60.0 and filled[1, 0] == 60.0
