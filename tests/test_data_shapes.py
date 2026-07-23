"""数据形状、切分与归一化（任务书 §9 第 2 条）。"""
import numpy as np

from taijiflow.data.dataset import TrafficWindows, split_bounds


def test_window_shapes(speed):
    ds = TrafficWindows(speed, split="train")
    item = ds[0]
    assert item["x"].shape == (12, 8, 3)  # [标准化速度, tod, valid]
    assert item["y"].shape == (12, 8)
    assert item["y_mask"].shape == (12, 8)
    assert item["y_norm"].shape == (12, 8)


def test_split_sizes(speed):
    num_samples = speed.shape[0] - 12 - 12 + 1
    lens = [len(TrafficWindows(speed, split=s)) for s in ("train", "val", "test")]
    assert sum(lens) == num_samples
    tr, va = split_bounds(num_samples)
    assert lens == [tr, va - tr, num_samples - va]


def test_scaler_positive_std(speed):
    ds = TrafficWindows(speed, split="train")
    assert ds.scaler.std > 0
    assert 0 < ds.deadband < 20


def test_valid_mask_is_last_feature(speed):
    ds = TrafficWindows(speed, split="train")
    item = ds[0]
    t0 = ds.start
    expect = (speed[t0: t0 + 12] > 0).astype(np.float32)
    assert np.allclose(item["x"][..., -1].numpy(), expect)
