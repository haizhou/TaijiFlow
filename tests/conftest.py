"""Phase A 测试共享 fixture：合成数据，不需要真实 METR-LA 文件。"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from taijiflow.data.adjacency import transition_matrices  # noqa: E402


def make_speed(t=400, n=8, seed=0, missing=0.05):
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 6.28, n)
    base = 60 + 8 * np.sin(np.linspace(0, 20, t)[:, None] + phase) + rng.normal(0, 1, (t, n))
    sp = np.clip(base, 1.0, None).astype(np.float32)
    sp[rng.random((t, n)) < missing] = 0.0
    return sp


@pytest.fixture
def speed():
    return make_speed()


@pytest.fixture
def adj():
    rng = np.random.default_rng(7)
    a = (rng.random((8, 8)) < 0.4).astype(np.float32) * rng.random((8, 8)).astype(np.float32)
    np.fill_diagonal(a, 1.0)
    return a


@pytest.fixture
def supports(adj):
    return transition_matrices(adj)


def build_taiji(supports, n=8, in_dim=3, **kw):
    from taijiflow.models.taijiflow import TaijiFlow
    p_fwd, p_bwd = supports
    defaults = dict(num_nodes=n, in_dim=in_dim, p_fwd=p_fwd, p_bwd=p_bwd,
                    hidden_dim=16, msg_dim=16, q_dim=16, adaptive_dim=4, center_max=0.5)
    defaults.update(kw)
    return TaijiFlow(**defaults)
