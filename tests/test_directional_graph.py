"""方向化图消息（任务书 §9 第 3 条）。"""
import numpy as np
import torch

from taijiflow.data.adjacency import transition_matrices
from taijiflow.models.directional_gnn import DirectionalMessages


def test_transition_row_stochastic(adj):
    p_fwd, p_bwd = transition_matrices(adj)
    for p in (p_fwd, p_bwd):
        rows = p.sum(axis=1)
        nz = adj.sum(axis=1) > 0
        assert np.allclose(rows[nz], 1.0, atol=1e-5)


def test_forward_backward_differ(adj):
    p_fwd, p_bwd = transition_matrices(adj)
    assert not np.allclose(p_fwd, p_bwd)


def test_up_down_messages_differ(supports):
    torch.manual_seed(0)
    m = DirectionalMessages(8, 16, *supports, num_nodes=8, adaptive_dim=4)
    s = torch.randn(2, 8, 8)
    m_up, m_down = m(s)
    assert m_up.shape == m_down.shape == (2, 8, 16)
    assert not torch.allclose(m_up, m_down)


def test_no_direction_merges_supports(supports):
    m = DirectionalMessages(8, 16, *supports, num_nodes=8,
                            adaptive_dim=0, separate_up_down=False)
    assert torch.allclose(m.p_fwd, m.p_bwd)  # 合并后共用对称化矩阵
