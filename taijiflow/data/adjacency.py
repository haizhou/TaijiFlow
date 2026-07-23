"""邻接矩阵加载与前向/反向转移矩阵构造（任务书 §3、§7）。

约定：adj[i, j] 表示 i -> j（沿行驶方向）的连接强度。
P_fwd = 行归一化 W    —— 汇聚下游邻居（m_down 用）；
P_bwd = 行归一化 Wᵀ   —— 汇聚上游邻居（m_up 用）。
"""
import pickle

import numpy as np


def load_adj_mx(pkl_path: str) -> np.ndarray:
    with open(pkl_path, "rb") as f:
        try:
            data = pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0)
            data = pickle.load(f, encoding="latin1")
    adj = data[-1] if isinstance(data, (list, tuple)) else data
    return np.asarray(adj, dtype=np.float32)


def row_normalize(w: np.ndarray) -> np.ndarray:
    w = w.astype(np.float32).copy()
    d = w.sum(axis=1, keepdims=True)
    d[d == 0.0] = 1.0
    return w / d


def transition_matrices(adj: np.ndarray):
    """返回 (p_fwd, p_bwd)，均为行随机矩阵。"""
    return row_normalize(adj), row_normalize(adj.T)


def symmetric_support(adj: np.ndarray) -> np.ndarray:
    """No-Direction 消融：上下游合并后的对称化支持矩阵。"""
    return row_normalize(adj + adj.T)
