"""太极状态投影（任务书 §3.1、§3.2）。

u = (d¹−c)/r±（torch.where 无分支），p_state = σ(u)。
语义声明（任务书 §3.1）：这是**相对动态边界的单调双极语义**——p_state 保证对 d¹
单调、以动态中心 c 为界；它与真实速度趋势的一致性需辅助监督与事后校准验证，
不在此处声称。滚动中必须用解码速度重建的差分调用本函数（语义重投影）。
运动分量 q_motion = tanh(u_k − u_{k-1}) 在模型组装层由相邻两步的 u 构造。
"""
import torch

from .taiji_boundary import (C, PH_CD, PH_CV, PH_RDN, PH_RDP, PH_RVN, PH_RVP,
                             RNEG, RPOS)


def project_polarity(d1, theta):
    """d1: [B, N]（标准化单位的速度差分）；theta: [B, N, 5] → (p_state, u)。"""
    c = theta[..., C]
    u = torch.where(d1 >= c, (d1 - c) / theta[..., RPOS], (d1 - c) / theta[..., RNEG])
    return torch.sigmoid(u), u


def project_phase2d(v, beta, theta):
    """v5 二维相空间投影（任务书 §12）。

    v: 速度水平；beta: 4 点平滑斜率（与事件定义同算子，不用单步差分）；
    theta: [..., 6]。返回 (p_level, p_trend, u_v, u_d)：
    p_level —— 水平极性（阴=拥堵 ↔ 阳=畅通，相对锚定临界速度）；
    p_trend —— 趋势极性（阴=恶化 ↔ 阳=改善）。
    65→63 与 8→6 在此坐标系中天然是不同的点。
    """
    c_v = theta[..., PH_CV]
    u_v = torch.where(v >= c_v, (v - c_v) / theta[..., PH_RVP],
                      (v - c_v) / theta[..., PH_RVN])
    c_d = theta[..., PH_CD]
    u_d = torch.where(beta >= c_d, (beta - c_d) / theta[..., PH_RDP],
                      (beta - c_d) / theta[..., PH_RDN])
    return torch.sigmoid(u_v), torch.sigmoid(u_d), u_v, u_d
