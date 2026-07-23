"""阴中有阳 / 阳中有阴案例图（任务书 §9 第 7 条）。"""
import matplotlib.pyplot as plt
import numpy as np


def find_cases(z0, kind="yang_in_yin", pol_thresh=0.2, turn_thresh=0.7):
    """z0: [B, N, z_dim]（t 时刻状态）。返回 (样本, 传感器) 索引列表。

    yang_in_yin: 极性强阴 + 转阳概率高；yin_in_yang: 极性强阳 + 转阴概率高。
    """
    if kind == "yang_in_yin":
        hit = (z0[..., 0] < pol_thresh) & (z0[..., 2] > turn_thresh)
    else:
        hit = (z0[..., 0] > 1.0 - pol_thresh) & (z0[..., 3] > turn_thresh)
    return np.argwhere(hit)


def plot_case(hist_speed, future_true, future_pred, up_speed=None, down_speed=None,
              title="", save_path=None):
    """速度均为原始单位的一维序列；历史与未来在 t 处衔接。"""
    t_in, t_out = len(hist_speed), len(future_true)
    tt = np.arange(-t_in + 1, 1)
    tf = np.arange(1, t_out + 1)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(tt, hist_speed, "k-", label="本节点历史")
    ax.plot(tf, future_true, "k--", label="未来真实")
    ax.plot(tf, future_pred, "r-", label="模型预测")
    if up_speed is not None:
        ax.plot(tt, up_speed, "b-", alpha=0.5, label="上游")
    if down_speed is not None:
        ax.plot(tt, down_speed, "g-", alpha=0.5, label="下游")
    ax.axvline(0, color="gray", ls=":")
    ax.set_xlabel("相对时间步 (5 min)")
    ax.set_ylabel("speed (mph)")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig
