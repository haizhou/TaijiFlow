"""动态边界演化图（任务书 §9 第 7 条）：中心移动、阴阳区伸缩、转向概率变化。"""
import matplotlib.pyplot as plt
import numpy as np


def plot_boundary_evolution(theta_seq, turn_prob=None, save_path=None):
    """theta_seq: [K, 5]（单传感器）；turn_prob: [K, 2] 可选。"""
    k = theta_seq.shape[0]
    t = np.arange(k)
    n_ax = 2 if turn_prob is not None else 1
    fig, axes = plt.subplots(n_ax, 1, figsize=(9, 3 * n_ax), sharex=True, squeeze=False)
    ax = axes[0, 0]
    c, rn, rp = theta_seq[:, 0], theta_seq[:, 1], theta_seq[:, 2]
    ax.plot(t, c, "k-", label="center c")
    ax.fill_between(t, c - rn, c, alpha=0.3, color="tab:blue", label="阴区 [c−r⁻, c]")
    ax.fill_between(t, c, c + rp, alpha=0.3, color="tab:red", label="阳区 [c, c+r⁺]")
    ax.set_ylabel("Δv (normalized)")
    ax.legend(fontsize=8)
    if turn_prob is not None:
        ax2 = axes[1, 0]
        ax2.plot(t, turn_prob[:, 0], label="p_turn+")
        ax2.plot(t, turn_prob[:, 1], label="p_turn−")
        ax2.set_ylabel("turn prob")
        ax2.legend(fontsize=8)
    axes[-1, 0].set_xlabel("rollout step")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig
