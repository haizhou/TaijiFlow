"""单传感器太极轨迹图（任务书 §9 第 7 条）。

第一版为二维连续相位图与时间序列面板，不要求传统鱼形图。
"""
import matplotlib.pyplot as plt
import numpy as np


def plot_taiji_trajectory(speed, z_seq, theta_seq, times=None, save_path=None):
    """speed: [K]; z_seq: [K, z_dim]; theta_seq: [K, 5]（单传感器切片）。"""
    k = len(speed)
    t = np.asarray(times) if times is not None else np.arange(k)
    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)

    axes[0].plot(t, speed, "k-", lw=1.5)
    axes[0].set_ylabel("speed (mph)")

    axes[1].plot(t, z_seq[:, 0], label="polarity p_state")
    axes[1].plot(t, z_seq[:, 1], label="strength s")
    axes[1].axhline(0.5, color="gray", ls="--", lw=0.5)
    axes[1].set_ylabel("taiji state")
    axes[1].legend(loc="upper right", fontsize=8)

    axes[2].plot(t, z_seq[:, 2], label="p_turn+ (转阳)")
    axes[2].plot(t, z_seq[:, 3], label="p_turn− (转阴)")
    axes[2].set_ylabel("turn prob")
    axes[2].legend(loc="upper right", fontsize=8)

    axes[3].plot(t, theta_seq[:, 0], label="center c")
    axes[3].fill_between(t, theta_seq[:, 0] - theta_seq[:, 1],
                         theta_seq[:, 0] + theta_seq[:, 2], alpha=0.3,
                         label="[c−r⁻, c+r⁺]")
    axes[3].set_ylabel("boundary")
    axes[3].set_xlabel("time step")
    axes[3].legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_phase_space(z_seq, save_path=None):
    """相位图：x=极性(带符号), y=转向倾向差,颜色=时间。"""
    pol = 2.0 * z_seq[:, 0] - 1.0
    turn = z_seq[:, 2] - z_seq[:, 3]
    fig, ax = plt.subplots(figsize=(6, 6))
    sc = ax.scatter(pol, turn, c=np.arange(len(pol)), cmap="viridis", s=20)
    ax.plot(pol, turn, color="gray", lw=0.5, alpha=0.5)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("polarity (阴 −1 ↔ +1 阳)")
    ax.set_ylabel("turn tendency (p_turn+ − p_turn−)")
    fig.colorbar(sc, label="time step")
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig
