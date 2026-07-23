"""Masked MAE / RMSE / MAPE 与分 horizon 报告（任务书 §1、§2.2）。"""
import torch


def _masked_mean(err: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.float()
    return (err * mask).sum() / mask.sum().clamp(min=1.0)


def masked_mae(pred, true, mask):
    return _masked_mean((pred - true).abs(), mask)


def masked_rmse(pred, true, mask):
    return _masked_mean((pred - true) ** 2, mask).sqrt()


def masked_mape(pred, true, mask, eps=1.0):
    m = mask & (true.abs() > eps)
    return _masked_mean(((pred - true) / true.clamp(min=eps)).abs(), m)


def horizon_report(pred, true, mask, horizons=(3, 6, 12)):
    """pred/true/mask: [B, K, N]（原始单位）。horizon h 报告第 h 步单点指标。"""
    out = {}
    for h in horizons:
        i = h - 1
        out[f"mae_{h}"] = masked_mae(pred[:, i], true[:, i], mask[:, i]).item()
        out[f"rmse_{h}"] = masked_rmse(pred[:, i], true[:, i], mask[:, i]).item()
        out[f"mape_{h}"] = masked_mape(pred[:, i], true[:, i], mask[:, i]).item()
    out["mae_avg"] = masked_mae(pred, true, mask).item()
    out["rmse_avg"] = masked_rmse(pred, true, mask).item()
    out["mape_avg"] = masked_mape(pred, true, mask).item()
    return out
