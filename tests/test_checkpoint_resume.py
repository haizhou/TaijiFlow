"""训练器冒烟测试与 checkpoint 恢复（任务书 §9 第 1/2 条）。"""
import numpy as np
import torch
from torch.utils.data import DataLoader

from conftest import build_taiji, make_speed
from taijiflow.data.dataset import TrafficWindows
from taijiflow.training.trainer import Trainer


def _loaders(with_turn=False):
    speed = make_speed(t=200, n=8)
    kw = dict(with_turn_labels=with_turn)
    train = TrafficWindows(speed, split="train", **kw)
    val = TrafficWindows(speed, split="val", scaler=train.scaler, **kw)
    return (DataLoader(train, batch_size=16, shuffle=True),
            DataLoader(val, batch_size=16), train)


def _trainer(supports, tmp_path, cfg_loss=None, **model_kw):
    train_dl, val_dl, train_ds = _loaders(with_turn=bool(cfg_loss))
    model = build_taiji(supports, **model_kw)
    trainer = Trainer(model, train_ds.scaler, cfg_training={"epochs": 2, "patience": 5},
                      cfg_loss=cfg_loss, out_dir=str(tmp_path),
                      deadband=train_ds.deadband)
    return trainer, train_dl, val_dl


def test_fit_and_checkpoint_roundtrip(supports, tmp_path):
    trainer, train_dl, val_dl = _trainer(supports, tmp_path)
    history = trainer.fit(train_dl, val_dl)
    assert len(history) >= 1
    assert np.isfinite(history[-1]["mae_avg"])

    ref = {k: v.clone() for k, v in trainer.model.state_dict().items()}
    with torch.no_grad():
        for p in trainer.model.parameters():
            p.add_(1.0)  # 破坏权重
    trainer.load_checkpoint(str(tmp_path / "best.pt"))
    for k, v in trainer.model.state_dict().items():
        assert torch.allclose(v, ref[k]), f"{k} 恢复失败"


def test_aux_losses_finite(supports, tmp_path):
    cfg_loss = {"forecast_weight": 1.0, "polarity_weight": 0.1,
                "gate_weight": 0.1, "smooth_weight": 0.01}
    trainer, train_dl, _ = _trainer(supports, tmp_path, cfg_loss=cfg_loss)
    loss = trainer.train_epoch(train_dl, epoch=0)
    assert np.isfinite(loss)


def test_evaluate_reports_horizons(supports, tmp_path):
    trainer, _, val_dl = _trainer(supports, tmp_path)
    rep = trainer.evaluate(val_dl)
    for key in ("mae_3", "mae_6", "mae_12", "mae_avg", "rmse_avg", "mape_avg"):
        assert key in rep and np.isfinite(rep[key])
