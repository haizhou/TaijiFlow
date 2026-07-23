"""配置加载、模型工厂、随机种子与通用工具。所有消融由配置切换（任务书 §6.3）。"""
import random

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from .data.adjacency import load_adj_mx, transition_matrices
from .data.dataset import TrafficWindows, load_speed_h5
from .models.graph_wavenet import GraphWaveNet
from .models.taiji_causal import TaijiCausal
from .models.taiji_residual import TaijiResidual
from .models.taijiflow import TaijiFlow


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str) -> dict:
    """支持 `base: <相对路径>` 继承：消融配置只写差异项（任务书 §6.3）。"""
    import os
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "base" in cfg:
        base = load_config(os.path.join(os.path.dirname(path), cfg.pop("base")))
        cfg = _deep_merge(base, cfg)
    return cfg


def build_datasets(cfg_data: dict, with_turn_labels=False, events_cfg=None):
    speed = load_speed_h5(cfg_data["speed_h5"])
    kw = dict(t_in=cfg_data.get("t_in", 12), t_out=cfg_data.get("t_out", 12),
              ratios=tuple(cfg_data.get("ratios", (0.7, 0.1, 0.2))),
              add_tod=cfg_data.get("add_time_of_day", True),
              missing_value=cfg_data.get("missing_value", 0.0),
              with_turn_labels=with_turn_labels, events_cfg=events_cfg)
    train = TrafficWindows(speed, split="train", **kw)
    val = TrafficWindows(speed, split="val", scaler=train.scaler, **kw)
    test = TrafficWindows(speed, split="test", scaler=train.scaler, **kw)
    return train, val, test


def build_dataloaders(cfg_data: dict, with_turn_labels=False, events_cfg=None):
    train, val, test = build_datasets(cfg_data, with_turn_labels, events_cfg)
    bs = cfg_data.get("batch_size", 64)
    nw = cfg_data.get("num_workers", 2)
    kw = dict(num_workers=nw, pin_memory=cfg_data.get("pin_memory", True),
              persistent_workers=nw > 0)
    return (DataLoader(train, batch_size=bs, shuffle=True, drop_last=True, **kw),
            DataLoader(val, batch_size=bs, **kw),
            DataLoader(test, batch_size=bs, **kw),
            train)


def build_model(cfg_model: dict, num_nodes: int, in_dim: int, p_fwd, p_bwd, horizon=12,
                center_max_auto=None):
    name = cfg_model["name"]
    if name == "graph_wavenet":
        return GraphWaveNet(
            num_nodes=num_nodes, in_dim=in_dim, out_len=horizon,
            p_fwd=p_fwd, p_bwd=p_bwd,
            residual_channels=cfg_model.get("residual_channels", 32),
            dilation_channels=cfg_model.get("dilation_channels", 32),
            skip_channels=cfg_model.get("skip_channels", 128),
            end_channels=cfg_model.get("end_channels", 256),
            dropout=cfg_model.get("dropout", 0.3),
            adaptive_dim=cfg_model.get("adaptive_dim", 10) if cfg_model.get("use_adaptive_adj", True) else 0)
    if name == "taijiflow":
        cm = cfg_model.get("center_max", "auto")
        if cm == "auto":
            cm = center_max_auto if center_max_auto is not None else 0.5
        return TaijiFlow(
            num_nodes=num_nodes, in_dim=in_dim, p_fwd=p_fwd, p_bwd=p_bwd, horizon=horizon,
            hidden_dim=cfg_model.get("hidden_dim", 32),
            msg_dim=cfg_model.get("msg_dim", 32),
            q_dim=cfg_model.get("q_dim", 32),
            tier=cfg_model.get("tier", "bottleneck"),
            residual_dim=cfg_model.get("residual_dim"),
            rollout=cfg_model.get("rollout", "joint"),
            ordinary_latent=cfg_model.get("ordinary_latent", False),
            decoder_context=cfg_model.get("decoder_context", False),
            separate_up_down=cfg_model.get("separate_up_down", True),
            adaptive_dim=cfg_model.get("adaptive_dim", 10) if cfg_model.get("use_adaptive_adj", True) else 0,
            dynamic_boundary=cfg_model.get("dynamic_boundary", True),
            asymmetric_boundary=cfg_model.get("asymmetric_boundary", True),
            use_future_gate=cfg_model.get("use_future_gate", True),
            r_min=cfg_model.get("r_min", 0.1), center_max=cm)
    if name == "taiji_residual":
        import os
        base = build_model(load_config(cfg_model["base_config"])["model"],
                           num_nodes, in_dim, p_fwd, p_bwd, horizon)
        ck = cfg_model.get("base_ckpt")
        if ck:
            if os.path.exists(ck):
                sd = torch.load(ck, map_location="cpu", weights_only=True)["model"]
                base.load_state_dict(sd)
            else:
                print(f"警告: base_ckpt 不存在: {ck}(基础模型为随机初始化,仅供冒烟测试)")
        cm = cfg_model.get("center_max", "auto")
        if cm == "auto":
            cm = center_max_auto if center_max_auto is not None else 0.5
        c_max = cfg_model.get("c_max", "auto")
        return TaijiResidual(
            num_nodes=num_nodes, in_dim=in_dim, p_fwd=p_fwd, p_bwd=p_bwd,
            base=base, horizon=horizon,
            branch=cfg_model.get("branch", "taiji"),
            hidden_dim=cfg_model.get("hidden_dim", 32),
            msg_dim=cfg_model.get("msg_dim", 32),
            separate_up_down=cfg_model.get("separate_up_down", True),
            adaptive_dim=cfg_model.get("adaptive_dim", 10) if cfg_model.get("use_adaptive_adj", True) else 0,
            r_min=cfg_model.get("r_min", 0.1), center_max=cm,
            c_max=(1.0 if c_max == "auto" else c_max),  # auto 时由 train.py 用训练集拟合
            amp_bias=cfg_model.get("amp_bias", -8.0),
            gate_bias=cfg_model.get("gate_bias", -4.0))
    if name == "taiji_causal":
        kd = cfg_model.get("kappa_d", "auto")
        if kd == "auto":
            kd = center_max_auto if center_max_auto is not None else 0.5
        return TaijiCausal(
            num_nodes=num_nodes, in_dim=in_dim, p_fwd=p_fwd, p_bwd=p_bwd, horizon=horizon,
            branch=cfg_model.get("branch", "taiji"),
            d_model=cfg_model.get("d_model", 64),
            heads=cfg_model.get("heads", 4),
            attn_layers=cfg_model.get("attn_layers", 2),
            attn_window=cfg_model.get("attn_window"),
            dropout=cfg_model.get("dropout", 0.1),
            msg_dim=cfg_model.get("msg_dim", 32),
            separate_up_down=cfg_model.get("separate_up_down", True),
            adaptive_dim=cfg_model.get("adaptive_dim", 10) if cfg_model.get("use_adaptive_adj", True) else 0,
            r_min=cfg_model.get("r_min", 0.1),
            kappa_v=cfg_model.get("kappa_v", 1.0), kappa_d=kd,
            c_max=cfg_model.get("c_max", 1.0),
            amp_bias=cfg_model.get("amp_bias", -8.0),
            gate_bias=cfg_model.get("gate_bias", -4.0),
            prefix_noise_std=cfg_model.get("prefix_noise_std", 0.0))
    raise ValueError(f"未知模型: {name}")


def load_supports(cfg_data: dict):
    adj = load_adj_mx(cfg_data["adj_pkl"])
    return transition_matrices(adj)


def level_anchor_from_dataset(ds, q=0.3):
    """per-sensor 临界速度锚点 anchor_n（任务书 §12）：训练段有效标准化速度的 q 分位数。"""
    t_max = ds.train_end + ds.t_in
    anchors = np.zeros(ds.N, dtype=np.float32)
    for n in range(ds.N):
        vals = ds.norm[:t_max, n][ds.valid[:t_max, n]]
        anchors[n] = np.quantile(vals, q) if vals.size > 10 else 0.0
    return anchors
