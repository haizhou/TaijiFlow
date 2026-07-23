"""训练入口（任务书 §9）。

用法：
  python scripts/train.py --config configs/metr_la_taijiflow.yaml
  python scripts/train.py --config configs/metr_la_graphwavenet.yaml --seed 1
不指定 --seed 时按配置中 training.seeds 逐个运行，输出 mean ± std。
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from taijiflow.training.trainer import Trainer
from taijiflow.utils import (build_dataloaders, build_model, count_params,
                             level_anchor_from_dataset, load_config,
                             load_supports, set_seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=None,
                    help="覆盖配置中的 batch_size(注意:归因组内所有模型必须一致)")
    ap.add_argument("--resume", action="store_true",
                    help="从 out_dir/seedN/last.pt 断点续训")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.batch_size:
        cfg["data"]["batch_size"] = args.batch_size
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device.startswith("cuda"):
        # A100/安培及以上:TF32 大幅提速,精度影响可忽略
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        print(f"device: {torch.cuda.get_device_name(0)} (TF32 on)", flush=True)
    p_fwd, p_bwd = load_supports(cfg["data"])
    with_turn = cfg.get("loss", {}).get("turn_weight", 0) > 0
    train_dl, val_dl, test_dl, train_ds = build_dataloaders(
        cfg["data"], with_turn_labels=with_turn, events_cfg=cfg.get("events"))
    in_dim = train_ds[0]["x"].shape[-1]
    horizon = cfg["data"].get("t_out", 12)

    # center_max=auto：κ = 2×deadband/σ（训练段统计，标准化单位，任务书 §3.1）
    cm_auto = 2.0 * train_ds.deadband / train_ds.scaler.std

    seeds = [args.seed] if args.seed is not None else cfg["training"].get("seeds", [1])
    base_out = cfg["training"].get("out_dir", "runs/default")
    results = []
    for seed in seeds:
        set_seed(seed)
        model = build_model(cfg["model"], train_ds.N, in_dim, p_fwd, p_bwd, horizon,
                            center_max_auto=cm_auto)
        if cfg["model"]["name"] == "taiji_residual" and cfg["model"].get("c_max", "auto") == "auto":
            model = model.to(device)
            fitted = model.fit_c_max(train_dl, device)
            print(f"c_max (auto, 训练集 |残差| 0.95 分位, 标准化单位) = {fitted:.4f}", flush=True)
        if cfg["model"]["name"] == "taiji_causal" and cfg["model"].get("branch", "taiji") == "taiji":
            anchors = level_anchor_from_dataset(train_ds, cfg["model"].get("anchor_quantile", 0.3))
            model.set_level_anchor(anchors)
            print(f"临界速度锚点已拟合 (训练段 {cfg['model'].get('anchor_quantile', 0.3)} 分位, "
                  f"均值 {anchors.mean():.3f} 标准化单位)", flush=True)
        print(f"seed {seed} | model {cfg['model']['name']} | "
              f"params {count_params(model):,} | "
              f"train/val/test {len(train_dl.dataset)}/{len(val_dl.dataset)}/{len(test_dl.dataset)} | "
              f"batch {cfg['data'].get('batch_size', 64)}", flush=True)
        out_dir = os.path.join(base_out, f"seed{seed}")
        trainer = Trainer(model, train_ds.scaler, device, cfg["training"], cfg.get("loss"),
                          out_dir, deadband=train_ds.deadband, horizon=horizon)
        t0 = time.time()
        trainer.fit(train_dl, val_dl, resume=args.resume)
        rec = {"seed": seed, "params": count_params(model),
               "train_seconds": round(time.time() - t0, 1),
               "test": trainer.evaluate(test_dl)}
        print(json.dumps(rec, indent=2, ensure_ascii=False))
        results.append(rec)

    if len(results) > 1:
        keys = results[0]["test"].keys()
        agg = {k: f"{np.mean([r['test'][k] for r in results]):.4f} ± "
                  f"{np.std([r['test'][k] for r in results]):.4f}" for k in keys}
        print(json.dumps({"mean_std": agg}, indent=2, ensure_ascii=False))
    with open(os.path.join(base_out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
