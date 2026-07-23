"""评价入口（任务书 §3.4、§4、§11）。

所有模型：分 horizon 指标 + 事件窗 MAE（含基率与非转折对照）。
结构化模型（taijiflow 严格版 / taiji_residual taiji 分支）额外输出：
- 条件化依赖度：每种干预在 all / turn_pos / turn_neg / no_turn 子集上的 D
  （判据是 D_turn > D_no-turn，不要求 D_all 很大）；
- 残差模型：修正量诊断（各窗口平均 |C|、门控均值、近零修正占比、分 horizon |C|）。

用法：
  python scripts/evaluate.py --config configs/metr_la_taiji_residual.yaml --ckpt runs/residual_taiji/seed1/best.pt
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from torch.utils.data import DataLoader

from taijiflow.data.events import average_precision
from taijiflow.losses.masked_metrics import horizon_report, masked_mae
from taijiflow.utils import build_datasets, build_model, load_config, load_supports

TAIJIFLOW_MODES = ("permute", "permute_polarity", "permute_motion", "permute_future",
                   "mean", "zero_residual", "permute_boundary")
RESIDUAL_MODES = ("permute", "permute_polarity", "permute_motion", "permute_future",
                  "mean", "permute_boundary")
CAUSAL_MODES = ("permute", "permute_level", "permute_trend", "permute_motion",
                "permute_future", "mean", "permute_boundary")


@torch.inference_mode()
def collect(model, loader, scaler, device, explicit_mode="normal", grab_extras=False):
    model.eval()
    out_keys = ("pred",)
    preds, ys, masks = [], [], []
    ev_keys = ("turn_pos", "turn_neg", "turn_ignore", "trend_sign")
    extras = {k: [] for k in ("correction", "gates", "gate_logits")}
    events = {k: [] for k in ev_keys}
    for batch in loader:
        x = batch["x"].to(device)
        out = model(x, explicit_mode=explicit_mode)
        preds.append(scaler.inverse(out["pred"]).cpu())
        ys.append(batch["y"])
        masks.append(batch["y_mask"])
        if grab_extras:
            for k in ev_keys:
                events[k].append(batch[k][:, 0])
            if "correction" in out:
                extras["correction"].append((out["correction"] * scaler.std).cpu())  # mph
            if "gates" in out:
                extras["gates"].append(out["gates"].cpu())
            if "gate_logits" in out:
                extras["gate_logits"].append(torch.sigmoid(out["gate_logits"][:, 0, :, 0]).cpu())
    res = {"pred": torch.cat(preds), "y": torch.cat(ys), "mask": torch.cat(masks)}
    if grab_extras:
        for k in ev_keys:
            res[k] = torch.cat(events[k])
        for k, v in extras.items():
            if v:
                res[k] = torch.cat(v)
    return res


def _subset_masks(res):
    keep = ~res["turn_ignore"]
    tp, tn = res["turn_pos"], res["turn_neg"]
    mask = res["mask"]
    return {
        "all": mask,
        "turn_pos": mask & tp.unsqueeze(1),
        "turn_neg": mask & tn.unsqueeze(1),
        "no_turn": mask & (keep & ~tp & ~tn).unsqueeze(1),
    }


def _masked_abs_mean(t, mask):
    m = mask.float()
    return ((t.abs() * m).sum() / m.sum().clamp(min=1.0)).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    p_fwd, p_bwd = load_supports(cfg["data"])
    train_ds, _, test_ds = build_datasets(cfg["data"], with_turn_labels=True,
                                          events_cfg=cfg.get("events"))
    loader = DataLoader(test_ds, batch_size=cfg["data"].get("batch_size", 64))
    in_dim = train_ds[0]["x"].shape[-1]
    horizon = cfg["data"].get("t_out", 12)
    cm_auto = 2.0 * train_ds.deadband / train_ds.scaler.std

    model = build_model(cfg["model"], train_ds.N, in_dim, p_fwd, p_bwd, horizon,
                        center_max_auto=cm_auto).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])  # 残差模型的 c_max buffer 随 state_dict 恢复

    name = cfg["model"]["name"]
    is_flow = name == "taijiflow" and not cfg["model"].get("ordinary_latent", False)
    is_resid = name == "taiji_residual" and cfg["model"].get("branch", "taiji") == "taiji"
    is_causal = name == "taiji_causal" and cfg["model"].get("branch", "taiji") == "taiji"

    res = collect(model, loader, train_ds.scaler, device, grab_extras=True)
    pred, y = res["pred"], res["y"]
    subs = _subset_masks(res)
    report = {"test": horizon_report(pred, y, subs["all"])}
    normal_mae = {k: masked_mae(pred, y, m).item() for k, m in subs.items()}

    keep = ~res["turn_ignore"]
    declining = keep & (res["trend_sign"] < 0)
    rising = keep & (res["trend_sign"] > 0)
    report["events"] = {
        "base_rate_yang_in_yin": res["turn_pos"][declining].float().mean().item(),
        "base_rate_yin_in_yang": res["turn_neg"][rising].float().mean().item(),
        "n_declining": int(declining.sum()), "n_rising": int(rising.sum()),
        "mae_turn_pos_windows": normal_mae["turn_pos"],
        "mae_turn_neg_windows": normal_mae["turn_neg"],
        "mae_no_turn_windows": normal_mae["no_turn"],
    }
    if is_flow and "gate_logits" in res:
        g = res["gate_logits"]
        report["events"]["prauc_yang_in_yin"] = average_precision(
            g[declining].numpy(), res["turn_pos"][declining].float().numpy())
        report["events"]["prauc_yin_in_yang"] = average_precision(
            (1.0 - g)[rising].numpy(), res["turn_neg"][rising].float().numpy())

    # 修正量诊断（任务书 §11:期望 |C|_turn > |C|_no-turn,非转折处接近 0）
    if "correction" in res:
        c = res["correction"]  # [Btot, K, N] mph
        report["correction_stats"] = {
            "mean_abs": {k: _masked_abs_mean(c, m) for k, m in subs.items()},
            "per_horizon_mean_abs": [
                _masked_abs_mean(c[:, k], subs["all"][:, k]) for k in range(c.shape[1])],
            "frac_below_0.1mph": (c.abs() < 0.1).float().mean().item(),
        }
        if "gates" in res:
            report["correction_stats"]["mean_gate_pos"] = res["gates"][..., 0].mean().item()
            report["correction_stats"]["mean_gate_neg"] = res["gates"][..., 1].mean().item()

    # 条件化依赖度（任务书 §11):判据 D_turn > D_no-turn
    if is_flow or is_resid or is_causal:
        modes = TAIJIFLOW_MODES if is_flow else (CAUSAL_MODES if is_causal else RESIDUAL_MODES)
        dep = {}
        for mode in modes:
            r = collect(model, loader, train_ds.scaler, device, explicit_mode=mode)
            dep[mode] = {
                k: {"mae": masked_mae(r["pred"], r["y"], m).item(),
                    "D": (masked_mae(r["pred"], r["y"], m).item() - normal_mae[k]) / normal_mae[k]}
                for k, m in subs.items()}
        report["dependency"] = dep

    print(json.dumps(report, indent=2, ensure_ascii=False))
    out_path = os.path.join(os.path.dirname(args.ckpt), "eval_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
