"""训练器（任务书 §5、§6.4）。

- 主损失 Masked MAE（原始单位）；辅助损失默认权重 0；
- scheduled sampling 线性退火（仅训练，推理 ε=0）；
- 滚动长度课程（可选）；
- 早停看验证集 mae_avg（一切模型选择只看验证集，任务书 §8）。
"""
import json
import os
import time

import torch

try:
    from tqdm.auto import tqdm
except ImportError:  # tqdm 缺失时退化为纯文本进度
    tqdm = None

from ..losses.masked_metrics import horizon_report, masked_mae
from ..losses.taiji_losses import boundary_smoothness, focal_bce_with_logits, polarity_bce


class Trainer:
    def __init__(self, model, scaler, device="cpu", cfg_training=None, cfg_loss=None,
                 out_dir="runs/default", deadband=0.5, horizon=12):
        cfg_training = cfg_training or {}
        self.model = model.to(device)
        self.scaler = scaler
        self.device = device
        self.horizon = horizon
        self.deadband = deadband
        self.epochs = cfg_training.get("epochs", 100)
        self.patience = cfg_training.get("patience", 15)
        self.grad_clip = cfg_training.get("grad_clip", 5.0)
        trainable = [p for p in model.parameters() if p.requires_grad]  # 冻结基础模型不进优化器
        opt_kw = dict(lr=cfg_training.get("lr", 1e-3),
                      weight_decay=cfg_training.get("weight_decay", 1e-4))
        if trainable and trainable[0].is_cuda:
            try:
                self.opt = torch.optim.Adam(trainable, fused=True, **opt_kw)
            except (TypeError, RuntimeError):
                self.opt = torch.optim.Adam(trainable, **opt_kw)
        else:
            self.opt = torch.optim.Adam(trainable, **opt_kw)
        # BF16 混合精度(A100):配置 training.amp,归因组内所有模型必须统一开或统一关
        self.amp = bool(cfg_training.get("amp", False)) and str(device).startswith("cuda")
        ss = cfg_training.get("scheduled_sampling") or {}
        self.ss_start = ss.get("start", 0.0)
        self.ss_hold = ss.get("hold_epochs", 0)  # causal 两阶段:hold 期 ε=start(并行 TF)
        self.ss_end_epoch = max(ss.get("end_epoch", 1), self.ss_hold + 1)
        cur = cfg_training.get("rollout_curriculum") or {}
        self.cur_start_k = cur.get("start_k")
        self.cur_grow_every = max(cur.get("grow_every", 1), 1)
        wu = cfg_training.get("sparse_warmup") or {}
        self.sparse_zero_until = wu.get("zero_until", 0)
        self.sparse_ramp_until = max(wu.get("ramp_until", 0), self.sparse_zero_until)
        self.loss_w = {"forecast": 1.0, "polarity": 0.0, "gate": 0.0, "smooth": 0.0,
                       "sparse": 0.0}
        for k, v in (cfg_loss or {}).items():
            self.loss_w[k.replace("_weight", "")] = v
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

    # ---- 调度 ----
    def _ss_prob(self, epoch):
        if epoch < self.ss_hold:
            return self.ss_start
        span = max(self.ss_end_epoch - self.ss_hold, 1)
        return max(0.0, self.ss_start * (1.0 - (epoch - self.ss_hold) / span))

    def _max_rollout(self, epoch):
        if self.cur_start_k is None:
            return None
        return min(self.horizon, self.cur_start_k + epoch // self.cur_grow_every)

    def _sparse_lambda(self, epoch):
        """稀疏惩罚 warmup（任务书 §11）：先 0,线性升到目标,防止修正分支开局即被压死。"""
        lam = self.loss_w["sparse"]
        if lam <= 0 or epoch < self.sparse_zero_until:
            return 0.0
        if epoch < self.sparse_ramp_until:
            span = max(self.sparse_ramp_until - self.sparse_zero_until, 1)
            return lam * (epoch - self.sparse_zero_until) / span
        return lam

    # ---- 损失 ----
    def _compute_loss(self, out, batch, k_steps, epoch=0):
        pred = self.scaler.inverse(out["pred"])
        y = batch["y"][:, :k_steps]
        mask = batch["y_mask"][:, :k_steps]
        loss = self.loss_w["forecast"] * masked_mae(pred, y, mask)

        if (self.loss_w["polarity"] > 0 and "z_seq" in out
                and out["z_seq"].shape[1] == k_steps + 1):
            p_state = out["z_seq"][:, 1:k_steps + 1, :, 0]
            v_last = self.scaler.inverse(batch["x"][:, -1, :, 0])
            prev = torch.cat([v_last.unsqueeze(1), y[:, :-1]], dim=1)
            valid_last = batch["x"][:, -1, :, -1] > 0.5  # valid 是最后一个特征通道
            prev_mask = torch.cat([valid_last.unsqueeze(1), mask[:, :-1]], dim=1)
            loss = loss + self.loss_w["polarity"] * polarity_bce(
                p_state, y - prev, mask & prev_mask, self.deadband)

        # g_future 门控监督（Phase 2）：标签是未来极性，不是转向事件（任务书 §4）
        if (self.loss_w["gate"] > 0 and "fut_pol" in batch and "gate_logits" in out
                and out["gate_logits"].shape[1] == k_steps + 1):
            logits = out["gate_logits"][:, :k_steps + 1, :, 0]
            lab = batch["fut_pol"][:, :k_steps + 1].float()
            ig = batch["fut_ignore"][:, :k_steps + 1]
            loss = loss + self.loss_w["gate"] * focal_bce_with_logits(logits, lab, ig)

        if self.loss_w["smooth"] > 0 and "theta_seq" in out and out["theta_seq"].shape[1] > 1:
            loss = loss + self.loss_w["smooth"] * boundary_smoothness(out["theta_seq"])

        # 无条件稀疏先验（残差模型,任务书 §11）:惩罚趋势增量,"只在必要处修正"
        lam = self._sparse_lambda(epoch)
        if lam > 0 and "delta_d" in out:
            loss = loss + lam * out["delta_d"].abs().mean()
        return loss

    def _to_device(self, batch):
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    # ---- 训练 ----
    def train_epoch(self, loader, epoch, progress=True):
        self.model.train()
        total, n = 0.0, 0
        ss, mk = self._ss_prob(epoch), self._max_rollout(epoch)
        it = loader
        if progress and tqdm is not None:
            it = tqdm(loader, desc=f"epoch {epoch}", leave=False, dynamic_ncols=True)
        for batch in it:
            batch = self._to_device(batch)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp):
                out = self.model(batch["x"], y_norm=batch["y_norm"], ss_prob=ss, max_rollout=mk)
                k_steps = out["pred"].shape[1]
                loss = self._compute_loss(out, batch, k_steps, epoch)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.opt.step()
            total += loss.item()
            n += 1
            if progress and tqdm is not None:
                it.set_postfix(loss=f"{total / n:.4f}", ss=f"{ss:.2f}", K=mk or self.horizon)
        return total / max(n, 1)

    @torch.inference_mode()
    def evaluate(self, loader, explicit_mode="normal"):
        """完整 horizon 推理（ε=0，无课程截断，FP32），返回分 horizon 指标。"""
        self.model.eval()
        preds, ys, masks = [], [], []
        for batch in loader:
            batch = self._to_device(batch)
            out = self.model(batch["x"], explicit_mode=explicit_mode) \
                if explicit_mode != "normal" else self.model(batch["x"])
            preds.append(self.scaler.inverse(out["pred"].float()).cpu())
            ys.append(batch["y"].cpu())
            masks.append(batch["y_mask"].cpu())
        return horizon_report(torch.cat(preds), torch.cat(ys), torch.cat(masks))

    def fit(self, train_loader, val_loader, progress=True, resume=False):
        best, best_epoch, history = float("inf"), -1, []
        start_epoch = 0
        last_path = os.path.join(self.out_dir, "last.pt")
        if resume and os.path.exists(last_path):
            ck = self.load_checkpoint(last_path)
            start_epoch = ck.get("epoch", -1) + 1
            best = ck.get("best_val_mae", float("inf"))
            best_epoch = ck.get("best_epoch", -1)
            if progress:
                print(f"断点续训: 从 epoch {start_epoch} 继续 "
                      f"(best {best:.4f}@{best_epoch})", flush=True)
        t0 = time.time()
        history_path = os.path.join(self.out_dir, "history.json")
        for epoch in range(start_epoch, self.epochs):
            te = time.time()
            train_loss = self.train_epoch(train_loader, epoch, progress=progress)
            val = self.evaluate(val_loader)
            history.append({"epoch": epoch, "train_loss": train_loss, **val})
            improved = val["mae_avg"] < best
            if improved:
                best, best_epoch = val["mae_avg"], epoch
                self.save_checkpoint(os.path.join(self.out_dir, "best.pt"), epoch, best, best_epoch)
            self.save_checkpoint(last_path, epoch, best, best_epoch)  # 断线可续
            if progress:
                print(f"[epoch {epoch:3d}] train_loss {train_loss:.4f}  "
                      f"val_mae {val['mae_avg']:.4f}  rmse {val['rmse_avg']:.4f}  "
                      f"best {best:.4f}@{best_epoch}{' *' if improved else ''}  "
                      f"{time.time() - te:.1f}s", flush=True)
            # 每个 epoch 落盘,训练中途可随时查看
            with open(history_path, "w", encoding="utf-8") as f:
                json.dump({"history": history, "best_val_mae": best,
                           "best_epoch": best_epoch,
                           "train_seconds": time.time() - t0}, f, indent=2)
            if epoch - best_epoch >= self.patience:
                if progress:
                    print(f"早停:{self.patience} 个 epoch 无提升", flush=True)
                break
        self.load_checkpoint(os.path.join(self.out_dir, "best.pt"))
        return history

    # ---- checkpoint ----
    def save_checkpoint(self, path, epoch=0, best=float("inf"), best_epoch=-1):
        torch.save({"model": self.model.state_dict(), "opt": self.opt.state_dict(),
                    "epoch": epoch, "best_val_mae": best, "best_epoch": best_epoch}, path)

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model"])
        self.opt.load_state_dict(ckpt["opt"])
        return ckpt
