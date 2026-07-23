# TaijiFlow

基于动态太极相位空间的交通速度预测（METR-LA / PEMS-BAY）。
完整规格见 [TASKBOOK.md](TASKBOOK.md)（v2，唯一权威文档）。

## 安装

```bash
pip install -r requirements.txt
# 正式训练建议安装 CUDA 版 PyTorch（本仓库当前在 CPU 版下也可完整运行测试）
```

## 数据

```bash
python scripts/download_data.py
# 自动下载失败时按脚本打印的说明手动下载,放入 data/：
#   data/metr-la.h5  data/adj_mx.pkl  data/pems-bay.h5  data/adj_mx_bay.pkl
```

## 训练

```bash
# 主基线
python scripts/train.py --config configs/metr_la_graphwavenet.yaml
# TaijiFlow 正式模型(版本 B:联合滚动 + Bottleneck)
python scripts/train.py --config configs/metr_la_taijiflow.yaml
# 单种子
python scripts/train.py --config configs/metr_la_taijiflow.yaml --seed 1
# 消融(全部由配置切换)
python scripts/train.py --config configs/ablations/ordinary_latent.yaml
```

## 评价

```bash
python scripts/evaluate.py --config configs/metr_la_taijiflow.yaml \
    --ckpt runs/taijiflow/seed1/best.pt
# 输出:15/30/60 分钟 MAE/RMSE/MAPE、依赖度 D_explicit(permute/mean/zero_residual)、
# 转折事件 PR-AUC 与事件窗 MAE
```

## 测试（Phase A，不需要真实数据）

```bash
python -m pytest tests/ -q
```

## 目录

```
TASKBOOK.md            规格(v2)
configs/               主配置 + ablations/(base 继承,只写差异项)
scripts/               download_data / train / evaluate
taijiflow/data/        dataset(缺失值协议) / adjacency / events(转向事件定义)
taijiflow/models/      temporal_encoder / directional_gnn / taiji_boundary /
                       taiji_projection / taiji_transition / taiji_decoder /
                       taijiflow(组装) / graph_wavenet(基线)
taijiflow/losses/      masked_metrics / taiji_losses
taijiflow/training/    trainer(scheduled sampling + 滚动课程 + 早停)
taijiflow/visualization/  phase_plot / boundary_plot / sensor_case_plot
tests/                 Phase A 正确性测试(合成数据)
```

## 实验顺序（任务书 §6.4）

Phase A 正确性测试 → Phase B 单种子筛选(GWNet / 参数匹配 / Ordinary Latent /
版本 A / 版本 B) → Phase C 关键消融 → Phase D 5 种子 × 双数据集正式验证。
任何性能结论必须来自实际运行。
