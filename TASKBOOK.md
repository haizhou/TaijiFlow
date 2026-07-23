# TaijiFlow 项目技术任务书（v3，2026-07-22 定稿）

**TaijiFlow: A Neighbour-Conditioned Bipolar Phase-Space Graph Network for Traffic Forecasting**

v3 在 v2 基础上整合第三轮评审的全部修订：严格动力学通路（堵死 Decoder 旁路与 GRU
侧信道）、显式状态去冗余（极性/运动/未来门控）、有界动态中心、Phase 1 门控命名规范、
全图同步 scheduled sampling、事件标签的原始有效性门控与 L_event 显式化、外部基线与
归因基线分表。**本文件是唯一权威规格，实现与本文件冲突时以本文件为准。**

---

## 1. 任务设置（不变）

- METR-LA（207 传感器）为主，PEMS-BAY（325 传感器）为第二数据集；
- 5 分钟平均速度；输入 12 步（60 分钟），预测 12 步（60 分钟）；
- Masked MAE / RMSE / MAPE，报告 horizon 3 / 6 / 12 及全 horizon 均值；
- 按时间顺序 70/10/20 切分；归一化 / deadband / 事件阈值只用训练段。

核心研究假设（可证伪）：

> 交通传感器的状态不仅取决于当前速度与邻居特征，还取决于一个由上下游道路动态塑造的
> 局部状态边界。将当前主导趋势、相位运动与未来极性门控显式分离，并让所有节点在未来
> 预测过程中联合滚动、持续相互影响，可以改善对拥堵形成、停滞和恢复过程的预测。

## 2. 数据含义与缺失值协议

### 2.1 差分的物理含义

Δv 只称"离散速度变化 / 速度趋势"，Δ²v 只称"趋势变化"，不得称物理加速度或 jerk。

### 2.2 缺失值（必须严格执行）

- 缺失编码由数据配置决定（`missing_value: 0.0` 为 METR-LA 约定；NaN 恒视为缺失；
  `missing_value: null` 表示只有 NaN 是缺失）——**不硬编码"0 即缺失"**；
  缺失绝不解释为车辆静止；
- 输入侧：仅向前填充（ffill，只用过去；bfill 泄漏未来，禁止）；开头缺失用训练段均值；
  valid 掩码是输入的最后一个特征通道；
- 归一化只用训练段有效观测；损失侧 Masked 指标只在有效目标上计算；
- **事件侧只信原始有效观测**：斜率窗口内有效点 < min_valid_slope（默认 3/4）即不可用，
  不允许 ffill 填充值制造人工趋势（尤其是假"停滞"）；事件窗缺失比例超阈值同样 ignore。

## 3. 模型总体结构（v3）

### 3.1 显式太极状态（3 维，无冗余）

```
p_state  = σ(u)                  当前极性
q_motion = tanh(u_k − u_{k-1})   相位运动（阴/阳 × 向外扩/向内收 四象限）
g_future = σ(gate logit)         未来极性门控
Z = [p_state, q_motion, g_future, r₁..r_R]，z_dim = 3 + R
```

投影：u = (d¹−c)/r±（无分支）。v2 的强度 s=tanh|u| 因与 p 数学冗余
（s = tanh|logit(p)|）而移除，代之以携带新信息的 q_motion。

**语义声明（降级后的准确表述）**：显式状态由构造保证的是**相对动态边界的单调双极
语义**——p_state 对 d¹ 单调、以动态中心 c 为界；其与真实速度趋势的一致性通过辅助
监督与事后校准验证，不得声称"由构造保证真实趋势方向"。

**有界动态中心**：c = κ·tanh(·)，κ = center_max，默认 auto = 2×deadband/σ
（训练段统计，标准化单位）——限制 c 作为自由编码通道的带宽。r 经 softplus + r_min 恒正。

**命名规范**：Phase 1（无监督）中 g_future 只称"未来极性门控"，不称"概率"；
只有开启 gate 监督并校准后才可称转向/未来极性概率。

**历史步语义范围**：显式状态在**当前时刻及未来 12 步**（共 13 个时刻）通过重投影保持
一致语义；历史 12 步不逐步生成边界（q_motion 初始化时 t−1 的 u 复用 Θ_t，已注明）。

### 3.2 严格动力学通路（正式模型，版本 B）

初始化：H_t **只用于初始化** Z_t、Θ_t、g₀（H_t 不进入任何滚动步的计算）。

每个未来步 k = 1..12，全部节点同步执行：

```
M_k  = DirectionalGNN_z(Z_{k-1}, A)            # 消息只从 Z 计算
Θ_k  = BoundaryNet_roll(Z_{k-1}, M_k)           # 边界持续变形（受 permute_boundary 干预）
(r_k, g_k, Q_k) = Transition(Z_{k-1}, M_k, Θ_k; r_{k-1})
Δv̂_k = Decoder(Q_k, v̂_{k-1}, k)                # 严格:不读 H_t、不直读 M/Θ
v̂_k  = v̂_{k-1} + Δv̂_k
(p_k, u_k) = 投影(v_used_k − v_used_{k-1}, Θ_k)  # 语义重投影
Z_k  = [p_k, tanh(u_k − u_{k-1}), g_k, r_k]
```

**跨步记忆封闭性**：跨步记忆只存在于 Z 的残差维——GRUCell 的隐状态维度就是
residual_dim，r_k 直接是 Z 的残差分量。v2 的独立 32 维 GRU 隐状态（H_t 初始化、
跨步传递的侧信道）已废除。explicit 档（R=0）转移为无记忆前馈。
不变式：**步 k 的一切 = f(全图 Z_{k-1}, v̂_{k-1}, k)**。

**Q_k**：Transition 输出的无记忆工作表示（宽度 q_dim），是 Decoder 的唯一状态入口；
M、Θ 必须经 Transition 汇入 Q_k，不得直连 Decoder。

**scheduled sampling（训练合法、推理红线）**：v_used 训练时以概率 ε 取真实未来速度，
ε 线性退火到 0；推理永远 ε=0。**全图同步**：coin 形状 [B,1]——同一样本同一步所有
节点共用同一选择，禁止逐节点混用真实/预测速度（避免"真假混合路网"）。
另设滚动课程：start_k=3 逐步放开到 12。

版本 A（静态一次性多步）保留为消融/原型，不受严格通路约束。

### 3.3 三档瓶颈与解码器上下文

| 配置 | Z 组成 | Decoder 输入 | 角色 |
|---|---|---|---|
| Taiji-Explicit | 3 显式维，R=0，无记忆转移 | (Q_k, v̂, k) | 最纯声明版 |
| **Taiji-Bottleneck（主模型）** | 3 显式维 + R=4 | (Q_k, v̂, k) **严格** | 正式模型 |
| Taiji-Bottleneck-with-Context | 同上 | + 冻结 H_t | 宽松消融，量化严格性代价 |
| Taiji-Unconstrained | 3 显式维 + R=32 | (Q_k, v̂, k) | 负面对照 |

理由：若主模型保留 H_t 旁路，D_explicit≈0 时无法区分"太极结构无效"与"Decoder 绕过"。

### 3.4 显式状态依赖度检验（细粒度，列入验收标准）

干预作用于**每个滚动步、DirectionalGNN_z 之前**，打乱会传播进消息/边界/转移/预测：

- permute（3 显式维整体）/ permute_polarity / permute_motion / permute_future；
- mean（显式维批均值化）；zero_residual（残差清零）；
- permute_boundary（Θ 沿 batch 置换）。

每种干预报告 `D = (MAE_干预 − MAE_normal)/MAE_normal`。D≈0 时结论必须如实写为
"模型未真正使用该结构分量"。

## 4. 转向事件与未来极性标签（唯一定义）

平滑（窗口 smooth=3 因果滑动平均）后取 4 点最小二乘斜率；δ_n 按传感器取训练段
|斜率| 的 q 分位数（默认 q=0.6）。

- **当前趋势**：β_past = Slope(ṽ[t−3:t])，|β_past|>δ_n 且斜率窗有效点 ≥ min_valid_slope
  才有定义；trend_sign ∈ {−1,0,+1} 随标签输出；
- **转向事件**（评价用）：未来 k∈[1,k_window=3] 出现反向显著趋势（其斜率窗同样受
  有效性门控）且持续 ≥ k_persist=3 步；
- **未来极性标签**（g_future 监督用）：只看未来窗口显著持续趋势方向，不要求当前趋势；
  上下同现或方向不明 → ignore；
- **L_event = k_window + max(斜率窗 3, k_persist)**：标签需读到 t+L_event；全序列预计算，
  末尾不足 L_event 的时刻一律 ignore（自动测试覆盖）；标签 lookahead 跨 split 边界与
  预测目标同范畴（监督目标、非输入，DCRNN 协议惯例），已注明；
- 标签只作监督目标，绝不进入模型输入。

事件指标：PR-AUC（主）——阴中有阳 = 当前显著下降样本中 g_future 对"未来转升"的检出；
阳中有阴 = 当前显著上升样本中 (1−g_future) 对"未来转降"的检出；另报事件窗速度 MAE、
加权 F1、recall、转折时间误差。训练用 focal/weighted BCE。

## 5. 损失

```
L = L_forecast(MaskedMAE) + λ_p·L_polarity + λ_g·L_gate + λ_s·L_boundary
```

- Phase 1：λ_p = λ_g = λ_s = 0；
- L_polarity：p_state 对 (Δv > deadband) 的 BCE，deadband 内样本剔除；
- L_gate：g_future 对未来极性标签的 focal BCE（§4）；
- L_boundary：Σ w_t‖Θ_t−Θ_{t-1}‖₁，**w_t 是数据的固定函数**
  （w_t = exp(−‖邻域观测速度变化‖₁/τ)，τ 训练段统计；代码 assert 不可导）。

## 6. 实验设计

### 6.1 外部基线（报告精度水平）

Graph WaveNet（已实现）；DCRNN 等其余公开强基线可引用文献数字。

### 6.2 归因基线（论文核心比较，全部共享滚动骨架）

同一份代码、同一 Temporal Encoder / Directional GNN / 12 步联合滚动 / scheduled
sampling / Decoder / 参数预算 / 损失 / 课程，仅状态结构不同：

1. Ordinary Latent Rollout（自由状态，GRU 隐状态=整个 Z）；
2. Fixed Bipolar Rollout（固定边界 c=0, r⁻=r⁺）；
3. Dynamic Taiji Rollout（主模型）。

### 6.3 消融（配置切换，禁止复制代码）

static_rollout / ordinary_latent / tier_explicit / tier_unconstrained /
decoder_context / no_direction / symmetric_boundary / fixed_boundary / no_future_gate。

方向性表述规范：DCRNN/GWNet 已有前反向扩散，"区分上下游"不是卖点；增量是
**方向化消息调制边界与转向条件**（m_up, m_down → Θ）。

### 6.4 执行顺序

Phase A 正确性（已完成，59 tests）→ Phase B 单种子筛选（GWNet / Ordinary Latent /
版本 A / 版本 B 严格 / 版本 B context）→ Phase C 关键消融 → Phase D 5 种子 ×
{METR-LA, PEMS-BAY} + 依赖度分析 + 事件指标，mean ± std。
辅助 loss 开启后必须加入"GWNet + 相同标签相同损失的普通门控头"对照。

## 7. 数据层接口（双数据集）

TrafficWindows 统一接口；节点数、路径、邻接、缺失编码、归一化、切分全由配置决定。

## 8. 泄漏红线（违反任何一条即实验无效）

1. 禁止随机打乱时间点后切分；
2. 归一化 / deadband / δ_n / τ / κ 只用训练段；
3. 输入特征禁止包含未来真值（含 bfill）；
4. 推理时滚动 ε=0，只用模型自身预测；
5. 事件标签只作监督目标，不进输入；
6. 一切模型选择只看验证集。

## 9. 验收标准

1. 命令行完整训练 GWNet 与 TaijiFlow（A/B、严格/context）；
2. 自动测试覆盖：数据形状、切分、无泄漏、边界正性与中心有界、重投影语义
   （极性+运动分量）、严格通路结构（Decoder 输入维度、GRU 隐状态=残差维、explicit
   档无记忆）、细粒度干预生效、SS 全图同步、事件末尾 ignore、斜率窗有效性门控；
3. 动态尺度恒正、|c|≤κ、无 NaN；所有消融由配置切换；
4. 输出 15/30/60 分钟指标、参数量、训练耗时、多种子 mean±std；
5. 输出 7 种干预的完整 D 值与事件 PR-AUC；
6. 拥堵形成与恢复案例图各至少一个；
7. 任何性能结论必须来自实际运行，禁止预填结果。

## 10. 第二阶段（冻结）

多尺度、六爻、八卦、五行全部推迟；若结果不支持，接受"不做二期"的结论。

## 11. v4 附录：残差修正架构 TaijiResidual（2026-07-22 第四轮定稿）

Phase B（探索性，单种子）证据：版本 A 依赖度≈0（在其优化目标与计算通路下几乎未利用
显式边界）；Strict 真正依赖太极变量但精度代价明显；Context ≈ Ordinary Latent。
据此收缩任务：**强基础模型负责一般预测，太极结构只承担转折相关的系统性残差修正。**

### 11.1 架构

```
V̂ = V̂_GWNet(冻结) + C,   δd_k = G⁺A⁺ − G⁻A⁻,   C_k = c_max·tanh(Σδd/c_max)
```

- 修正的是**趋势增量**而非水平残差（转折方向 ≠ 残差符号：恢复中基线可能预测过高）；
- 转阳门只能上调轨迹斜率、转阴门只能下调；c_max 由训练集残差 0.95 分位确定；
- 门控/幅度头只读 [p, q_motion, g_future, Θ, e_k]；禁止读取基础隐藏态、原始速度
  历史、自由残差向量、自由 Transition 隐状态；
- 状态由**修正后**速度链语义重投影更新；
- 零初始化：末层 W=0 + amp bias=−8 / gate bias=−4 → 初始时 V̂ **精确等于** 冻结
  GWNet（W=0 使两支路逐点抵消，有单元测试），梯度非零；
- 稀疏先验 λ‖δd‖₁ 带 warmup（epoch 1–5 为 0，6–15 线性升满），λ 只按验证集选。

### 11.2 对照（严格同构）

free：同维自由状态 + 同规模自由 Transition，其余（冻结基线/图传播/滚动/门控幅度头/
损失/预算）完全相同，参数差 <2%；mlp：无图无滚动直接 12 步残差。

### 11.3 评价

条件化依赖度 D_all / D_turn⁺ / D_turn⁻ / D_no-turn（判据 **D_turn > D_no-turn**）；
修正量诊断（各窗口 |C|、门控开启、近零占比，判据 |C|_turn > |C|_no-turn）。

### 11.4 研究声明（收缩后）

> Neighbour-conditioned bipolar dynamics provide a structured residual corrector
> for strong spatiotemporal forecasters.

成功判据与方法论约束见 PREREGISTRATION.md（METR-LA 全部探索性、PEMS-BAY 验证性、
规格先冻结再跑确认、同种子配对差）。措辞规范："版本 A 未利用显式边界"是当前实验
观察，不得写成"有旁路必然绕过"的一般规律。
