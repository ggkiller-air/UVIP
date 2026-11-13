# UViP 方法说明与绘图指南

版本：2026-11-04，依据当前实际代码及已确定的实验协议整理。

本文用于向外部绘图工具或合作者说明方法，可独立阅读。研究范围是 **ManiFeel、UniVTAC、Tabero**。文中的结构描述优先于更早讨论稿；不包含实时训练进度，也不预设实验已经取得性能提升。UViP 使用项目现有名称，不额外编造英文全称。

## 1. 方法的核心思想

多模态操作策略接收视觉、触觉、本体状态和语言，但不同观测在不同状态下对动作预测的作用可能不同。我们先利用冻结的 Teacher，比较“完整输入”和“移除某个输入组”时的动作预测损失，得到逐观测窗口的 **有符号 utility 标签**。随后训练 Student 从当前观测预测 utility，并结合观测上下文，通过 FiLM 自适应调制视觉与触觉特征，供动作策略使用。

整个流程包含三个环节：

1. **准备 Teacher**：DP 路线训练完整输入、无模态 dropout、仅动作监督的 L1 Teacher；高级策略路线复用发布的原生 Teacher。
2. **离线生成 utility**：冻结 Teacher，以配对的输入移除实验生成 signed utility，并保存标签与 RMS 缩放尺度。
3. **学习和部署 Student**：学习 utility 预测与动作策略；部署时只需当前观测，由 Student 自己预测 utility，无需运行 Teacher 或重新做输入移除实验。

这是由 Teacher 损失差监督的特征调制方法。Utility 不是 attention weight，也不是经 softmax 得到的模态概率；当前实现没有根据 utility 硬删除传感器。

## 2. 绘图中统一使用的符号

| 符号 | 含义 | 建议图中文字 |
|---|---|---|
| \(o_t\) | 当前观测窗口，包括传感器历史及语言 | Multimodal observations |
| \(a\) | 数据集中的示范动作序列，仅训练/打分使用 | Demonstration actions |
| \(V_i\) | 第 i 路视觉相机 | Vision |
| \(T_i\) / \(T\) | 独立触觉图像 / Tabero 合并的 Field 输入 | Tactile |
| \(P\) | 本体或末端状态 | Proprioception |
| \(L\) | 任务语言 | Language |
| \(h_i\) | 一个模态的 token 或 token block | Sensor features |
| \(z_t\) | DP 中尚未融合语言的 256D 状态表示 | Sensor context |
| \(c_t\) | 纯观测构成的 256D 上下文；DP 中已融合语言 | Observation context |
| \(u_t\) | 冻结 Teacher 生成的原始 signed utility | Teacher utility labels |
| \(\widetilde u_t\) | RMS 缩放后的监督目标 | Normalized utility targets |
| \(\widehat u_t\) | Student 预测的归一化 signed utility | Predicted utility |
| \(\operatorname{sg}(\cdot)\) | 前向值不变、反向停止梯度 | Stop-gradient / SG |
| \(r_t\) | 128D FiLM 条件向量 | FiLM conditioning |
| \(x_\tau,\tau\) | 加噪动作及 diffusion/flow 时间 | Noisy actions / time |

这里用 \(t\) 表示观测时刻、\(\tau\) 表示扩散或 flow 时间，避免在图中混淆。代码里部分变量把已经融合语言的 \(c_t\) 也称为 `z_t`；绘图统一采用本表命名。

## 3. 离线 utility 标签如何生成

对一个观测—动作样本 \((o_t,a)\)，冻结同一个 Teacher \(\pi_T\)。完整输入为 \(o_t\)，移除输入组 \(m\) 后为 \(o_t^{-m}\)。定义：

\[
u_{t,m}=\mathbb E_{\epsilon,\tau}\left[
\ell_T(o_t^{-m},a;\epsilon,\tau)
-\ell_T(o_t,a;\epsilon,\tau)
\right].
\]

每次 full/removed 比较共享 **同一个动作目标、同一份 noise、同一个 timestep/flow time、同一套动作有效维度和时间 mask**。只改变观测输入条件。使用确定性观测预处理，关闭随机图像增强。

- \(u_{t,m}>0\)：移除该输入后 Teacher 损失升高，完整输入中的该组信息有助于当前动作预测。
- \(u_{t,m}<0\)：移除后损失反而降低；保留负值，不截零。
- \(u_{t,m}\approx0\)：在指定 Teacher、损失和观测窗口下，移除影响较小。

“移除”发生在对应 token、presence flag 或原生 attention mask 上，需清除相关旁路。它不是简单把原始图像或触觉值涂黑后继续经过带 bias 的编码器。FTP 的 P 移除还覆盖 state/Fourier 到 adaRMS 的路径。

除了逐输入组移除，还计算整组 `vision` 和 `tactile` 的 utility。它们是**独立移除实验得到的附加标签维度**，不是单路 utility 相加，也不对应新增传感器 token。

### 3.1 标签估计与缩放

| 路线 | Teacher 原生目标 | 当前标签采样 |
|---|---|---|
| 三个 benchmark 的 DP | 带原生有效 mask/权重的 DDPM 噪声预测损失 | K64 分层随机采样，保存估计方差等诊断 |
| UniVTAC FTP-1 | 带原生动作 slot/时间 mask 的 flow-matching 损失 | K8，原生 Beta 时间分布的分层逆 CDF 中点及共享噪声 |
| Tabero-VTLA | 原生 weighted-full flow-matching 损失 | K8，采用同类原生 flow-time 采样 |

DP 的 K64 使用 100 个离散 timestep，分层区间为 `0–11 / 12–24 / 25–49 / 50–74 / 75–99`，样本数 `16/12/12/12/12`，期望权重 `.12/.13/.25/.25/.25`。图中可仅写 `Paired K-sample loss differences`，在附注区分 DP K64 与 native K8；不要把 K64 画成所有路线统一配置。

对训练标签按维度计算 RMS，作为固定尺度：

\[
s_m=\max\!\left(\sqrt{\mathbb E_{\mathrm{train}}[u_{t,m}^{2}]},\varepsilon\right),
\qquad \widetilde u_{t,m}=u_{t,m}/s_m.
\]

不减均值、不裁剪、不做 softmax。ManiFeel DP 和 UniVTAC DP 使用各自训练集合的逐维 RMS；Tabero DP 按原生 instruction index、逐维计算 RMS；FTP 每个单任务独立计算；Tabero-VTLA 使用其联合训练集合的逐维 RMS。

### 3.2 离线部分的画法

```text
同一观测 o、示范动作 a、共享 noise/time
       ├── Full observations ──── Frozen Teacher ──── loss_full
       └── Remove group m ─────── Frozen Teacher ──── loss_removed
                                                       │
                     signed utility = loss_removed − loss_full
                                                       │
                         Paired sampling + RMS scaling
                                                       │
                                  Offline utility label bank
```

两个 Teacher 方框是**共享权重的同一个冻结 Teacher 的两种调用**。图中可用权重共享连接或统一大框表示，避免误画成两个独立训练的模型。

## 4. Student 的共同 UViP 模块

各路线都采用以下逻辑：

\[
\widehat u_t=g_\phi(\operatorname{sg}(c_t)),
\]

\[
r_t=\operatorname{Concat}\left[
f_c(c_t),\ f_u(\operatorname{sg}(\widehat u_t))
\right]\in\mathbb R^{128},
\qquad f_c:\mathbb R^{256}\to\mathbb R^{64},\quad
f_u:\mathbb R^{d_u}\to\mathbb R^{64}.
\]

每个视觉或触觉分支有独立的 FiLM 参数生成头：

\[
(\Delta\gamma_i,\beta_i)=H_i(r_t),\qquad
h'_i=(1+\Delta\gamma_i)\odot h_i+\beta_i.
\]

FiLM 最后一层零初始化，因此初始 \(\Delta\gamma_i=0,\beta_i=0\)，该调制本身是恒等映射。对于原生 token block，同一分支的 channel-wise 参数广播到该 block 的 token 位置。

**绘图中的关键连接：**

1. \(c_t\) 分成两路：一路经过 SG 到 Utility Predictor；另一路直接到 Context Projection。
2. \(\widehat u_t\) 分成两路：一路接受 Utility Loss；另一路经过 SG 到 Utility Projection，再用于动作相关调制。
3. FiLM 同时使用 context 和 predicted utility，不是仅把 utility 乘到传感器特征上。
4. 只对 V/T 分支使用 FiLM。P/L 保持自己的特征路径，但会参与上下文计算，并影响调制。
5. \(c_t\) 不包含示范动作、加噪动作或 diffusion/flow time，utility 因而可以仅凭观测预测。

## 5. DP + UViP 的完整结构

### 5.1 继承的 L1 观测编码

DP Teacher 的 L1 表示 **late-language 结构**，不是 L1 范数损失。视觉/触觉/状态先独立编码，再融合语言：

```text
V/T 图像历史 → 各自独立 ResNet18 + GroupNorm
             → 每帧 512D → 两帧拼接 1024D → 每路 256D token
P 状态历史   → 两帧拼接 → MLP → 256D token
Tabero T     → marker history → causal TCN → 256D token

非语言 tokens + sensor identity + presence flags
             → Fusion MLP → z_t [256D]
冻结 CLIP 的语言表示 e_L [512D]
             → concat(z_t, e_L) → Late-language MLP → c_t [256D]
```

Student 继承选定 Teacher 的 encoder、sensor fusion、late-language head 和 normalizer。语言同时通过一个**新增的** `512→256` 投影，形成供 Student attention 使用的语言 token \(h_L\)。CLIP 特征生成器保持冻结；这个新增投影在 B/C 可训练。

### 5.2 Utility-conditioned FiLM 与 cross-attention

得到 \(c_t\) 和 \(\widehat u_t\) 后，按第 4 节生成 FiLM 条件并调制 V/T tokens。DP 还新增 query 与 cross-attention：

\[
q_t=c_t+f_q(\operatorname{sg}(\widehat u_t))\in\mathbb R^{256},
\]

\[
H'_t=[h'_{V_1},\ldots,h'_{T_1},\ldots,h_P,h_L],
\qquad v_t=\operatorname{MHA}(q_t,H'_t,H'_t).
\]

MHA 为 **256D、4 heads、单个 query token**。其中 Q 来自 context 与 utility，K/V 来自调制后的传感器 tokens 及未调制的 P/L tokens。Attention 输出经 LayerNorm 和带残差的 FFN 得到 256D action conditioning，送入 Conditional U-Net。

对应当前实现的归一化形式为 `y = LN(v)`、`conditioning = LN(y + FFN(y))`；这里两次 LN 使用同一个模块。主图标为 `Norm + FFN` 即可。

```text
传感器编码 ──────────────── V/T tokens ── FiLM ──────────┐
      │                   P token ──────────────────────┤
      └── Sensor fusion → z_t                           │
语言 CLIP ──────────────── Late-language → c_t           │
      └── New language projection → L token ─────────────┤
                                                        │ K,V
c_t ── SG ── Utility Predictor ── u_hat                   │
 │                                │                     │
 │                                └─ SG ─┬─ Utility projection
 ├─ Context projection ──────────────────┴─ concat → FiLM heads
 │
 └────────────────── (+ utility query projection) ── Q ─┤
                                               4-head Cross-Attention
                                                        │
                                                   Norm + FFN
                                                        │
                                         Conditional Diffusion U-Net
                                               ↑ noisy action/time
                                                        │
                                             Predicted action chunk
```

`utility query projection` 也接收经过 SG 的预测 utility，其最后一层零初始化。图中应画清 query 分支的来源，避免将 Utility Loss 接到它上面。

**DP 的动作 U-Net 是重新初始化的。** 虽然继承了 Teacher encoder、FiLM 初始为恒等映射，但整个 DP Student 初始输出不要求与 Teacher 相同；新增 attention 和 fresh U-Net 都会改变动作路径。

## 6. 原生 FTP-1 / Tabero-VTLA + UViP 的完整结构

这两条路线保留原生预训练动作模型，以 UViP 调制原生观测 token blocks。

### 6.1 上下文与调制

在原生跨模态融合之前，取 V/T/P/L 的观测特征，分别 masked-pool，再投影为 256D。拼接各组投影与 presence flags，经 MLP 得到 \(c_t\)。它不是 DP 的 late-language L1 context，而是新增的观测 context。

```text
原生视觉 / 触觉 / 状态 / 语言编码器
                   │
            Prefusion native tokens
                   ├── masked pool + 每组投影256D
                   │          → concat + flags → Context MLP → c_t
                   │                                      ├─ SG → Utility Predictor → u_hat
                   │                                      └─ Context projection          │
                   │                                                concat ← Utility projection ← SG
                   │                                                  │
                   └── V/T native blocks ← FiLM parameters ← FiLM heads
                              │
                      Modulated native observations
                              │
                  原生多模态 Transformer / Action Expert
                              ↑
             原生 noisy-action embedding、time/state 路径
                              │
                      原生 action output head
```

FiLM 使用原生通道宽度，不把整个原生模型压缩成 256D。256D 只用于新增 context/utility 侧支。

### 6.2 动作路径

原生 flow matching 的训练形式为：

\[
x_\tau=\tau\epsilon+(1-\tau)a,\qquad
v^*=\epsilon-a,\qquad
\tau=0.001+0.999\,b,\ b\sim\operatorname{Beta}(1.5,1).
\]

训练时，原生动作投影将 \(x_\tau\) 编码为动作 tokens，进入原生 attention/action expert；原生 time/state conditioning、输出头和动作语义保持一致。部署从噪声出发，通过原生迭代采样产生动作。

这两条路线**没有新增 DP 式 query projection、额外 cross-attention 或 context-to-action 残差**。原生 Transformer 内部本身有 attention，图中应保留，但不要把它画成新增 UViP attention。

新 FiLM 恒等初始化，FTP 新增 action LoRA 的更新初始为零；Tabero 继承已发布的 action LoRA。相同 noise/time 下，初始化后的原生 Student 应恢复发布 Teacher 的输出。

## 7. 三个 benchmark 的具体对应关系

### 7.1 模态与 utility 维度

| Benchmark / 路线 | 输入组 | Utility 向量顺序 | token/group 数 | Utility 维度 | FiLM 分支数 |
|---|---|---|---:|---:|---:|
| ManiFeel DP | V1,V2,V3,T1,T2,P,L | V1,V2,V3,T1,T2,P,L,vision,tactile | 7 | 9 | 5 |
| UniVTAC DP / FTP-1 | V1,V2,T1,T2,P,L | V1,V2,T1,T2,P,L,vision,tactile | 6 | 8 | 4 |
| Tabero DP / VTLA | V1,V2,T,P,L | V1,V2,T,P,L,vision | 5 | 6 | 3 |

这里 `token/group 数` 对 DP 是窗口级 token 数；对原生模型是输入组数，每组内部可含多个原生 tokens。Tabero 的 T 已包含双指 marker，`remove tactile` 与 `remove T` 重复，因此没有单独增加 tactile 标签维度。

### 7.2 DP 实现尺寸

| 项目 | ManiFeel DP | UniVTAC DP | Tabero DP |
|---|---|---|---|
| 视觉 | front/side/wrist 三路，两帧，各256×256 | head/wrist 两路，两帧，各256×256 | image/wrist 两路，两帧，各224×224 |
| 触觉 | 左右 TacRGB，两帧，各320×240 | 左右触觉图像，两帧，各256×256 | 合并 marker history，`[B,9,198,2]` |
| P 历史 | 两帧7D，EEF xyz + quaternion | 两帧8D，7 joints + gripper | 两帧7D，EEF xyz + axis-angle + gripper |
| 非语言 fusion 输入 | 6×256+6=1542 | 5×256+5=1285 | 4×256+4=1028 |
| Late-language 输入 | 256+512=768 | 768 | 768 |
| Attention token matrix | `[B,7,256]` | `[B,6,256]` | `[B,5,256]` |
| Utility Predictor | 256→256→9 | 256→256→8 | 256→256→6 |
| 每路 FiLM head | 128→128→512，拆为256D scale/bias | 同左 | 同左 |
| 动作序列 | H16×7D，任务动作 mask | H16×8D，joint-next 协议 | H16×13D，pose/gripper + force |
| 执行步数 | 8 | 8 | 8 |
| 选定 Teacher | L1 E50 EMA | 六任务 L1 E300 EMA | L1 E150 EMA |

三条 DP 的动作维度、数据规范和 normalizer 分别保留。Tabero 的 13D 动作包含前7D pose/gripper 和后6D force；整个 chunk 的前6D pose 相对当前 anchor，部署时恢复绝对 pose。FS 体现在动作/力监督及混合控制接口，不画成输入端的未来真实力。

Tabero 保存 reference+8 帧输入，但当前两层三抽头 causal TCN 取末帧输出，有效感受野为最近5帧；原生 VTLA 同样如此。主图写 `Causal Field TCN`，若标注历史长度，区分输入长度9与有效感受野5。

### 7.3 原生模型尺寸

| 项目 | UniVTAC FTP-1 | Tabero-VTLA |
|---|---|---|
| 组织方式 | 六个独立单任务 Teacher/Student | 一个联合多任务 Teacher/Student |
| 原生 V1/V2 token width | 2048 / 2048 | 2048 / 2048 |
| 原生触觉 token width | T1/T2 各512 | 合并 T：2048 |
| 原生 P / L width | 1024 / 2048 | 1024 / 2048 |
| Context MLP | 6×256+6=1542→256→256 | 5×256+5=1285→256→256 |
| Utility Predictor | 256→256→8 | 256→256→6 |
| 视觉 FiLM head | 每路128→4096 | 每路128→4096 |
| 触觉 FiLM head | 每路128→1024 | 128→4096 |
| Action Expert width | 1024 | 1024 |
| 原生输出容器 | H32×120，8个物理有效动作 slot | H50×32，前13D有物理动作/力语义 |
| 动作适配 | 新增 rank16 action-expert LoRA | 继续训练发布模型已有的 action-expert LoRA |

FTP 的48个触觉容器位置不代表48个传感器；当前双 pad 对应两个有效位置。Tabero 原生损失保留19个 padding 输出维度，并保留 force 权重0.1，因此原生32D目标与 DP 13D目标不能在图注中混为一谈。

## 8. 训练损失与梯度关系

Stage 2 的 utility 监督目标始终来自固定 Teacher 标签库，action loss 来自示范动作监督：

\[
\mathcal L_U=\operatorname{Regression}(\widehat u_t,\widetilde u_t),
\qquad
\mathcal L=\mathcal L_A+0.05\,\mathcal L_U \quad\text{（B/C 阶段）}.
\]

DP 的 utility regression 是 Smooth L1，原生 FTP/VTLA 使用 MSE。A 阶段仅优化 \(\mathcal L_U\)。三条 DP 的 action loss 是各自原生 DDPM 目标；两条高级路线使用各自原生 flow-matching 目标。

两个 SG 是图中必须明确表达的机制：

```text
Utility Loss → Utility Predictor → SG(c_t)          梯度在这里停止
Action Loss  → Action/FiLM/Query → SG(u_hat)          梯度在这里停止
Action Loss  → FiLM context projection → c_t        这条梯度路径仍保留
```

DP 在 C 阶段，action loss 可以通过 \(c_t\)、attention 和传感器 tokens 更新继承的 encoder；utility loss 不通过 \(c_t\) 更新 encoder。原生路线的继承观测分支始终冻结，但新增 context/projection/FiLM 模块可以接受 action 梯度。

| 阶段 | DP 路线 | 原生 FTP-1 / VTLA 路线 |
|---|---|---|
| A | 仅训练 Utility Predictor；继承 encoder 和新增动作模块均冻结 | 仅训练 Utility Predictor；新 context 和原生动作路径均冻结 |
| B | encoder 冻结；训练 utility、新增语言投影、FiLM、query、attention、动作 U-Net 等 | 训练 utility、新增 context/FiLM 与 action LoRA；继承视觉/VLM/触觉冻结 |
| C | 解冻继承 encoder，继续联合训练；CLIP 特征生成器仍冻结 | 保持 B 的参数范围，LR 乘0.1；不解冻继承视觉/VLM/触觉 |

DP A/B/C 边界为 E1 / E2–6 / E7起，ManiFeel、UniVTAC 总预算600 epochs，Tabero 总预算200 epochs。原生 FTP 为1000/9000/10000 updates，Tabero-VTLA 为2000/28000/20000 updates。这些预算放补充说明即可，不必挤进主方法图。

## 9. 推荐的主方法图布局

建议横向三栏，标注 **(a) Offline utility supervision / (b) Utility-guided perception / (c) Backbone-specific action learning**。

### (a) 离线监督

画一个灰色背景大框，包含完整/移除输入、共享权重的冻结 Teacher、配对损失差、RMS 与标签库。明确标注 `Training only`。用虚线从标签库连接到 (b) 的 Utility Loss。

### (b) 共同模块

左侧画 V/T/P/L 多路输入，经编码获得观测特征。中心画 Observation Context、Utility Predictor、两个 SG 和128D FiLM conditioning。右侧画按传感器独立的 FiLM heads，连回 V/T feature blocks。

P/L 旁路经过 FiLM 区域，但不经过 FiLM 算子。所有输入组都可贡献 context；utility 向量是 signed vector，不画饼图或概率分配条。

### (c) 两个动作接口小面板

- **DP interface**：调制 tokens 与 P/L → 新增4-head cross-attention（query 来自 context + detached utility）→ Norm+FFN → fresh diffusion U-Net。
- **Native interface**：调制后的 native blocks → inherited Transformer/action expert + action LoRA → inherited action head。用旁注区分 FTP-1 / Tabero-VTLA 的维度。

这两个小面板表示不同 backbone 的接入方式，不能用箭头串联成一次推理同时经过两种策略。

### 图例与配色

| 元素 | 建议样式 |
|---|---|
| 视觉 V | 蓝色 |
| 触觉 T | 橙色 |
| 状态 P | 绿色 |
| 语言 L | 紫色 |
| 新增 UViP 模块 | 深青色边框或淡青色背景 |
| 原生/继承模型 | 灰色边框 |
| Teacher 冻结 | 雪花或锁图标，仅表示该阶段冻结 |
| 前向数据流 | 实线箭头 |
| 离线标签监督 | 虚线箭头 |
| SG | 箭头上的红色短竖线或红色 `SG` 小框 |

不要给整个 DP encoder 永久画锁，因为它在 C 阶段会解冻。若需要表示训练状态，采用 A/B/C 小表，而不是把所有阶段叠在一条箭头上。

## 10. 可直接交给外部绘图工具的说明

> 绘制一张横向、白底、学术论文风格的 UViP 方法图，所有模块使用清晰英文标签。图分三部分：左侧是只在训练中使用的 Offline Utility Supervision，中间是 Utility-Guided Perception，右侧是两个互为替代的动作接口 DP Interface 和 Native Interface。
>
> 左侧：同一观测分别走 Full Observations 和 Remove Input Group m，两路调用共享权重的 Frozen Teacher，并共享示范动作、noise 和 diffusion/flow time；计算 loss_removed − loss_full，经过 Paired Sampling 与 RMS Scaling，保存为 Signed Utility Targets。标签通过虚线连到中间 Utility Loss。标注 DP: K64，Native: K8。
>
> 中间：Vision、Tactile、Proprioception、Language 经编码形成观测特征，并形成 Observation Context c，维度256。c 的一路经过 Stop-Gradient 后输入 Utility Predictor，输出 signed Predicted Utility u_hat；u_hat 与离线标签计算 Utility Loss。c 的另一路投影为64D；u_hat 经过第二个 Stop-Gradient 后投影为64D，两者拼成128D FiLM Conditioning。独立的 FiLM Heads 产生每个视觉/触觉分支的 delta_gamma 和 beta，用公式 h'=(1+delta_gamma)*h+beta 调制该分支。状态和语言不经过 FiLM。Context 与 Utility Predictor 不接收动作目标、noisy action 或 diffusion time。Utility 不做 softmax，不画成概率权重。
>
> 右上 DP Interface：从未调制的 context c 与 detached utility 的 query projection 构造 Q；调制后的视觉/触觉 tokens 与状态、语言 tokens 构成 K/V；新增256D、4-head Cross-Attention，后接 Norm+FFN 和 Fresh Conditional Diffusion U-Net。U-Net 额外接收 noisy actions 和 diffusion time，输出动作序列。
>
> 右下 Native Interface：调制后的原生视觉/触觉 token blocks 与原生状态/语言进入 Inherited Transformer / Action Expert with Action LoRA。原生动作投影接收 noisy actions，保留 native time/state conditioning 和 action head。这里不新增额外 cross-attention、utility query 或 action residual。标注适用于 FTP-1 和 Tabero-VTLA。两个接口彼此不串联。
>
> 用蓝色、橙色、绿色、紫色区分视觉、触觉、状态、语言；新 UViP 模块用青色，继承模型用灰色。实线代表前向数据流，虚线代表标签监督，红色 SG 标识梯度截断。底部附简短表格：ManiFeel utility9/FiLM5，UniVTAC utility8/FiLM4，Tabero utility6/FiLM3。主图不放训练进度、成功率或未经验证的性能数字。

## 11. 可用的英文图注

**UViP overview.** A frozen teacher provides signed utility targets from paired action-prediction loss differences between full and input-removed observations. A student predicts normalized utility from an observation-only context and combines it with that context to generate sensor-specific FiLM parameters. Stop-gradient operations separate utility regression from encoder learning and prevent the action objective from updating the utility predictor. Modulated features condition either a newly trained diffusion policy through utility-conditioned cross-attention or an inherited native action model with action-expert LoRA. Teacher scoring is used only offline; deployment requires only the student and current observations.

## 12. 画图前的核对清单

- [ ] 离线 Teacher 与部署 Student 分开；部署图没有 Teacher scoring 或真实 utility 输入。
- [ ] Utility 是逐窗口 signed vector，非 attention 权重、非模态选择概率。
- [ ] c→predictor 与 u_hat→action 两处 SG 都已画出；c→FiLM 的直接路径仍存在。
- [ ] FiLM 只调制 V/T，P/L 参与 context 并保留自身路径。
- [ ] DP 有新增 query/cross-attention；原生 FTP/VTLA 沿用自己的动作 attention。
- [ ] DP fresh U-Net 与 native inherited action model 的初始化差异明确。
- [ ] ManiFeel/UniVTAC/Tabero 的 utility 维度为9/8/6，FiLM 数量为5/4/3。
- [ ] 整组 vision/tactile utility 没有被画成额外物理传感器或单路数值之和。
- [ ] 原生 context 的256D侧支与 native token 的2048/512/1024D宽度没有混淆。
- [ ] Tabero Field 输入不是触觉 RGB，也没有未来真实力输入；13D DP 与32D native 输出已区分。
- [ ] 没有把损失差称为已证实的因果贡献或成功率增益。

## 13. 对应代码入口

路径均相对本文所在的 `projects/` 目录。

| 内容 | 文件 |
|---|---|
| ManiFeel L1 观测编码 | `AdaViP-main/adavip/manifeel/language_conditioned_obs_encoder.py` |
| ManiFeel L1 utility 打分 | `AdaViP-main/adavip/manifeel/l1_utility_labels.py` |
| ManiFeel 当前 Student | `AdaViP-main/adavip/manifeel/stage2_l1_policy.py` |
| ManiFeel 公共 FiLM/attention/loss | `AdaViP-main/adavip/manifeel/stage2_policy.py` |
| UniVTAC L1 Teacher | `UniVTAC/policy/multitask_dp/l1.py` |
| UniVTAC 当前 utility/Student | `UniVTAC/policy/multitask_dp/l1_uvip.py` |
| UniVTAC 公共 FiLM/attention/loss | `UniVTAC/policy/multitask_dp/stage2.py` |
| Tabero DP Teacher / Field encoder | `AdaViP-main/adavip/tabero/model.py` |
| Tabero DP utility / Student | `AdaViP-main/adavip/tabero/utility.py`、`uvip.py` |
| FTP-1 context / FiLM | `AdaViP-main/adavip/ftp1/modulation.py` |
| FTP-1 原生模型接入 | `AdaViP-main/adavip/ftp1/integration.py` |
| Tabero-VTLA 原生接入 / FiLM | `AdaViP-main/adavip/tabero/vtla.py` |
| 原生路线打分与训练 | `AdaViP-main/adavip/advanced/ftp1_run.py`、`tabero_run.py` |

当前代码依据：AdaViP `b9fb25e`、UniVTAC `d6ea66f`；运行中的实验采用独立冻结源码快照。
