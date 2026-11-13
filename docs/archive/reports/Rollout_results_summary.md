# Rollout 核心结果汇总

更新日期：2026-11-09。本文件只保留本轮 **8 组主实验**：三个 benchmark 的 DP Stage1 / Stage2，以及 UniVTAC 的 FTP-1+UViP、Tabero 的 VTLA+UViP；八组均已完成。原始高级方法仅作必要基线。历史选型、探索实验、额外checkpoint、旧环境结果及运行过程统一归档至 [Rollout_results.md](Rollout_results.md)。

## 1. 八组主结果

| # | Benchmark | 方法 | 采用权重 | 评测规模 | 成功率 / Avg |
| --- | --- | --- | --- | --- | --- |
| 1 | ManiFeel | DP Stage1 | L1 E50 EMA | 3评测seeds × 每任务env100；2,700条 | **41.74% ± 1.34** |
| 2 | ManiFeel | DP Stage2（DP+UViP） | 逐任务E20/E50/E200/E400 EMA组合 | 每任务env100；组合900条 | **51.33%（462/900）** |
| 3 | UniVTAC | DP Stage1 | L1 E300 EMA | 3评测seeds × 每任务env100；1,800条 | **32.83% ± 0.33** |
| 4 | UniVTAC | DP Stage2（DP+UViP） | 六任务统一E500 EMA | 每任务env100；600条 | **42.83%（257/600）** |
| 5 | Tabero | DP Stage1 | L1 E150 EMA | 每任务、每条件env50；900条 | **Firm 93.11%（419/450）；Gentle 84.00%（378/450）** |
| 6 | Tabero | DP Stage2（DP+UViP） | Firm E150 / Gentle E200 EMA | 每任务、每条件env50；900条 | **Firm 91.11%（410/450）；Gentle 74.44%（335/450）** |
| 7 | UniVTAC | FTP-1+UViP | 逐任务4k/5k/10k EMA组合 | 每任务env100；600条；同环境seed列表复评 | **65.33%（392/600）** |
| 8 | Tabero | VTLA+UViP | Firm step10000 / Gentle step20000；无EMA | 每任务、每条件env50；900条 | **Firm 92.44%（416/450）；Gentle 75.11%（338/450）** |

### 统计口径

- **envN** 是每任务、每条件的有效rollout条数，并行环境数单独说明。Tabero的Firm/Gentle分别统计；Avg均为对应任务集合等权平均。
- **mean ± SD** 仅用于三评测seed结果；SD为样本标准差（ddof=1，单位百分点），Avg先在每个seed内对任务等权平均，再跨seed统计。单套env100/env50不补写跨seed SD。
- ManiFeel Stage2是六候选在同一env100上逐任务选出的组合，属于**选型集成绩**。UniVTAC DP Stage2和FTP-1+UViP主结果各包含每任务10个已用于选型的环境seed，均不称为完全独立验证。
- Tabero沿用既定Stage1 E150主结果；额外E100及旧三seed环境结果归档。以下保留模型原生推理、成功与早停协议，正常策略失败均计入。

## 2. ManiFeel：DP Stage1 / Stage2

Stage1固定L1 E50 EMA，三评测seeds为100001、100002、100003。Stage2采用已确认的逐任务EMA组合，环境seed与策略seed均为100001；每任务100条，100并行环境，完整输入、500控制步、官方 `test/mean_score`，保留normalizer及各自训练匹配的语言embedding。Stage2初始物理状态和初始传感器输入与同seed Stage1逐位核对。

| 任务 | Stage1（三seed mean ± SD） | Stage1（seed100001） | Stage2 checkpoint | Stage2（seed100001） |
| --- | --- | --- | --- | --- |
| peg_insertion | 28.33% ± 4.73 | 30/100 | E50 EMA | 32/100 |
| usb_insertion | 19.33% ± 6.11 | 18/100 | E20 EMA | 21/100 |
| power_plug_insertion | 29.00% ± 5.57 | 28/100 | E20 EMA | 26/100 |
| gear_assembly | 25.67% ± 3.79 | 24/100 | E20 EMA | 31/100 |
| nut_bolt_assembly | 20.33% ± 2.08 | 21/100 | E400 EMA | 46/100 |
| bulb_installation | 19.67% ± 5.13 | 21/100 | E400 EMA | 55/100 |
| peg_reorientation | 59.33% ± 3.06 | 60/100 | E50 EMA | 59/100 |
| object_search | 95.00% ± 3.00 | 95/100 | E200 EMA | 98/100 |
| ball_sorting | 79.00% ± 1.73 | 80/100 | E400 EMA | 94/100 |
| **Avg / Total** | **41.74% ± 1.34** | **41.89%（377/900）** | **逐任务组合** | **51.33%（462/900）** |

**2026-11-12指标审计补充：** `ball_sorting`按原生成功判据计分，该判据为带旋转偏置关键点的竖直距离超过阈值，没有验证完整分类落位。保留本表官方分数，但不能把94/100解释成94次真实排序完成；也不能仅凭该限制判定所有成功无物理意义。[源码与逐帧复算证据](trajectory_review_agent.md)。

相对同seed Stage1为 **+9.44pp**。六候选为E20/E50/E100/E200/E400/E600，共5,400条选型rollout；主结果组合对应900条，不能将它解释为统一checkpoint或独立验证。并列取较早checkpoint。统一E400、其他seed和env10的结果见归档。

来源：[Stage1原始逐批结果](/data/wangzihao/outputs/paper_dp_rollout_20261104/runs/ManiFeel/full) · [Stage1同seed对照](/data/wangzihao/outputs/manifeel_uvip_e400_seed100001_env100_20261107/REPORT.md) · [Stage2组合、权重及逐任务原始结果清单](/data/wangzihao/outputs/manifeel_uvip_ckpt_selection_seed100001_env100_20261107/selected_checkpoints_env100.json) · [六候选报告](/data/wangzihao/outputs/manifeel_uvip_ckpt_selection_seed100001_env100_20261107/REPORT.md)。

## 3. UniVTAC：DP Stage1 / Stage2、FTP-1+UViP

### 逐任务结果

| 任务 | DP Stage1 E300 EMA（三seed） | DP Stage2 E500 EMA | 原始FTP-1（基线） | FTP-1+UViP | FTP-1+UViP EMA |
| --- | --- | --- | --- | --- | --- |
| insert_hole | 7.67% ± 3.21 | 16/100 | 53/100 | 53/100 | 4k |
| insert_tube | 56.67% ± 4.16 | 94/100 | 78/100 | 83/100 | 10k |
| lift_bottle | 41.67% ± 4.73 | 41/100 | 96/100 | 94/100 | 5k |
| lift_can | 3.67% ± 2.52 | 19/100 | 71/100 | 64/100 | 5k |
| pull_out_key | 68.67% ± 6.11 | 71/100 | 49/100 | 51/100 | 10k |
| put_bottle_in_shelf | 18.67% ± 0.58 | 16/100 | 46/100 | 47/100 | 5k |
| **Avg / Total** | **32.83% ± 0.33** | **42.83%（257/600）** | **65.50%（393/600）** | **65.33%（392/600）** | **逐任务组合** |

### DP评测口径

Stage1使用历史三组评测100001/100002/100003，每任务每组100条，共1,800条；原生入口逐条运行，每组分10批，每批10条，批间环境seed区间不重叠，策略采样RNG独立设种子。

Stage2六任务统一E500 EMA，保留原seed1000000–1000009的60条，新增seed1000010–1000099的540条，已完成 **600/600**。原生demo入口、六传感器输入、H16、每次执行8步、100步去噪、模型初始化seed0，不额外覆盖diffusion seed。与Stage1的环境seed、进程分批及策略RNG不同；**+10.00pp**为描述性均值差，不是同seed配对增益。

| 任务 | 原env10（选型） | 新增env90 | 合并env100 |
| --- | --- | --- | --- |
| insert_hole | 3/10 | 13/90 | 16/100 |
| insert_tube | 9/10 | 85/90 | 94/100 |
| lift_bottle | 6/10 | 35/90 | 41/100 |
| lift_can | 2/10 | 17/90 | 19/100 |
| pull_out_key | 8/10 | 63/90 | 71/100 |
| put_bottle_in_shelf | 2/10 | 14/90 | 16/100 |
| **Avg / Total** | **50.00%（30/60）** | **42.04%（227/540）** | **42.83%（257/600）** |

来源：[Stage1逐批结果](/data/wangzihao/outputs/paper_dp_rollout_20261104/runs/UniVTAC/full) · [Stage1复算数据](/data/wangzihao/outputs/univtac_dp_uvip_e500_env100_20261109/dp_baseline.json) · [Stage2完成报告](/data/wangzihao/outputs/univtac_dp_uvip_e500_env100_20261109/REPORT.md) · [Stage2逐任务CSV](/data/wangzihao/outputs/univtac_dp_uvip_e500_env100_20261109/summary.csv) · [Stage2协议](/data/wangzihao/outputs/univtac_dp_uvip_e500_env100_20261109/protocol.json)。

### FTP-1基线与FTP-1+UViP评测口径

原始FTP-1使用六任务各自发布的step19999；UViP使用表中固定EMA组合。两组均已完成600/600，统一环境seed1000000–1000099，每seed一条，每任务单worker连续100条。主结果较本机基线 **−0.17pp**（少1次成功）。

统一官方源码89fa681、Isaac Sim4.5/Lab2.1.1、contact.yml、RGB及逐任务相机、mix动作、H32、10步去噪、前20步时间聚合K=0.01，保留原生成功/早停和本机headless兼容修复。lift_bottle最多500控制步，其余五任务300步。相同seed列表不保证跨模型/GPU逐帧物理状态或策略噪声完全一致。前10个seed参与过checkpoint选型；旧独立环境seed验证（65.50%，1000010–1000109）单独归档，当前主表使用本轮同seed复评65.33%。

来源：[原始FTP-1完成报告](/data/wangzihao/outputs/ftp1_teacher_official_env100_20261107/REPORT.md) · [FTP-1协议与权重](/data/wangzihao/outputs/ftp1_teacher_official_env100_20261107/protocol.json) · [FTP-1+UViP完成报告](/data/wangzihao/outputs/ftp1_uvip_paired_env100_20261107/REPORT.md) · [UViP协议与权重](/data/wangzihao/outputs/ftp1_uvip_paired_env100_20261107/protocol.json) · [逐seed配对计数](/data/wangzihao/outputs/ftp1_uvip_paired_env100_20261107/paired_comparison.json)。

## 4. Tabero：DP Stage1 / Stage2、VTLA+UViP

### 逐任务结果（每任务、每条件env50）

| 模型 | 条件 | 0 | 1 | 2 | 3 | 5 | 6 | 7 | 8 | 9 | Avg / Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DP Stage1 E150 EMA | Firm | 49/50 | 46/50 | 49/50 | 39/50 | 43/50 | 47/50 | 47/50 | 50/50 | 49/50 | **93.11%（419/450）** |
| DP Stage1 E150 EMA | Gentle | 48/50 | 45/50 | 46/50 | 11/50 | 46/50 | 44/50 | 47/50 | 43/50 | 48/50 | **84.00%（378/450）** |
| DP Stage2 E150 EMA | Firm | 50/50 | 43/50 | 49/50 | 39/50 | 36/50 | 50/50 | 47/50 | 48/50 | 48/50 | **91.11%（410/450）** |
| DP Stage2 E200 EMA | Gentle | 47/50 | 41/50 | 45/50 | 8/50 | 36/50 | 41/50 | 49/50 | 22/50 | 46/50 | **74.44%（335/450）** |
| VTLA+UViP step10000 | Firm | 47/50 | 48/50 | 49/50 | 43/50 | 41/50 | 42/50 | 49/50 | 49/50 | 48/50 | **92.44%（416/450）** |
| VTLA+UViP step20000 | Gentle | 45/50 | 46/50 | 34/50 | 11/50 | 37/50 | 32/50 | 43/50 | 42/50 | 48/50 | **75.11%（338/450）** |

DP Stage2相对同协议Stage1：Firm **−2.00pp**，Gentle **−9.56pp**。VTLA基线采用作者minicase_k09官方复现值（Field+FS）：Firm **91.1%**、Gentle **35.8%**；VTLA+UViP分别为 **+1.34pp / +39.31pp**。作者值是外部发表复现结果，非本机同初态配对基线；本轮没有新增原始VTLA本机env50复测。

### 评测口径

三组主实验各900条。统一Isaac Sim5.1/Lab2.3、minicase_k09、k=0.9、接触阈值1.0、300控制步、连续8步成功。固定env seed=11、policy seed=0、prompt seed=0；每任务/条件使用HDF5初态0–49各一次，**不是50组seed**。

DP采用10并行环境×5批，H16/执行8步/DDPM100，策略随机流跨批连续；Stage2逐组核对Stage1初态、seed及指令。VTLA采用H50/执行10步，策略流从seed0初始化后持续推进。Stage2与VTLA+UViP均按Firm/Gentle分别使用已选checkpoint，不能解释为两个条件共用一个checkpoint。逐步动作、预测/实测力、接触/夹爪状态及有效步mask均保留。

### 力指标（N）

| 模型 | 条件 | SR | AG pred / meas | MG pred / meas | AA pred / meas | MA pred / meas |
| --- | --- | --- | --- | --- | --- | --- |
| DP Stage1 E150 EMA | Firm | 93.11% | 32.55 / 20.88 | 67.72 / 43.09 | 1.79 / 2.55 | 6.67 / 9.95 |
| DP Stage1 E150 EMA | Gentle | 84.00% | 12.20 / 9.63 | 28.82 / 23.62 | 0.73 / 1.06 | 2.62 / 6.08 |
| DP Stage2 E150 EMA | Firm | 91.11% | 32.44 / 21.57 | 67.91 / 44.02 | 1.95 / 2.46 | 6.69 / 9.26 |
| DP Stage2 E200 EMA | Gentle | 74.44% | 15.90 / 12.21 | 41.19 / 30.51 | 0.99 / 1.33 | 3.82 / 7.71 |
| 作者VTLA（基线） | Firm | 91.1% | 33.77 / 20.76 | — | — | — |
| 作者VTLA（基线） | Gentle | 35.8% | 6.58 / 4.49 | — | — | — |
| VTLA+UViP step10000 | Firm | 92.44% | 33.81 / 23.73 | 69.89 / 47.18 | 2.15 / 1.96 | 7.16 / 8.36 |
| VTLA+UViP step20000 | Gentle | 75.11% | 11.27 / 8.29 | 29.94 / 24.43 | 1.07 / 1.07 | 4.44 / 8.80 |

AG为平均握力，MG为最高5%握力的均值；AA为平均施加力，MA为最高5%施加力的均值；pred/meas分别为预测/实测。本机结果沿用原生old_eval=False口径，在成功轨迹内统计后对九任务等权平均；AG采用sum-normal、全帧均值，实测握力保留控制器滤波。MG/AA/MA保留原生预测/实测各自取样定义。

作者基线力值按已有来源记录引用，其聚合与本机是否完全一致尚未独立验证；未提供的MG/AA/MA记为“—”。Gentle的VTLA+UViP成功率和握力均高于作者基线，不能据此宣称同等力度下提升。

来源：[DP Stage1/Stage2完成报告及力指标](/data/wangzihao/outputs/tabero_dp_main_env50_seed11_20261107/REPORT.md) · [DP执行清单](/data/wangzihao/outputs/tabero_dp_main_env50_seed11_20261107/launch_manifest.json) · [VTLA+UViP完成报告](/data/wangzihao/outputs/tabero_vtla_uvip_firm10k_gentle20k_env50_seed11_20261107/REPORT.md) · [VTLA+UViP协议](/data/wangzihao/outputs/tabero_vtla_uvip_firm10k_gentle20k_env50_seed11_20261107/protocol.json) · [作者基线摘录及力指标比较数据](/data/wangzihao/outputs/tabero_vtla_uvip_firm10k_gentle20k_env50_seed11_20261107/comparison_with_author_vtla.json)。
