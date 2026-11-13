# UViP 全部结果总览

快照时间：**2026-11-13 13:25:33 UTC**。本文集中整理本轮三benchmark主实验、全部已完成ManiFeel训练消融/学习曲线、两轮机制实验、失效诊断及解释边界。运行中的结果以本文快照为准；新成绩不会自动改写这份快照。

**当前状态：** 8组主实验已完成；训练消融完成 **175/306组、17500条有效轨迹**，34个checkpoint全部下载校验。两轮ManiFeel机制研究、Tabero/FTP定点归因已完成。D E400预检和F E400电源插头是加载阶段OOM，没有有效成绩；恢复状态`draining`。恢复期间实时队列出现`source_not_verified`只是临时停止新派发以等待现有worker结束，**不表示源码散列核对失败**。

先看第1–3节判断核心贡献；第4节是原8组主结果及完整协议；后续是机制/失败分析和所有epoch逐任务明细。ManiFeel同协议任务数据CSV共369行（306消融作业含未完成项＋54个Full任务结果＋9个Stage1任务结果），每行保留状态和原始文件来源：[CSV](/data/wangzihao/outputs/results_overview_20261113/manifeel_all_task_results.csv)、[JSON](/data/wangzihao/outputs/results_overview_20261113/manifeel_all_task_results.json)。

**最重要的口径：**51.33%是同一评测集上逐任务选epoch的组合；当前训练消融应与统一E400的46.67%比较。env100不是100次训练；所有B–F目前只有一个训练seed。本文没有把不同benchmark、种子、成功判据混成一个总成功率。


## 1. ManiFeel：统一checkpoint的核心训练消融

| 模型 | 定义 | E200 | E400 |
| --- | --- | --- | --- |
| Stage1 | L1 E50固定Teacher | 377/900（41.89%，参考） | 377/900（41.89%，参考） |
| Full | utility＋FiLM＋utility-query | 402/900（44.67%） | 420/900（46.67%） |
| B | 无utility；context FiLM/query保留 | 394/900（43.78%） | 400/900（44.44%） |
| C | 无FiLM；utility-query保留 | 414/900（46.00%） | 421/900（46.78%） |
| D | 无utility-query；utility FiLM保留 | 未齐（0/9） | 未齐（0/9） |
| E | 无utility、无FiLM；context attention保留 | 398/900（44.22%） | 402/900（44.67%） |
| F | Full结构，task内打乱utility监督 | 未齐（5/9） | 未齐（8/9） |

Stage1列是同一E50参考，不是Stage1分别续训到E200/E400的结果。E仍包含新attention融合、新actor训练，不等同Stage1续训。

E400 F只在完成的同8任务上：Full400/800=50.00%，F337/800=42.125%，差+7.875pp；缺电源插头，不给九任务平均。八个任务均Full更高。F早期epoch并不一致劣于Full，不能只看晚期好看的差距。打乱信息有害也不单独证明正确utility优于不用utility。

E400固定任务内配对bootstrap95%区间：Full−B **+2.22pp [-0.67,+5.11]**；Full−C **−0.11pp [-3.11,+2.89]**；Full−E **+2.00pp [-1.22,+5.11]**；Full−Stage1 **+4.78pp [1.22,+8.33]**。这些区间不含训练seed/任务抽样/选型不确定性；不显著不等于等效。[复算依据](/data/wangzihao/outputs/manifeel_ablation_20261112/evidence_audit.json)。


## 2. ManiFeel：全部epoch平均成绩

| epoch | Full | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| 20 | 340/900（37.78%） | 331/900（36.78%） | 341/900（37.89%） | 未齐（0/9） | 322/900（35.78%） | 346/900（38.44%） |
| 50 | 364/900（40.44%） | 376/900（41.78%） | 391/900（43.44%） | 未齐（0/9） | 376/900（41.78%） | 375/900（41.67%） |
| 100 | 386/900（42.89%） | 377/900（41.89%） | 380/900（42.22%） | 未齐（0/9） | 403/900（44.78%） | 393/900（43.67%） |
| 200 | 402/900（44.67%） | 394/900（43.78%） | 414/900（46.00%） | 未齐（0/9） | 398/900（44.22%） | 未齐（5/9） |
| 300 | 未纳入/未上传 | 未齐（0/9） | 未齐（0/9） | 未齐（0/9） | 未齐（0/9） | 未齐（0/9） |
| 400 | 420/900（46.67%） | 400/900（44.44%） | 421/900（46.78%） | 未齐（0/9） | 402/900（44.67%） | 未齐（8/9） |
| 500 | 未纳入/未上传 | 未齐（0/9） | 未纳入/未上传 | 未齐（0/9） | 未齐（0/9） | 未齐（0/9） |
| 600 | 403/900（44.78%） | 未纳入/未上传 | 未纳入/未上传 | 未纳入/未上传 | 未纳入/未上传 | 未纳入/未上传 |

每格只有九任务齐全才给平均。Full E300/E500未在该同协议选型中评测；C E500在当前上传revision缺失；B–F E600未纳入本批。B/E跳过utility-only第1epoch，protocol clock仍计入该阶段，动作更新预算需按原契约解释。


## 3. ManiFeel：E400逐任务对照

| 任务 | Stage1 E50 | Full E400 | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- | --- |
| peg_insertion | 30/100 | 19/100 | 19/100 | 20/100 | 运行失败/待恢复 | 20/100 | 14/100 |
| usb_insertion | 18/100 | 12/100 | 4/100 | 10/100 | 前置失败阻塞 | 12/100 | 8/100 |
| power_plug_insertion | 28/100 | 20/100 | 21/100 | 25/100 | 前置失败阻塞 | 21/100 | 运行失败/待恢复 |
| gear_assembly | 24/100 | 20/100 | 23/100 | 22/100 | 前置失败阻塞 | 21/100 | 16/100 |
| nut_bolt_assembly | 21/100 | 46/100 | 51/100 | 43/100 | 前置失败阻塞 | 53/100 | 33/100 |
| bulb_installation | 21/100 | 55/100 | 50/100 | 61/100 | 前置失败阻塞 | 39/100 | 38/100 |
| peg_reorientation | 60/100 | 56/100 | 53/100 | 57/100 | 前置失败阻塞 | 55/100 | 46/100 |
| object_search | 95/100 | 98/100 | 96/100 | 97/100 | 前置失败阻塞 | 96/100 | 95/100 |
| ball_sorting | 80/100 | 94/100 | 83/100 | 86/100 | 前置失败阻塞 | 85/100 | 87/100 |

Full比Stage1：螺母+25、灯泡+34、球原生指标+14，共+73；其余任务合计−30，净+43。B的螺母51高于Full46，C的灯泡61高于Full55，因此大幅任务收益不能笼统归给utility/FiLM。主表保留官方ball指标，但它不验证完整真实排序，见第8节。


## 4. 三benchmark的8组主实验、逐任务与力指标

以下保留主报告的正式结果/协议，不用后续开发诊断替换。

### 1. 八组主结果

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

#### 统计口径

- **envN** 是每任务、每条件的有效rollout条数，并行环境数单独说明。Tabero的Firm/Gentle分别统计；Avg均为对应任务集合等权平均。
- **mean ± SD** 仅用于三评测seed结果；SD为样本标准差（ddof=1，单位百分点），Avg先在每个seed内对任务等权平均，再跨seed统计。单套env100/env50不补写跨seed SD。
- ManiFeel Stage2是六候选在同一env100上逐任务选出的组合，属于**选型集成绩**。UniVTAC DP Stage2和FTP-1+UViP主结果各包含每任务10个已用于选型的环境seed，均不称为完全独立验证。
- Tabero沿用既定Stage1 E150主结果；额外E100及旧三seed环境结果归档。以下保留模型原生推理、成功与早停协议，正常策略失败均计入。

### 2. ManiFeel：DP Stage1 / Stage2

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

### 3. UniVTAC：DP Stage1 / Stage2、FTP-1+UViP

#### 逐任务结果

| 任务 | DP Stage1 E300 EMA（三seed） | DP Stage2 E500 EMA | 原始FTP-1（基线） | FTP-1+UViP | FTP-1+UViP EMA |
| --- | --- | --- | --- | --- | --- |
| insert_hole | 7.67% ± 3.21 | 16/100 | 53/100 | 53/100 | 4k |
| insert_tube | 56.67% ± 4.16 | 94/100 | 78/100 | 83/100 | 10k |
| lift_bottle | 41.67% ± 4.73 | 41/100 | 96/100 | 94/100 | 5k |
| lift_can | 3.67% ± 2.52 | 19/100 | 71/100 | 64/100 | 5k |
| pull_out_key | 68.67% ± 6.11 | 71/100 | 49/100 | 51/100 | 10k |
| put_bottle_in_shelf | 18.67% ± 0.58 | 16/100 | 46/100 | 47/100 | 5k |
| **Avg / Total** | **32.83% ± 0.33** | **42.83%（257/600）** | **65.50%（393/600）** | **65.33%（392/600）** | **逐任务组合** |

#### DP评测口径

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

#### FTP-1基线与FTP-1+UViP评测口径

原始FTP-1使用六任务各自发布的step19999；UViP使用表中固定EMA组合。两组均已完成600/600，统一环境seed1000000–1000099，每seed一条，每任务单worker连续100条。主结果较本机基线 **−0.17pp**（少1次成功）。

统一官方源码89fa681、Isaac Sim4.5/Lab2.1.1、contact.yml、RGB及逐任务相机、mix动作、H32、10步去噪、前20步时间聚合K=0.01，保留原生成功/早停和本机headless兼容修复。lift_bottle最多500控制步，其余五任务300步。相同seed列表不保证跨模型/GPU逐帧物理状态或策略噪声完全一致。前10个seed参与过checkpoint选型；旧独立环境seed验证（65.50%，1000010–1000109）单独归档，当前主表使用本轮同seed复评65.33%。

来源：[原始FTP-1完成报告](/data/wangzihao/outputs/ftp1_teacher_official_env100_20261107/REPORT.md) · [FTP-1协议与权重](/data/wangzihao/outputs/ftp1_teacher_official_env100_20261107/protocol.json) · [FTP-1+UViP完成报告](/data/wangzihao/outputs/ftp1_uvip_paired_env100_20261107/REPORT.md) · [UViP协议与权重](/data/wangzihao/outputs/ftp1_uvip_paired_env100_20261107/protocol.json) · [逐seed配对计数](/data/wangzihao/outputs/ftp1_uvip_paired_env100_20261107/paired_comparison.json)。

### 4. Tabero：DP Stage1 / Stage2、VTLA+UViP

#### 逐任务结果（每任务、每条件env50）

| 模型 | 条件 | 0 | 1 | 2 | 3 | 5 | 6 | 7 | 8 | 9 | Avg / Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DP Stage1 E150 EMA | Firm | 49/50 | 46/50 | 49/50 | 39/50 | 43/50 | 47/50 | 47/50 | 50/50 | 49/50 | **93.11%（419/450）** |
| DP Stage1 E150 EMA | Gentle | 48/50 | 45/50 | 46/50 | 11/50 | 46/50 | 44/50 | 47/50 | 43/50 | 48/50 | **84.00%（378/450）** |
| DP Stage2 E150 EMA | Firm | 50/50 | 43/50 | 49/50 | 39/50 | 36/50 | 50/50 | 47/50 | 48/50 | 48/50 | **91.11%（410/450）** |
| DP Stage2 E200 EMA | Gentle | 47/50 | 41/50 | 45/50 | 8/50 | 36/50 | 41/50 | 49/50 | 22/50 | 46/50 | **74.44%（335/450）** |
| VTLA+UViP step10000 | Firm | 47/50 | 48/50 | 49/50 | 43/50 | 41/50 | 42/50 | 49/50 | 49/50 | 48/50 | **92.44%（416/450）** |
| VTLA+UViP step20000 | Gentle | 45/50 | 46/50 | 34/50 | 11/50 | 37/50 | 32/50 | 43/50 | 42/50 | 48/50 | **75.11%（338/450）** |

DP Stage2相对同协议Stage1：Firm **−2.00pp**，Gentle **−9.56pp**。VTLA基线采用作者minicase_k09官方复现值（Field+FS）：Firm **91.1%**、Gentle **35.8%**；VTLA+UViP分别为 **+1.34pp / +39.31pp**。作者值是外部发表复现结果，非本机同初态配对基线；本轮没有新增原始VTLA本机env50复测。

#### 评测口径

三组主实验各900条。统一Isaac Sim5.1/Lab2.3、minicase_k09、k=0.9、接触阈值1.0、300控制步、连续8步成功。固定env seed=11、policy seed=0、prompt seed=0；每任务/条件使用HDF5初态0–49各一次，**不是50组seed**。

DP采用10并行环境×5批，H16/执行8步/DDPM100，策略随机流跨批连续；Stage2逐组核对Stage1初态、seed及指令。VTLA采用H50/执行10步，策略流从seed0初始化后持续推进。Stage2与VTLA+UViP均按Firm/Gentle分别使用已选checkpoint，不能解释为两个条件共用一个checkpoint。逐步动作、预测/实测力、接触/夹爪状态及有效步mask均保留。

#### 力指标（N）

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


## 5. ManiFeel推理干预：两轮已完成

第一轮75组/750条，其中30条独立校准、720条评测；三个任务各3个seed×env10。保持同一训练checkpoint，只改推理路径，**不是重新训练消融**。

| 模式 | nut_bolt_assembly | peg_reorientation | peg_insertion | 三任务Avg |
| --- | --- | --- | --- | --- |
| full | 18/30（完成） | 13/30（完成） | 3/30（完成） | 37.78% |
| utility_mean | 12/30（完成） | 11/30（完成） | 3/30（完成） | 28.89% |
| film_mean | 4/30（完成） | 6/30（完成） | 0/30（完成） | 11.11% |
| film_off | 1/30（完成） | 7/30（完成） | 1/30（完成） | 10.00% |
| film_scale025 | 2/30（完成） | 11/30（完成） | 0/30（完成） | 14.44% |
| film_scale050 | 4/30（完成） | 11/30（完成） | 2/30（完成） | 18.89% |
| utility_film_mean | 15/30（完成） | 13/30（完成） | 3/30（完成） | 34.44% |
| utility_query_mean | 16/30（完成） | 11/30（完成） | 4/30（完成） | 34.44% |


这证明训练好的Full使用这些路径，不证明去掉该模块重新训练就会更差；不能用film_off的10%推翻C重新训练的46.78%。三任务env10与九任务env100也不能直接比较。

第二轮30项已完成：9捕获、9重放、12区域干预。捕获90条复用既有seed，不算新独立评测；区域干预120条。螺母近/远区按关键点距离定义，非经验证的接触阶段：

| 螺母装配策略 | 已完成条数 | 成功数 | 触发episode | 干预决策 / 成功前决策 |
| --- | --- | --- | --- | --- |
| full | 30/30 | 18 | 0 | 0 / 1741 |
| utility_mean_near | 30/30 | 19 | 21 | 846 / 1743 |
| utility_mean_far | 30/30 | 12 | 30 | 1046 / 1773 |
| film_mean_near | 30/30 | 17 | 21 | 886 / 1783 |
| film_mean_far | 30/30 | 4 | 30 | 1618 / 1857 |


固定同观测/噪声重放显示utility经FiLM/query会改变动作，full-repeat为0差异；只证明模型敏感性，不证明物理改善。attention是模态权重而非空间attention，更不能直接当传感器贡献率。

[第一轮所有配对统计与图](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/REPORT.md) · [第二轮结果](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/REPORT.md) · [全部同状态动作敏感度表](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/replay_summary/REPORT.md)。


## 6. Tabero/FTP定点机制与候选修复

**最强的物理证据：**Tabero原task8的23条Teacher成功/Student失败，在动作块边界同时出现预测squeeze下降、开度指令增大和持续接触丢失；task5为10/13。新捕获5个相应失败案例均先抬起后掉落。冻结控制状态的代数反事实显示，仅换预测力可额外张开约21–27mm单指目标；它不是实际瞬间关节位移。

下面低力/保持实验里的数值是**预测squeeze**，不是主表实测AG。保持旧观测/噪声与内部路径的局部干预不代表真实可实现物理状态，也不是新成功率。

### 观测与噪声交叉

值为首步预测squeeze（N）；不是实测握力。

| 索引／步骤 | 旧观测旧噪声 | 旧观测新噪声 | 新观测旧噪声 | 新观测新噪声 | 新观测保持旧utility |
| --- | --- | --- | --- | --- | --- |
| 5: 72→80 | 58.53 | 69.84 | 20.78 | 19.34 | 18.82 |
| 0: 104→112 | 46.77 | 39.31 | 17.80 | 17.94 | 17.96 |
| 7: 104→112 | 65.08 | 65.15 | 18.77 | 19.00 | 19.05 |
| 8: 104→112 | 60.08 | 59.38 | 27.12 | 22.00 | 20.72 |
| 3: 112→120 | 53.86 | 53.29 | 22.23 | 22.16 | 21.22 |

### 失误时刻的路径／输入替换

| 索引 | full | film_coeff_hold | all_context_hold | previous_front | previous_wrist | previous_markers | previous_state |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 19.34 | 18.37 | 18.72 | 19.44 | 61.17 | 66.53 | 18.18 |
| 0 | 17.94 | 19.81 | 59.34 | 17.99 | 18.05 | 17.93 | 27.86 |
| 7 | 19.00 | 19.22 | 65.24 | 18.79 | 19.17 | 19.00 | 63.83 |
| 8 | 22.00 | 19.75 | 58.35 | 39.90 | 28.08 | 22.01 | 57.50 |
| 3 | 22.16 | 31.34 | 59.96 | 20.72 | 20.79 | 22.28 | 56.31 |

混合旧/新传感器或保持内部状态是局部推理干预，不是可实现的真实物理观测。

### 控制器保护的闭环诊断

full与no_extra_open固定同模型、seed、HDF5前10初态；后者仅限制力反馈把单指目标张开到policy d_pred以外。所有模型和控制器参数不变。相机渲染仍可能不同，属于小样本诊断。

| 任务 | full成功 | 保护成功 | full成功AG meas(N) | 保护成功AG meas(N) | 共同成功数 | 共同成功AG full→保护(N) |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 3/10 | 4/10 | 31.102 | 27.133 | 1 | 30.891→32.939 |
| 5 | 9/10 | 9/10 | 18.602 | 20.220 | 8 | 17.707→17.681 |

共同成功子集仍有选择偏差；新增加的成功不等于同等握力改善。成功率提升而力增大时，不能作为Gentle的最终方案。

### FTP固定seed几何捕获

原生RGB协议；新诊断固定策略RNG13，与历史正式结果的RNG不同。两类失败seed预先固定，不按结果替换。

| seed | 模型 | 几何成功曾成立 | 终点z(m) | 终点竖直对齐 | 步数 |
| --- | --- | --- | --- | --- | --- |
| 1000006 | teacher | False | 0.06683 | 0.99833 | 300 |
| 1000006 | student | False | 0.08795 | 0.87288 | 300 |
| 1000012 | teacher | True | 0.00513 | 0.99951 | 254 |
| 1000012 | student | True | 0.00677 | 0.99457 | 231 |

FTP固定新RNG13没有复现历史Teacher成功/Student失败：1000006两者失败，1000012两者成功。不得换seed追求想要的案例；不能将全部lift_can下降归到UVIP滑移。

两项控制保护未证明稳健改善，暂不据此修改正式控制器。完整物理轨迹、失败的历史数值重放及后续受控重放均保留：[归因报告](failure_attribution_and_fixes.md)。


## 7. Seed敏感性与历史选型

这些结果保留原协议，不拼每任务最高seed：

| 配置 | 覆盖 | 结果 | 说明 |
| --- | --- | --- | --- |
| Full E400 env/policy=100001/100001 | 9任务×100 | 420/900=46.67% | 本次消融Full对照 |
| Full E400 env/policy=100000/42 | 9任务×100 | 388/900=43.11% | 两类随机源均不同 |
| Full E400 env/policy=100002/100002 | 仅Peg/Gear/Nut各100 | 9/100、24/100、54/100 | 探索子集，不报9任务平均 |
| Full E400原env10 | 9任务×10 | 53.33% | 改变batch大小会改变初态/噪声分配；不可当同一前10条 |
| 本机旧VTLA env10→UViP前10初态 | 9任务×10/条件 | Firm80→81/90；Gentle27→68/90 | RNG协议不同且用于选型，非完整env50 matched baseline |

[Full同协议全部epoch逐任务](/data/wangzihao/outputs/manifeel_uvip_ckpt_selection_seed100001_env100_20261107/REPORT.md) · [另一完整seed组合](/data/wangzihao/outputs/manifeel_uvip_e400_envseed100000_policy42_env100_20261107/REPORT.md) · [三个任务新seed](/data/wangzihao/outputs/manifeel_uvip_e400_seed100002_subset_env100_20261107/REPORT.md) · [旧VTLA逐任务配对](/data/wangzihao/outputs/uvip_failure_audit_20261111/vtla_previous_env10_diagnostic.json)。


## 8. 已定位的问题、论文边界及缺少的对照

- **整体Stage2收益有记录，utility/FiLM贡献尚未隔离。**E在E400达到402/900、E100达到403/900；无FiLM C在E200/E400不低于Full。不能把43条Stage1→Full净增全归核心模块。
- **“Stage1没有训收敛”仍是待检验解释，不是结论。**E还改变了融合与actor重训。原Stage1保持架构、匹配动作训练预算的续训对照，在本机尚无新评测结果；这是区分预算与结构贡献的重要缺口。
- **ManiFeel轨迹：**四任务四模型共1600条/80万帧原生success精确复算。USB Full与B/C的成功初态分别无交集，不能简单称修复同类失败；螺母/灯泡成功集中250步之后，Full首次成功中位423.5/430步。旧失败部分终态物体远离工具，不足以直接认定接触滑脱。
- **ball原生指标限制：**单关键点局部偏置z=−0.5m，随姿态旋转；success是与base关键点竖直差绝对值>0.1m，不含完整分类落位条件。原官方成绩保持，但不能称94%真实排序完成。现有记录缺动态球中心/姿态，尚不能分解平移与旋转贡献。
- **Soft/Gentle：**Tabero DP成功率下降且成功轨迹AG/MG提高；VTLA+UViP相对作者引用值成功率和力都更高，不能宣称同力度提升。成功与力联合分布已复算，不把提前失败的低力当gentleness。
- **优化/接口：**DP Stage2未继承完整Teacher actor；utility双detach但全局梯度裁剪仍耦合两路进入AdamW的梯度。耦合实际影响未定量。FTP/VTLA无新增utility-query，不能直接外推ManiFeel C结论；FTP训练/部署颜色/视图协议差异、VTLA force/padding损失分量需继续核对。
- **新改版不是现有结果。**已给H200窗口C_teacher_residual实现/训练prompt，但本窗口没有查询H200，也没有该版本评测成绩。不把R系列提案列入成功率表。当前建议已收敛为单个C底座的Teacher保留改版；先前R0/R1/Rshuffle仅为讨论备选，不是已授权并已启动的三组实验。

[轨迹审计](trajectory_review_agent.md) · [架构审计](architecture_review_agent.md) · [跨benchmark审计](cross_benchmark_review_agent.md) · [任务得失图](/data/wangzihao/outputs/uvip_architecture_review_20261112/task_tradeoffs.png) · [成功与力联合曲线](/data/wangzihao/outputs/uvip_attribution_20261112/gentleness_joint_outcomes.png)。


## 9. 所有训练消融逐任务明细（含未完成状态）

共306项；每个完成格均来自原evaluation/rollout_metrics逐项校验。缺失/失败不计零成功。

### E20

| 任务 | Full | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| peg_insertion | 31/100 | 31/100 | 32/100 | 前置失败阻塞 | 27/100 | 31/100 |
| usb_insertion | 21/100 | 19/100 | 15/100 | 前置失败阻塞 | 13/100 | 21/100 |
| power_plug_insertion | 26/100 | 26/100 | 32/100 | 前置失败阻塞 | 23/100 | 29/100 |
| gear_assembly | 31/100 | 28/100 | 29/100 | 前置失败阻塞 | 28/100 | 27/100 |
| nut_bolt_assembly | 10/100 | 9/100 | 9/100 | 前置失败阻塞 | 11/100 | 10/100 |
| bulb_installation | 9/100 | 11/100 | 8/100 | 前置失败阻塞 | 11/100 | 9/100 |
| peg_reorientation | 44/100 | 43/100 | 49/100 | 前置失败阻塞 | 48/100 | 50/100 |
| object_search | 88/100 | 90/100 | 91/100 | 前置失败阻塞 | 91/100 | 89/100 |
| ball_sorting | 80/100 | 74/100 | 76/100 | 前置失败阻塞 | 70/100 | 80/100 |

### E50

| 任务 | Full | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| peg_insertion | 32/100 | 27/100 | 33/100 | 前置失败阻塞 | 38/100 | 33/100 |
| usb_insertion | 19/100 | 19/100 | 16/100 | 前置失败阻塞 | 21/100 | 11/100 |
| power_plug_insertion | 17/100 | 22/100 | 38/100 | 前置失败阻塞 | 34/100 | 25/100 |
| gear_assembly | 23/100 | 29/100 | 23/100 | 前置失败阻塞 | 28/100 | 29/100 |
| nut_bolt_assembly | 24/100 | 22/100 | 26/100 | 前置失败阻塞 | 20/100 | 23/100 |
| bulb_installation | 14/100 | 25/100 | 21/100 | 前置失败阻塞 | 15/100 | 24/100 |
| peg_reorientation | 59/100 | 53/100 | 58/100 | 前置失败阻塞 | 50/100 | 54/100 |
| object_search | 92/100 | 95/100 | 96/100 | 前置失败阻塞 | 94/100 | 90/100 |
| ball_sorting | 84/100 | 84/100 | 80/100 | 前置失败阻塞 | 76/100 | 86/100 |

### E100

| 任务 | Full | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| peg_insertion | 25/100 | 29/100 | 26/100 | 前置失败阻塞 | 29/100 | 26/100 |
| usb_insertion | 17/100 | 20/100 | 13/100 | 前置失败阻塞 | 18/100 | 18/100 |
| power_plug_insertion | 26/100 | 20/100 | 35/100 | 前置失败阻塞 | 28/100 | 25/100 |
| gear_assembly | 26/100 | 20/100 | 18/100 | 前置失败阻塞 | 22/100 | 26/100 |
| nut_bolt_assembly | 26/100 | 29/100 | 29/100 | 前置失败阻塞 | 32/100 | 34/100 |
| bulb_installation | 32/100 | 36/100 | 34/100 | 前置失败阻塞 | 37/100 | 26/100 |
| peg_reorientation | 53/100 | 54/100 | 56/100 | 前置失败阻塞 | 60/100 | 57/100 |
| object_search | 94/100 | 92/100 | 94/100 | 前置失败阻塞 | 94/100 | 93/100 |
| ball_sorting | 87/100 | 77/100 | 75/100 | 前置失败阻塞 | 83/100 | 88/100 |

### E200

| 任务 | Full | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| peg_insertion | 22/100 | 19/100 | 21/100 | 前置失败阻塞 | 23/100 | 18/100 |
| usb_insertion | 18/100 | 11/100 | 18/100 | 前置失败阻塞 | 13/100 | 14/100 |
| power_plug_insertion | 24/100 | 22/100 | 30/100 | 前置失败阻塞 | 22/100 | 23/100 |
| gear_assembly | 18/100 | 27/100 | 21/100 | 前置失败阻塞 | 16/100 | 18/100 |
| nut_bolt_assembly | 41/100 | 39/100 | 38/100 | 前置失败阻塞 | 39/100 | 36/100 |
| bulb_installation | 40/100 | 45/100 | 46/100 | 前置失败阻塞 | 46/100 | 运行中 |
| peg_reorientation | 53/100 | 55/100 | 58/100 | 前置失败阻塞 | 58/100 | 待评 |
| object_search | 98/100 | 94/100 | 94/100 | 前置失败阻塞 | 93/100 | 待评 |
| ball_sorting | 88/100 | 82/100 | 88/100 | 前置失败阻塞 | 88/100 | 待评 |

### E300

| 任务 | Full | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| peg_insertion | 未纳入/未上传 | 待评 | 待评 | 前置失败阻塞 | 待评 | 待评 |
| usb_insertion | 未纳入/未上传 | 待评 | 待评 | 前置失败阻塞 | 待评 | 待评 |
| power_plug_insertion | 未纳入/未上传 | 待评 | 待评 | 前置失败阻塞 | 待评 | 待评 |
| gear_assembly | 未纳入/未上传 | 待评 | 待评 | 前置失败阻塞 | 待评 | 待评 |
| nut_bolt_assembly | 未纳入/未上传 | 待评 | 待评 | 前置失败阻塞 | 待评 | 待评 |
| bulb_installation | 未纳入/未上传 | 待评 | 待评 | 前置失败阻塞 | 待评 | 待评 |
| peg_reorientation | 未纳入/未上传 | 待评 | 待评 | 前置失败阻塞 | 待评 | 待评 |
| object_search | 未纳入/未上传 | 待评 | 待评 | 前置失败阻塞 | 待评 | 待评 |
| ball_sorting | 未纳入/未上传 | 待评 | 待评 | 前置失败阻塞 | 待评 | 待评 |

### E400

| 任务 | Full | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| peg_insertion | 19/100 | 19/100 | 20/100 | 运行失败/待恢复 | 20/100 | 14/100 |
| usb_insertion | 12/100 | 4/100 | 10/100 | 前置失败阻塞 | 12/100 | 8/100 |
| power_plug_insertion | 20/100 | 21/100 | 25/100 | 前置失败阻塞 | 21/100 | 运行失败/待恢复 |
| gear_assembly | 20/100 | 23/100 | 22/100 | 前置失败阻塞 | 21/100 | 16/100 |
| nut_bolt_assembly | 46/100 | 51/100 | 43/100 | 前置失败阻塞 | 53/100 | 33/100 |
| bulb_installation | 55/100 | 50/100 | 61/100 | 前置失败阻塞 | 39/100 | 38/100 |
| peg_reorientation | 56/100 | 53/100 | 57/100 | 前置失败阻塞 | 55/100 | 46/100 |
| object_search | 98/100 | 96/100 | 97/100 | 前置失败阻塞 | 96/100 | 95/100 |
| ball_sorting | 94/100 | 83/100 | 86/100 | 前置失败阻塞 | 85/100 | 87/100 |

### E500

| 任务 | Full | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| peg_insertion | 未纳入/未上传 | 待评 | 未纳入/未上传 | 前置失败阻塞 | 待评 | 待评 |
| usb_insertion | 未纳入/未上传 | 待评 | 未纳入/未上传 | 前置失败阻塞 | 待评 | 待评 |
| power_plug_insertion | 未纳入/未上传 | 待评 | 未纳入/未上传 | 前置失败阻塞 | 待评 | 待评 |
| gear_assembly | 未纳入/未上传 | 待评 | 未纳入/未上传 | 前置失败阻塞 | 待评 | 待评 |
| nut_bolt_assembly | 未纳入/未上传 | 待评 | 未纳入/未上传 | 前置失败阻塞 | 待评 | 待评 |
| bulb_installation | 未纳入/未上传 | 待评 | 未纳入/未上传 | 前置失败阻塞 | 待评 | 待评 |
| peg_reorientation | 未纳入/未上传 | 待评 | 未纳入/未上传 | 前置失败阻塞 | 待评 | 待评 |
| object_search | 未纳入/未上传 | 待评 | 未纳入/未上传 | 前置失败阻塞 | 待评 | 待评 |
| ball_sorting | 未纳入/未上传 | 待评 | 未纳入/未上传 | 前置失败阻塞 | 待评 | 待评 |


## 10. 完整来源与运行入口

- 主实验与正式协议：[Rollout_results_summary.md](Rollout_results_summary.md)。
- 当前消融实时进度：[REPORT.md](/data/wangzihao/outputs/manifeel_ablation_20261112/REPORT.md)；逐条作业与原始路径：[jobs.json](/data/wangzihao/outputs/manifeel_ablation_20261112/jobs.json)。
- 结果解读更新：[ablation.md](ablation.md)、[analysis.md](analysis.md)。
- 错误与修复证据：[failure_attribution_and_fixes.md](failure_attribution_and_fixes.md)。
- 更早的checkpoint探索、不同协议及旧实验完整归档：[Rollout_results.md](Rollout_results.md)。它们保留原有结果，不混入本轮正式对照。

本总览不把捕获复评、同状态重放、校准集和正式评测相加成“独立样本总数”。所有正在运行或未完成项均明确标注；随着后续完成，实时报告会先更新，这份快照可重新生成。
