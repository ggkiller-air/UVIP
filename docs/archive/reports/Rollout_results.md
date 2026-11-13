# Rollout 结果与历史归档

更新日期：2026-11-09。本文件作为完整流水与杂项归档；当前采用的8组主实验及统计口径请见 [Rollout_results_summary.md](Rollout_results_summary.md)。

原有记录完整保留；本次另将旧summary全文归档，保留其中选型明细、额外checkpoint、旧环境/旧seed、探索复测和诊断记录。历史段落中的“运行中”“待完成”仅表示当时快照，不代表当前状态。

本次核实的完成结果：

| 实验 | 当前状态与结果 | 原始报告 |
| --- | --- | --- |
| UniVTAC DP Stage2 E500 EMA | 600/600；257/600 = 42.83%；原env10 30/60 + 新env90 227/540 | [完成报告](/data/wangzihao/outputs/univtac_dp_uvip_e500_env100_20261109/REPORT.md) |
| 原始FTP-1同seed env100基线 | 600/600；393/600 = 65.50% | [完成报告](/data/wangzihao/outputs/ftp1_teacher_official_env100_20261107/REPORT.md) |
| FTP-1+UViP同seed env100 | 600/600；392/600 = 65.33%；旧独立seed验证65.50%仍保留 | [完成报告](/data/wangzihao/outputs/ftp1_uvip_paired_env100_20261107/REPORT.md) |

旧summary归档位于文件末尾的“2026-11-09整理前summary完整快照”。该快照中ManiFeel官方DP、env10选型、统一E400/其他seed、UniVTAC早期验证/队列、Tabero E100/旧三seed/env10及其他历史记录均供回溯；当前主结果以新summary为准。

---

# Rollout 结果

每个任务合并两个种子，各 10 条。Avg 为所有任务成功率的等权平均。
任务跑满 20 条后才参与该行 Avg。该行所有任务均完成时才显示 Avg。

## Tabero

已完成 108/108 组。

| Checkpoint | 力度 | 0 | 1 | 2 | 3 | 5 | 6 | 7 | 8 | 9 | Avg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E200 | Firm | 100% | 95% | 90% | 70% | 85% | 100% | 100% | 100% | 100% | **93.33%** |
| E200 | Gentle | 95% | 90% | 95% | 5% | 80% | 95% | 100% | 95% | 100% | **83.89%** |
| E150 | Firm | 100% | 95% | 95% | 70% | 80% | 95% | 100% | 100% | 100% | **92.78%** |
| E150 | Gentle | 95% | 100% | 85% | 20% | 70% | 100% | 95% | 95% | 95% | **83.89%** |
| E100 | Firm | 100% | 95% | 95% | 65% | 60% | 90% | 100% | 100% | 100% | **89.44%** |
| E100 | Gentle | 100% | 100% | 85% | 0% | 70% | 85% | 100% | 75% | 95% | **78.89%** |

## UniVTAC

已完成，已完成 60/60 组。原生评测入口逐条运行。

| Checkpoint | insert_hole | insert_tube | lift_bottle | lift_can | pull_out_key | put_bottle_in_shelf | Avg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E100 | 15% | 0% | 30% | 5% | 40% | 10% | **16.67%** |
| E200 | 5% | 45% | 25% | 0% | 50% | 10% | **22.50%** |
| E300 | 10% | 75% | 25% | 5% | 90% | 5% | **35.00%** |
| E400 | 10% | 40% | 50% | 0% | 55% | 5% | **26.67%** |
| E500 | 5% | 55% | 45% | 5% | 55% | 10% | **29.17%** |

[Tabero 原始数据](/data/wangzihao/outputs/tabero_l1_rollout_20261103/summary.csv) · [UniVTAC 队列日志](/data/wangzihao/outputs/univtac_l1_rollout_20261103/queue.log)

# 论文实验结果

状态为已完成。已完成 747/747 批。

使用 evaluation seeds **100001、100002、100003**。每任务、每条件、每个 seed 评估 **100 条**。先计算每个 seed 的 SR，再汇报三个 SR 的 mean ± 样本 std（ddof=1，std 单位为百分点）。Avg 先在每个 seed 内对任务等权平均，再跨三个 seed 计算 mean ± std。

## ManiFeel

- 权重为 [L1 E50 EMA](../../../code/AdaViP/checkpoints/language_conditioning_t2_batch64_seed42_20261028/l1/checkpoints/epoch50.ckpt)，完整输入，训练无输入 dropout、无 Future 辅助目标。历史九任务 env10 为 **44.44%（40/90）**，env50 为 **45.56%（205/450）**。同一路径已用于 env50 复评，并记录为选定 teacher。[选型记录](../../reference/AdaViP/manifeel_stage2_encoder_ablation_eval_20261030.md#当前-stage1-teacher-选择2026-10-31)
- 沿用官方 test/mean_score、保存的 normalizer 和语言 embedding、500 控制步上限。每 seed 运行 100 个并行环境，环境 RNG 和独立策略 RNG 均使用该 seed。共 2,700 条。

| Checkpoint | peg_insertion | usb_insertion | power_plug_insertion | gear_assembly | nut_bolt_assembly | bulb_installation | peg_reorientation | object_search | ball_sorting | Avg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 E50 EMA | 28.33% ± 4.73 | 19.33% ± 6.11 | 29.00% ± 5.57 | 25.67% ± 3.79 | 20.33% ± 2.08 | 19.67% ± 5.13 | 59.33% ± 3.06 | 95.00% ± 3.00 | 79.00% ± 1.73 | 41.74% ± 1.34 |

## Tabero

- 权重为 [L1 E150 EMA](checkpoints/Tabero/stage1/checkpoints/epoch0150.ckpt)，与此前 env10、两个种子的实际 rollout 路径一致。历史 Firm **92.78%（167/180）**、Gentle **83.89%（151/180）**。本轮按你指定的 E150 复评。[原始结果](/data/wangzihao/outputs/tabero_l1_rollout_20261103/summary.csv)
- 沿用 9 个任务、Firm/Gentle 和原生混合力位控制，最多 300 控制步。每任务原始 HDF5 有 50 个带初始状态的 episode。每个 seed 将这 50 个初态各跑两遍，两遍使用由该 seed 派生的不同策略随机流，以 10 个并行环境分成 10 批。Firm 和 Gentle 使用相同初态顺序及 seed 设置。每条件共 2,700 条，两种条件共 5,400 条。

| Checkpoint | 力度 | 0 | 1 | 2 | 3 | 5 | 6 | 7 | 8 | 9 | Avg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 E150 EMA | Firm | 100.00% ± 0.00 | 88.00% ± 4.00 | 99.33% ± 0.58 | 78.33% ± 1.53 | 87.00% ± 1.00 | 95.33% ± 1.53 | 93.67% ± 0.58 | 100.00% ± 0.00 | 97.33% ± 0.58 | 93.22% ± 0.19 |
| L1 E150 EMA | Gentle | 97.33% ± 1.15 | 87.33% ± 0.58 | 93.00% ± 1.00 | 21.67% ± 2.89 | 93.67% ± 2.08 | 93.67% ± 2.52 | 95.00% ± 1.73 | 87.00% ± 3.61 | 94.67% ± 3.06 | 84.81% ± 0.39 |

## UniVTAC

- 权重为 [L1 E300 EMA](checkpoints/UniVTAC/stage1/checkpoints/epoch0300.ckpt)。沿用选型评测的六个任务、完整输入和原生成功判定。
- 每任务每个 seed 运行 100 条，共 1,800 条。原生入口逐条运行，每个 seed 划成 10 批，每批 10 条。各批使用不重叠的环境种子区间，策略采样 RNG 独立设种子。

| Checkpoint | insert_hole | insert_tube | lift_bottle | lift_can | pull_out_key | put_bottle_in_shelf | Avg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L1 E300 EMA | 7.67% ± 3.21 | 56.67% ± 4.16 | 41.67% ± 4.73 | 3.67% ± 2.52 | 68.67% ± 6.11 | 18.67% ± 0.58 | 32.83% ± 0.33 |

三个 benchmark 合计 **9,900 条 rollout**。以上表格仅记录正式三种子结果，小环境选型成绩单独保留。

[论文评测队列日志](/data/wangzihao/outputs/paper_dp_rollout_20261104/queue.log) · [逐批结果](/data/wangzihao/outputs/paper_dp_rollout_20261104/runs)

# FTP-1 + UVIP Stage 2（env10）

使用对应任务原始 FTP-1 Teacher step19999 + Stage 2 step20000 EMA。直连下载、不走代理、不做哈希验证。每任务10条有效 rollout，环境种子1000000–1000009，策略种子=环境种子+1000000。

按 Stage 2 训练输入使用 head+wrist、双触觉 BGR、原始归一化与任务指令；保留原生 H32、10步 Flow Matching、mix动作和时间聚合。原生初始化异常不计入有效条数。放瓶入架的十个不重叠种子分配到空闲 GPU；其余任务各自顺序执行。

| Checkpoint | insert_hole | insert_tube | lift_bottle | lift_can | pull_out_key | put_bottle_in_shelf | Avg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FTP-1 + UVIP 20k EMA | 0/10 (0%) | 9/10 (90%) | 10/10 (100%) | 6/10 (60%) | 4/10 (40%) | 3/10 (30%) | **53.33% (32/60)** |

[完整报告](/data/wangzihao/outputs/ftp1_uvip_stage2_env10_20261105/REPORT.md) · [逐任务数据](/data/wangzihao/outputs/ftp1_uvip_stage2_env10_20261105/summary.csv) · [视频索引](/data/wangzihao/outputs/ftp1_uvip_stage2_env10_20261105/videos.json)

<!-- FTP1_ENV10_QUEUE_START -->
# FTP-1 Teacher / Stage 2 全 checkpoint 对照（env10）

新增 rollout 已完成 **240/240**；Stage2 权重就绪 **18/18**。20k 的60条已完成结果直接复用。

顺序：Teacher → 5k → 10k → 15k。每任务固定种子1000000–1000009，各10条；策略种子=环境种子+1000000。使用同样的 head+wrist、双触觉BGR、原始归一化/指令、H32和原生时间聚合。Teacher只加载原始step19999；Stage2加载对应Teacher+EMA。下载直连、不走代理、不做哈希验证。初始化异常单独记录并重试同一种子。

| 模型 | insert_hole | insert_tube | lift_bottle | lift_can | pull_out_key | put_bottle_in_shelf | Avg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 原始 FTP-1 Teacher | 0/10 (0%) | 10/10 (100%) | 10/10 (100%) | 5/10 (50%) | 1/10 (10%) | 0/10 (0%) | **43.33%** |
| Stage2 5k EMA | 0/10 (0%) | 9/10 (90%) | 10/10 (100%) | 1/10 (10%) | 4/10 (40%) | 2/10 (20%) | **43.33%** |
| Stage2 10k EMA | 0/10 (0%) | 10/10 (100%) | 10/10 (100%) | 4/10 (40%) | 2/10 (20%) | 2/10 (20%) | **46.67%** |
| Stage2 15k EMA | 0/10 (0%) | 9/10 (90%) | 10/10 (100%) | 4/10 (40%) | 2/10 (20%) | 3/10 (30%) | **46.67%** |
| Stage2 20k EMA | 0/10 (0%) | 9/10 (90%) | 10/10 (100%) | 6/10 (60%) | 4/10 (40%) | 3/10 (30%) | **53.33%** |

更新时间：2026-11-05T12:36:27Z。

[队列日志](/data/wangzihao/outputs/ftp1_all_checkpoints_env10_20261105/queue.log) · [下载状态](/data/wangzihao/outputs/ftp1_all_checkpoints_env10_20261105/download_status.json) · [逐任务结果](/data/wangzihao/outputs/ftp1_all_checkpoints_env10_20261105/results) · [CSV](/data/wangzihao/outputs/ftp1_all_checkpoints_env10_20261105/summary.csv)


<!-- FTP1_PAPER_COMPARISON_20261105 -->
# FTP-1 Teacher 与论文及官方评测代码对照（2026-11-05）

当前 43.33% 是原始 Teacher 权重在 **Stage2 全输入评测口径（所有任务 head+wrist、BGR）** 下的结果，不能标作已复现 FTP-1 论文的官方协议。权重未附加 UVIP/新 LoRA，但推理输入和环境并非与官方评测全量一致。此前“源码一致”仅验证了 `envs/insert_hole.py`，不代表整个环境一致。

论文数值来自 [FTP-1 Table 1](https://arxiv.org/html/2606.13102v1#S3.T1)；社区数值来自发布权重使用者在 [官方 Issue #1](https://github.com/michaelyuancb/ftp1-policy/issues/1) 的自报复现，不是作者复测或受控同条件比较。

| 任务 | 论文 FTP-1 | 社区发布权重复现 | 本地 Teacher env10 | 本地－论文 |
| --- | ---: | ---: | ---: | ---: |
| lift_bottle | 97% | 84.9% | 100% (10/10) | +3 pp |
| pull_out_key | 48% | 47.2% | 10% (1/10) | -38 pp |
| lift_can | 65% | 84.9% | 50% (5/10) | -15 pp |
| put_bottle_in_shelf | 47% | 24.5% | 0% (0/10) | -47 pp |
| insert_hole | 64% | 35.9% | 0% (0/10) | -64 pp |
| insert_tube | 79% | 73.6% | 100% (10/10) | +21 pp |
| 六任务平均 | 66.67% | 58.5%（原帖所列） | 43.33% | −23.33 pp |
| 排除两个 lift 任务的平均 | 59.5% | — | 27.5% | −32 pp |

已核实的实现差异：

1. **相机选择**：[官方 task_settings.json](https://github.com/michaelyuancb/ftp1-policy/blob/main/UniVTAC/policy/task_settings.json) 对 insert_hole、pull_out_key、put_bottle_in_shelf、lift_bottle 使用 head-only，仅 insert_tube/lift_can 使用 head+wrist。本地 Teacher adapter 将 `_use_wrist_camera` 强制设为 True。前三个严重下降的任务均在相机输入发生变化的集合中；这是待消融验证的相关性，尚不能确认因果。
2. **颜色顺序**：[官方 eval_ftp1.py](https://github.com/michaelyuancb/ftp1-policy/blob/main/UniVTAC/scripts/eval_ftp1.py) 实际只做 uint8 转换和 resize，没有 RGB→BGR；本地 adapter 在 infer 前对相机和双触觉做 `[..., ::-1]`。官方文件头仍写 BGR，其注释与实现不一致；[数据转换代码](https://github.com/michaelyuancb/ftp1-policy/blob/main/data_processing/parse_data_module/parse_data_univtac.py) 也同时存在 BGR→RGB 和随后通道反转。故不能凭注释断定发布 checkpoint 的正确通道约定，应以官方可执行链路做对照，并将颜色与相机因素分别消融。
3. **整个仿真环境不相同**：[官方 BaseTask](https://github.com/michaelyuancb/ftp1-policy/blob/main/UniVTAC/envs/_base_task.py) 默认相机 640×360、显式 quality/FXAA；本地 480×270、未显式设置同样的 RenderCfg。[官方触觉配置](https://github.com/michaelyuancb/ftp1-policy/blob/main/UniVTAC/envs/sensors/tactile.py) 默认 GelSightMini 400×300，本地 320×240；官方 Sensor.setup 有显式 marker `init_vertices()` 调用，本地该位置没有。底层 TacEx 是否在其他路径做等效初始化仍未核实，不能直接认定本地缺失初始化。以上为当前公开仓库与本地差异，不保证当前 main 就是论文出数时的精确版本。
4. **异常容忍度不同**：官方 BaseTask 对部分 reset 阶段允许 `8×120=960s`，本地相应阶段为120s；这可解释额外的初始化超时，但无法解释已经完成的10条策略 rollout 全失败。
5. **样本数量不同**：[官方启动脚本](https://github.com/michaelyuancb/ftp1-policy/blob/main/UniVTAC/scripts/shell/eval_ftp1_batch.sh) 默认100条；本地依用户要求每任务10条。论文正文未在已查位置明示仿真试验条数，不将脚本默认值当作论文实际条数的证明。env10 有较大采样波动，但不能据此跳过部署差异检查。

目前对齐的部分：对应任务 Teacher step19999、任务固定指令、120D 的关节/夹爪槽位、mix 动作定义、32步预测、从chunk[1]执行、前20步时间聚合及 K=0.01；insert_hole 任务本身的成功/早停条件与公开版本一致。demo/contact 的有效控制参数及观测字段相同；render_frequency/episode_num 的 YAML 差异不被当前两套评测入口用于覆盖运行配置，不能单凭文件名判断主要原因。

[官方 Issue #6](https://github.com/michaelyuancb/ftp1-policy/issues/6) 中作者承认社区复现存在差异，并提到硬件和机器设置相关的仿真随机性。这是作者解释，尚未验证为本机根因。社区 insert_hole 仍为35.9%，我们为0/10，仍需排查。

建议的验证顺序：先完成已排队的原生脚本专家诊断；随后用原样官方输入的 Teacher 检查 insert_hole 和放瓶入架，再分别消融相机、颜色和渲染/触觉设置。保留当前全输入对照结果，不将新口径结果混入既有 Teacher/Stage2 表，不修改成功或早停阈值。本次已完成线上代码/论文对照，尚未执行官方协议 Teacher 新一轮 rollout。

[下载的官方源码与逐文件差异](/data/wangzihao/outputs/ftp1_all_checkpoints_env10_20261105/paper_comparison) · [结构化对比](/data/wangzihao/outputs/ftp1_all_checkpoints_env10_20261105/paper_comparison/comparison.json) · [公开仓库版本](/data/wangzihao/outputs/ftp1_all_checkpoints_env10_20261105/paper_comparison/revision.json)


`insert_hole` 原生 scripted expert 独立诊断完成：2/2 有效条成功；预定 2 个 seed，进程退出码 0。此诊断不计入 Teacher/Stage2 成功率。
[专家诊断结果](/data/wangzihao/outputs/ftp1_all_checkpoints_env10_20261105/insert_hole_diagnosis/expert_results.json) · [诊断状态](/data/wangzihao/outputs/ftp1_all_checkpoints_env10_20261105/insert_hole_diagnosis/expert_status.json)

<!-- FTP1_OFFICIAL_ENV10_START -->
# FTP-1 Teacher：官方发布设置复评（env10）

完成 **60/60**。六任务环境种子1000000–1000009；此表独立于上方 Stage2 全输入对照。

固定官方仓库版本 `89fa681d6c014cce28300946b7526db808e0b1c1`。使用原生 eval_ftp1、contact.yml、逐任务相机选择和 RGB 直通；原始 step19999 Teacher、auto→mix、H32、前20步时间聚合、K=0.01、10步去噪。使用发布的 UniVTAC 与 TacEx Python 源码，官方相机/触觉分辨率、FXAA、marker 初始化与成功/早停条件。
运行适配包含 headless、GPU 分配、线程数、输入/输出校验；为保证本机 headless 下凝胶附件正确建立，启用 PhysX scene query，并在策略执行前检查初始化规划是否成功。沿用本机 IsaacSim/IsaacLab、已编译 UIPC/cuRobo 和已下载外部机器人资产；不能声称硬件与论文机器相同。具体兼容修复与依赖记录见 protocol.json。异常进程通过官方 resume 重跑未完成原 seed，已完成的策略失败保留。

| 任务 | 官方设置 Teacher | 先前全输入 Teacher | 论文 FTP-1 |
| --- | --- | --- | --- |
| insert_hole | 8/10 (80%) | 0/10 | 64% |
| insert_tube | 10/10 (100%) | 10/10 | 79% |
| lift_bottle | 10/10 (100%) | 10/10 | 97% |
| lift_can | 6/10 (60%) | 5/10 | 65% |
| pull_out_key | 4/10 (40%) | 1/10 | 48% |
| put_bottle_in_shelf | 7/10 (70%) | 0/10 | 47% |
| 平均 | **75.00%** | 43.33% | 66.67% |

[论文 Table 1](https://arxiv.org/html/2606.13102v1#S3.T1)
更新时间：2026-11-05T14:32:19Z。
[逐任务结果](/data/wangzihao/outputs/ftp1_teacher_official_env10_20261105/results) · [队列日志](/data/wangzihao/outputs/ftp1_teacher_official_env10_20261105/queue.log) · [协议与兼容记录](/data/wangzihao/outputs/ftp1_teacher_official_env10_20261105/protocol.json) · [状态](/data/wangzihao/outputs/ftp1_teacher_official_env10_20261105/status.json)
<!-- FTP1_OFFICIAL_ENV10_END -->

<!-- FTP1_UVIP_OFFICIAL_ENV10_START -->
# FTP-1 + UVIP：四个 Stage2 checkpoint 官方设置复评（env10）

完成 **240/240**。四个 checkpoint 各六任务、每任务10次；环境种子均为1000000–1000009。

与下表 Teacher 使用相同官方仓库版本 `89fa681d6c014cce28300946b7526db808e0b1c1`、原生 eval_ftp1、contact.yml、RGB 直通和逐任务相机选择。每个 Student 加载对应任务原始 step19999 Teacher + Stage2 EMA；严格恢复296个张量、10,898,824个参数。
动作设置：auto→mix、H32、前20步时间聚合、K=0.01、10步去噪。保留官方成功/早停条件和原生策略随机行为。复用 Teacher 已验证的 headless 场景查询、凝胶附件检查及初始化规划检查。初始化/进程异常按原 seed 重试，已完成的策略失败计入结果。
单相机任务的 UVIP V2 组为空，保持原生语言 token 位置和序列长度；不补腕部相机图。Stage2 原训练使用 BGR/双相机，本次按用户要求统一使用上述官方评测输入。

| 任务 | Teacher（官方设置） | Stage2 5k | Stage2 10k | Stage2 15k | Stage2 20k |
| --- | --- | --- | --- | --- | --- |
| insert_hole | 8/10 (80%) | 7/10 (70%) | 6/10 (60%) | 5/10 (50%) | 5/10 (50%) |
| insert_tube | 10/10 (100%) | 9/10 (90%) | 10/10 (100%) | 9/10 (90%) | 10/10 (100%) |
| lift_bottle | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) | 10/10 (100%) |
| lift_can | 6/10 (60%) | 6/10 (60%) | 5/10 (50%) | 5/10 (50%) | 5/10 (50%) |
| pull_out_key | 4/10 (40%) | 4/10 (40%) | 5/10 (50%) | 3/10 (30%) | 4/10 (40%) |
| put_bottle_in_shelf | 7/10 (70%) | 5/10 (50%) | 3/10 (30%) | 5/10 (50%) | 5/10 (50%) |
| 平均 | **75.00% (45/60)** | **68.33%** | **65.00%** | **61.67%** | **65.00%** |

更新时间：2026-11-05T21:25:26Z。
[逐任务结果](/data/wangzihao/outputs/ftp1_uvip_official_env10_20261105/results) · [队列日志](/data/wangzihao/outputs/ftp1_uvip_official_env10_20261105/queue.log) · [协议](/data/wangzihao/outputs/ftp1_uvip_official_env10_20261105/protocol.json) · [状态](/data/wangzihao/outputs/ftp1_uvip_official_env10_20261105/status.json)
<!-- FTP1_UVIP_OFFICIAL_ENV10_END -->

<!-- TABERO_PUBLISHED_RESULTS_START -->
# Tabero 官方发表结果与复现基线

来源：[作者 Table 3 与复现说明](https://github.com/NathanWu7/Tabero/blob/main/docs/REPRODUCTION.md)。以下均为官方发表值，不是本机测量。F/G 分别表示 Firm/Gentle；SR 为任务成功率，AG 为官方握力指标。

论文协议：Isaac Sim 5.0 / Isaac Lab 2.2；`contact_gripper` 绑定 `panda_.*finger`；`squeeze_ff_k_load_z=0.6`。

| Table 3 模型 | Firm SR | Gentle SR | Firm AG | Gentle AG |
| --- | --- | --- | --- | --- |
| None | 0% | 0% | 0.0 | 0.0 |
| Img | 37% | 1% | 3.0 | 1.1 |
| Field | 40% | 1% | 2.9 | 2.0 |
| Force E | 40% | 1% | 2.5 | 1.8 |
| FS | 82% | 45% | 30.4 | 3.1 |
| Force D+FS | 82% | 31% | 28.5 | 3.3 |
| Force E+FS | 84% | 49% | 30.3 | 3.4 |
| Img+FS | 87% | 48% | 30.6 | 3.6 |
| **Field+FS（本次测试模型）** | **86%** | **52%** | **32.4** | **3.7** |

本次选择官方 `minicase_k09` 协议：Isaac Sim 5.1 / Isaac Lab 2.3；`contact_gripper` 绑定 `gelsight_mini_case_.*`；`squeeze_ff_k_load_z=0.9`，`squeeze_ff_contact_threshold=1.0`。官方该协议每条件9任务、450条；本次为每条件9任务、90条（env10），分开标记样本量。

| 官方 minicase_k09 复现 | Firm SR | Gentle SR | Firm AG pred | Gentle AG pred | Firm AG meas | Gentle AG meas |
| --- | --- | --- | --- | --- | --- | --- |
| Force E+FS enc10 | 78.9% | 31.6% | 29.06 | 3.73 | 20.19 | 1.87 |
| Img+FS | 86.0% | 33.1% | 31.91 | 3.97 | 20.57 | 2.45 |
| **Field+FS** | **91.1%** | **35.8%** | **33.77** | **6.58** | **20.76** | **4.49** |

本次原始模型为 `NathanWu7/pi0_lora_tacfield_tabero` step49999，加载原始 normalizer。任务0、1、2、3、5、6、7、8、9，Firm/Gentle各env10，共180条。独立 Sim 5.1 / Lab 2.3 环境已通过真实闭环校验；运行状态见后续本机复评表。

已有 E100/E150/E200 表属于我们训练的 DP 模型；2026-11-02 原始 VTLA 的两条成功样例属于旧混合协议，均不能替代本次九任务基线。
<!-- TABERO_PUBLISHED_RESULTS_END -->

<!-- TABERO_TEACHER_OFFICIAL_ENV10_START -->
# Tabero-VTLA 原始 Teacher：官方 minicase_k09（env10）

完成 **180/180**；运行状态：并行评测：gently task9 GPU2。原始 Field+FS step49999，九任务 × Firm/Gentle × env10。

固定 Isaac Sim 5.1 / Isaac Lab v2.3.0、minicase 接触绑定、k=0.9、接触阈值1.0。官方双相机RGB、marker历史9帧、force历史8帧、原始normalizer、13D混合力位控制；H50，每次执行10步，上限300步，连续8步成功。使用原生seed=11、prompt_seed=0及同一组前10个HDF5初态。
进程异常自动重试；保留每个初态首条完整有效episode（包含策略失败），不从重试中挑成功。旧 DP 成绩、旧混合协议样例及官方450条/条件结果分别保留。

| 任务 | Firm | Gentle |
| --- | --- | --- |
| 0 | 10/10 (100%) | 8/10 (80%) |
| 1 | 10/10 (100%) | 1/10 (10%) |
| 2 | 10/10 (100%) | 0/10 (0%) |
| 3 | 9/10 (90%) | 0/10 (0%) |
| 5 | 6/10 (60%) | 5/10 (50%) |
| 6 | 6/10 (60%) | 1/10 (10%) |
| 7 | 10/10 (100%) | 8/10 (80%) |
| 8 | 10/10 (100%) | 1/10 (10%) |
| 9 | 9/10 (90%) | 3/10 (30%) |
| 平均（本机，各90条） | **88.89%** | **30.00%** |
| 官方 minicase_k09（各450条） | 91.1% | 35.8% |
| 论文原协议（另列参考） | 86% | 52% |

更新时间：2026-11-06T02:24:51Z。
[协议](/data/wangzihao/outputs/tabero_teacher_official_env10_20261105/protocol.json) · [逐任务记录](/data/wangzihao/outputs/tabero_teacher_official_env10_20261105/results) · [队列日志](/data/wangzihao/outputs/tabero_teacher_official_env10_20261105/queue.log) · [状态](/data/wangzihao/outputs/tabero_teacher_official_env10_20261105/status.json)
<!-- TABERO_TEACHER_OFFICIAL_ENV10_END -->

<!-- FTP1_UVIP_SELECTION_ENV10_START -->
# FTP-1 + UVIP：新增六个 checkpoint 选型（env10）

新增完成 **60/60**。用户已确认该组合，并启动每任务env100；[验证队列](/data/wangzihao/outputs/ftp1_uvip_selected_env100_20261106/REPORT.md)。

沿用上一轮官方设置、EMA、对应任务原始 Teacher19999、RGB/逐任务相机、H32、10步去噪和原生时间聚合。环境种子1000000–1000009，不额外指定策略随机种子。初始化/进程异常保留记录并按原种子恢复，正常策略失败计入成绩。
下载直连、不走代理、不做哈希验证；已检查文件长度及 checkpoint 任务、步数和 EMA 张量结构。实际上传 insert_hole 为4k/6k，因此替代原拟议的2k/4k。
选择规则预先固定：比较本次与之前四个 checkpoint 的 env10 成功数；并列保留之前暂选，若最高分仅由多个新增点并列则取更早步数。100%任务不新增测试。

| 任务 | 新增 ckpt | 成功/有效条数 | 状态 |
| --- | --- | --- | --- |
| put_bottle_in_shelf | 3k | 4/10 | completed |
| insert_hole | 4k | 8/10 | completed |
| pull_out_key | 8k | 3/10 | completed |
| lift_can | 3k | 6/10 | completed |
| insert_hole | 6k | 5/10 | completed |
| pull_out_key | 12k | 3/10 | completed |

## 已确认组合

| 任务 | 原暂选 | 新增结果 | 推荐 EMA | 选型 env10 | 官方设置 Teacher env10 |
| --- | --- | --- | --- | --- | --- |
| insert_hole | 5k=7/10 | 4k=8/10、6k=5/10 | **4k** | **8/10** | 8/10 |
| insert_tube | 10k=10/10 | 未补测 | **10k** | **10/10** | 10/10 |
| lift_bottle | 5k=10/10 | 未补测 | **5k** | **10/10** | 10/10 |
| lift_can | 5k=6/10 | 3k=6/10 | **5k** | **6/10** | 6/10 |
| pull_out_key | 10k=5/10 | 8k=3/10、12k=3/10 | **10k** | **5/10** | 4/10 |
| put_bottle_in_shelf | 5k=5/10 | 3k=4/10 | **5k** | **5/10** | 7/10 |

组合选型成绩 **44/60（73.33%）**；本机同设置 Teacher 45/60（75.00%）。本成绩用于选择 checkpoint，不作为独立大规模验证结果。
本节保留60条补测与选型成绩；用户随后已确认上述组合，env100验证见下方独立记录。

更新时间：2026-11-06T05:44:42Z。
[逐任务结果](/data/wangzihao/outputs/ftp1_uvip_selection_env10_20261106/results) · [协议](/data/wangzihao/outputs/ftp1_uvip_selection_env10_20261106/protocol.json) · [队列日志](/data/wangzihao/outputs/ftp1_uvip_selection_env10_20261106/queue.log)

最终核对：60条有效结果、每组10个唯一环境种子；0次进程重试、0次初始化异常。

[已确认的完整权重组合](/data/wangzihao/outputs/ftp1_uvip_selection_env10_20261106/selected_checkpoints.json) · [核对记录](/data/wangzihao/outputs/ftp1_uvip_selection_env10_20261106/audit.json)
<!-- FTP1_UVIP_SELECTION_ENV10_END -->

<!-- FTP1_UVIP_SELECTED_ENV100_START -->
# FTP-1 + UVIP：确认组合的大规模验证（每任务 env100）

完成 **600/600** 条，**30/30** 批。用户已确认该组合及每任务100条。

使用六任务各自固定的 Stage2 EMA + 对应原始 FTP-1 Teacher19999。沿用官方 RGB、逐任务相机、contact.yml、auto→mix、H32、前20步时间聚合、K=0.01、10步去噪和原生成功/早停条件。复用上一轮验证过的适配器与 headless 场景查询修复。
每任务独立验证环境种子 **1000010–1000109**，与选型 env10 的1000000–1000009不重叠；每20条一批，共5批。每批启动独立原生策略进程，不额外指定策略随机种子。正常策略失败计入结果，初始化或进程异常按同一种子恢复，不替换失败样本。使用空闲GPU自动调度，每GPU一个进程。
本轮只评估获确认的 UVIP 组合；之前的 Teacher 75.00% 是 env10 历史结果。本轮权重已在本地，无新下载、无哈希验证。

| 任务 | 固定 EMA ckpt | 选型 env10（历史） | env100 成功/已完成 | 完成批数 | env100 成功率 |
| --- | --- | --- | --- | --- | --- |
| insert_hole | 4k | 8/10 | 55/100 | 5/5 | **55.00%** |
| insert_tube | 10k | 10/10 | 82/100 | 5/5 | **82.00%** |
| lift_bottle | 5k | 10/10 | 96/100 | 5/5 | **96.00%** |
| lift_can | 5k | 6/10 | 65/100 | 5/5 | **65.00%** |
| pull_out_key | 10k | 5/10 | 53/100 | 5/5 | **53.00%** |
| put_bottle_in_shelf | 5k | 5/10 | 42/100 | 5/5 | **42.00%** |
| 平均 | | 73.33%（44/60） | | | **65.50% (393/600)** |

更新时间：2026-11-06T16:18:45Z。
[权重组合](/data/wangzihao/outputs/ftp1_uvip_selected_env100_20261106/selected_checkpoints.json) · [逐任务结果](/data/wangzihao/outputs/ftp1_uvip_selected_env100_20261106/results) · [CSV](/data/wangzihao/outputs/ftp1_uvip_selected_env100_20261106/summary.csv) · [协议](/data/wangzihao/outputs/ftp1_uvip_selected_env100_20261106/protocol.json) · [队列日志](/data/wangzihao/outputs/ftp1_uvip_selected_env100_20261106/queue.log)
<!-- FTP1_UVIP_SELECTED_ENV100_END -->

<!-- FTP1_UVIP_ENV100_SEED_ANALYSIS_START -->
# FTP-1 + UVIP env100：全量结果与种子波动

六任务各100条全部完成，共 **393/600（65.50%）**。论文报告均值66.67%，本轮低1.17个百分点；当前全量结果不支持72–73%的总体成绩。此处仅比较报告数值，尚不能据此作显著性结论。

| 任务 | EMA ckpt | 全量 env100 | 论文 FTP-1（参考） | 差值（百分点） |
| --- | --- | --- | --- | --- |
| insert_hole | 4k | 55/100（55%） | 64% | -9 |
| insert_tube | 10k | 82/100（82%） | 79% | +3 |
| lift_bottle | 5k | 96/100（96%） | 97% | -1 |
| lift_can | 5k | 65/100（65%） | 65% | +0 |
| pull_out_key | 10k | 53/100（53%） | 48% | +5 |
| put_bottle_in_shelf | 5k | 42/100（42%） | 47% | -5 |
| 平均 | | **65.50%** | **66.67%** | **−1.17** |

以下为运行前划定的5个调度批次，每批六任务各20条，共120条：

| 环境种子区间 | 成功/总数 | 六任务均值 |
| --- | --- | --- |
| 1000010–1000029 | 89/120 | 74.17% |
| 1000030–1000049 | 69/120 | 57.50% |
| 1000050–1000069 | 72/120 | 60.00% |
| 1000070–1000089 | 78/120 | 65.00% |
| 1000090–1000109 | 85/120 | 70.83% |

这些编号是单条环境 episode 的种子；5个批次合起来才是每任务env100，并非5次各env100的独立重复。各批次均值的描述性样本SD为7.04个百分点，不能标成“三个评测seed的SD”。策略采样沿用原生随机行为，没有额外固定策略种子，所以同一环境种子重跑也不保证同一结果。
此前“论文实验结果”表中的“均值 ± 数值”使用三个评测seed成功率的样本标准差 **SD（ddof=1）**，由 `statistics.stdev` 计算；不是标准误SE。若计算三个独立评测seed均值的SE，公式为SD/√3。本轮只有这一套env100，尚无三个独立env100重复的SD。
异常核对：insert_tube 的1000046、1000087、1000094发生初始化规划异常，共5次异常事件；其中1000046、1000094各触发1次进程续跑。原种子均恢复完成，正常策略失败保留，30批全部完成，没有缺失的有效episode。
高分批次可以用于探索性诊断；如果根据成绩事后选择种子，必须标注为筛选子集并同时保留全量65.50%，不能将该子集当作预先固定测试集的无偏成绩。本分析未筛出用于正式报告的高分子集，也未启动新的评测。
下一步建议先对原始Teacher使用相同100个环境种子做配对基线，区分测试初态难度与UVIP增减益；重点排查insert_hole和put_bottle_in_shelf。若调整模型，现有100条应作为开发诊断数据，最终成绩用预先固定、未查看结果的新评测集，并统一报告全部重复。

[全部100个环境种子的六任务结果](/data/wangzihao/outputs/ftp1_uvip_selected_env100_20261106/all_environment_seed_results.csv) · [批次分析数据](/data/wangzihao/outputs/ftp1_uvip_selected_env100_20261106/seed_analysis.json) · [全量结果](/data/wangzihao/outputs/ftp1_uvip_selected_env100_20261106/summary.csv)
[此前SD计算代码](/data/wangzihao/outputs/paper_dp_rollout_20261104/queue.py:126)
<!-- FTP1_UVIP_ENV100_SEED_ANALYSIS_END -->

<!-- UVIP_SELECTION_ENV10_20261106_START -->
# UVIP checkpoint选型：每任务env10

完成 **2880/2880** 条；288/288组。更新时间：2026-11-06 23:36:57 UTC

Tabero DP（含stage1 E150）与VTLA统一Sim5.1/Lab2.3 minicase_k09；保留各自DP/VTLA动作协议。ManiFeel为EMA、500步、官方mean_score。每任务每条件10条，所有正常策略失败计入。

**ManiFeel**

| checkpoint | 条件 | peg_insertion | usb_insertion | power_plug_insertion | gear_assembly | nut_bolt_assembly | bulb_installation | peg_reorientation | object_search | ball_sorting | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| e20 | full | 5/10 | 5/10 | 3/10 | 0/10 | 2/10 | 3/10 | 5/10 | 10/10 | 7/10 | 44.44% |
| e50 | full | 3/10 | 2/10 | 2/10 | 3/10 | 3/10 | 1/10 | 7/10 | 9/10 | 9/10 | 43.33% |
| e100 | full | 4/10 | 4/10 | 2/10 | 1/10 | 3/10 | 4/10 | 5/10 | 9/10 | 9/10 | 45.56% |
| e200 | full | 4/10 | 2/10 | 0/10 | 2/10 | 4/10 | 5/10 | 6/10 | 10/10 | 8/10 | 45.56% |
| e300 | full | 1/10 | 1/10 | 1/10 | 4/10 | 4/10 | 6/10 | 6/10 | 9/10 | 9/10 | 45.56% |
| e400 | full | 3/10 | 1/10 | 2/10 | 4/10 | 6/10 | 6/10 | 6/10 | 10/10 | 10/10 | 53.33% |
| e500 | full | 2/10 | 1/10 | 1/10 | 3/10 | 5/10 | 8/10 | 6/10 | 10/10 | 7/10 | 47.78% |
| e600 | full | 2/10 | 1/10 | 1/10 | 2/10 | 4/10 | 4/10 | 4/10 | 10/10 | 8/10 | 40.00% |

**TaberoDP**

| checkpoint | 条件 | 0 | 1 | 2 | 3 | 5 | 6 | 7 | 8 | 9 | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| s1_e150 | firmly | 10/10 | 10/10 | 10/10 | 7/10 | 9/10 | 10/10 | 10/10 | 10/10 | 10/10 | 95.56% |
| s1_e150 | gently | 9/10 | 9/10 | 10/10 | 2/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 88.89% |
| s2_e20 | firmly | 9/10 | 8/10 | 10/10 | 4/10 | 9/10 | 6/10 | 10/10 | 10/10 | 8/10 | 82.22% |
| s2_e20 | gently | 9/10 | 8/10 | 7/10 | 0/10 | 9/10 | 4/10 | 10/10 | 3/10 | 8/10 | 64.44% |
| s2_e50 | firmly | 10/10 | 9/10 | 10/10 | 6/10 | 9/10 | 7/10 | 10/10 | 10/10 | 8/10 | 87.78% |
| s2_e50 | gently | 9/10 | 7/10 | 8/10 | 0/10 | 9/10 | 5/10 | 10/10 | 1/10 | 10/10 | 65.56% |
| s2_e100 | firmly | 10/10 | 10/10 | 9/10 | 8/10 | 8/10 | 9/10 | 10/10 | 10/10 | 9/10 | 92.22% |
| s2_e100 | gently | 10/10 | 10/10 | 9/10 | 1/10 | 9/10 | 8/10 | 10/10 | 4/10 | 10/10 | 78.89% |
| s2_e150 | firmly | 10/10 | 9/10 | 9/10 | 7/10 | 9/10 | 10/10 | 10/10 | 10/10 | 10/10 | 93.33% |
| s2_e150 | gently | 9/10 | 10/10 | 10/10 | 2/10 | 9/10 | 8/10 | 10/10 | 2/10 | 9/10 | 76.67% |
| s2_e200 | firmly | 10/10 | 10/10 | 8/10 | 7/10 | 8/10 | 10/10 | 10/10 | 10/10 | 10/10 | 92.22% |
| s2_e200 | gently | 9/10 | 9/10 | 9/10 | 3/10 | 9/10 | 9/10 | 10/10 | 4/10 | 10/10 | 80.00% |

**VTLA**

| checkpoint | 条件 | 0 | 1 | 2 | 3 | 5 | 6 | 7 | 8 | 9 | Avg |
|---|---|---|---|---|---|---|---|---|---|---|---|
| step5000 | firmly | 10/10 | 10/10 | 10/10 | 10/10 | 3/10 | 7/10 | 9/10 | 10/10 | 9/10 | 86.67% |
| step5000 | gently | 10/10 | 7/10 | 7/10 | 4/10 | 9/10 | 5/10 | 9/10 | 9/10 | 8/10 | 75.56% |
| step10000 | firmly | 10/10 | 10/10 | 10/10 | 9/10 | 10/10 | 8/10 | 10/10 | 10/10 | 9/10 | 95.56% |
| step10000 | gently | 10/10 | 9/10 | 5/10 | 2/10 | 8/10 | 5/10 | 9/10 | 7/10 | 8/10 | 70.00% |
| step20000 | firmly | 8/10 | 10/10 | 10/10 | 6/10 | 8/10 | 7/10 | 10/10 | 10/10 | 9/10 | 86.67% |
| step20000 | gently | 9/10 | 10/10 | 8/10 | 0/10 | 8/10 | 8/10 | 9/10 | 10/10 | 10/10 | 80.00% |
| step30000 | firmly | 9/10 | 10/10 | 10/10 | 9/10 | 10/10 | 8/10 | 10/10 | 10/10 | 8/10 | 93.33% |
| step30000 | gently | 8/10 | 10/10 | 7/10 | 0/10 | 9/10 | 8/10 | 10/10 | 8/10 | 10/10 | 77.78% |
| step40000 | firmly | 9/10 | 10/10 | 10/10 | 10/10 | 10/10 | 7/10 | 10/10 | 10/10 | 9/10 | 94.44% |
| step40000 | gently | 8/10 | 9/10 | 4/10 | 2/10 | 6/10 | 8/10 | 9/10 | 10/10 | 7/10 | 70.00% |
| step50000 | firmly | 10/10 | 10/10 | 10/10 | 8/10 | 10/10 | 8/10 | 10/10 | 10/10 | 8/10 | 93.33% |
| step50000 | gently | 10/10 | 9/10 | 5/10 | 1/10 | 8/10 | 5/10 | 10/10 | 9/10 | 9/10 | 73.33% |

选型规则：每任务按成功数选；Tabero按Firm+Gentle合计20条选同一checkpoint，同时保留两条件单独成绩；并列取较早epoch/step。所有候选测齐才发布该任务选择。

[CSV](/data/wangzihao/outputs/uvip_selection_env10_20261106/summary.csv) · [状态](/data/wangzihao/outputs/uvip_selection_env10_20261106/status.json) · [选型](/data/wangzihao/outputs/uvip_selection_env10_20261106/selected_checkpoints.json) · [日志](/data/wangzihao/outputs/uvip_selection_env10_20261106/queue.log)
<!-- UVIP_SELECTION_ENV10_20261106_END -->


<!-- FTP1_EVAL_NO_VIDEO_PREFERENCE -->
后续评测默认不保存视频。已准备[无录像入口](/data/wangzihao/outputs/ftp1_eval_no_video_runtime/README.md)，从原子写入的结果JSON恢复成功和正常失败条目；未启动新评测。已完成env100的历史录像和结果保留，避免改写既有实验记录。

<!-- FTP1_UVIP_SEED1000017_ENV50_START -->
# FTP-1 + UVIP：固定评测 seed 1000017，六任务各 env50

完成 **266/300** 条。固定一个评测主seed **1000017**，每任务一个进程连续50条，不拆调度批次。

权重沿用用户确认的任务组合：insert_hole 4k；insert_tube/pull_out_key 10k；其余5k，均为EMA，加载对应原始Teacher19999。沿用官方RGB、逐任务相机、contact.yml、mix、H32、前20步时间聚合、K=0.01、10步去噪和原生成功/早停条件。
主seed确定一份冻结的50条初态及策略种子清单，六任务共用该清单；每条episode使用独立且可恢复的策略噪声生成器。环境reset和GPU调度不消耗策略噪声随机流。关闭视频保存，从结果JSON恢复成功与正常失败条目；初始化异常按原初态重试。未宣称仿真跨硬件逐位确定。
这是查看之前env100后按用户要求追加的探索性验证；1000017在指定范围内预先选定，未按单条成绩排名。本轮只有一个评测seed，不报告三seed的SD。

| 任务 | EMA ckpt | 成功/已完成 | 目标 | 状态 |
| --- | --- | --- | --- | --- |
| insert_hole | 4k | 24/50 | 50 | completed |
| insert_tube | 10k | 39/50 | 50 | completed |
| lift_bottle | 5k | 16/16 | 50 | stopped |
| lift_can | 5k | 30/50 | 50 | completed |
| pull_out_key | 10k | 29/50 | 50 | completed |
| put_bottle_in_shelf | 5k | 20/50 | 50 | completed |

更新时间：2026-11-07T04:36:58Z。
[种子清单](/data/wangzihao/outputs/ftp1_uvip_seed1000017_env50_20261106/seed_manifest.json) · [协议](/data/wangzihao/outputs/ftp1_uvip_seed1000017_env50_20261106/protocol.json) · [结果CSV](/data/wangzihao/outputs/ftp1_uvip_seed1000017_env50_20261106/summary.csv) · [队列日志](/data/wangzihao/outputs/ftp1_uvip_seed1000017_env50_20261106/queue.log)
<!-- FTP1_UVIP_SEED1000017_ENV50_END -->

<!-- MANIFEEL_UVIP_E400_SEED100001_ENV100_START -->
# ManiFeel DP + UViP：E400 EMA，单seed env100

完成 **900/900** 条；9/9任务。

九任务统一E400 EMA；环境seed与独立策略RNG seed均为100001。每任务100个并行环境，500控制步，H16/To2/Ta8/DDPM100，完整输入，不录像。
成功率使用官方test/mean_score。保留normalizer与Stage2训练匹配的语言embedding。逐任务初态和全部初始传感器输入须与Stage1同seed/env100记录逐位一致。
本轮只有一个评测seed，不报告跨seed标准差。Stage1列复用同一seed的历史结果；原三seed mean±SD另存，不混用。

| 任务 | Stage1 E50（同seed） | UViP E400 | 完成/目标 | 状态 |
| --- | --- | --- | --- | --- |
| peg_insertion | 30.00% | 19.00% | 100/100 | completed |
| usb_insertion | 18.00% | 12.00% | 100/100 | completed |
| power_plug_insertion | 28.00% | 20.00% | 100/100 | completed |
| gear_assembly | 24.00% | 20.00% | 100/100 | completed |
| nut_bolt_assembly | 21.00% | 46.00% | 100/100 | completed |
| bulb_installation | 21.00% | 55.00% | 100/100 | completed |
| peg_reorientation | 60.00% | 56.00% | 100/100 | completed |
| object_search | 95.00% | 98.00% | 100/100 | completed |
| ball_sorting | 80.00% | 94.00% | 100/100 | completed |
| Avg | 41.89% | 46.67% | | |

更新时间：2026-11-07T05:46:58Z。
[协议](/data/wangzihao/outputs/manifeel_uvip_e400_seed100001_env100_20261107/protocol.json) · [CSV](/data/wangzihao/outputs/manifeel_uvip_e400_seed100001_env100_20261107/summary.csv) · [逐任务结果](/data/wangzihao/outputs/manifeel_uvip_e400_seed100001_env100_20261107/runs) · [日志](/data/wangzihao/outputs/manifeel_uvip_e400_seed100001_env100_20261107/queue.log)
<!-- MANIFEEL_UVIP_E400_SEED100001_ENV100_END -->

<!-- MANIFEEL_UVIP_E400_SEED100002_SUBSET_ENV100_START -->
# ManiFeel E400：三个任务换seed探索性复测

完成 **300/300** 条；3/3任务。

固定E400 EMA；环境与独立策略seed均为100002；每任务env100、500控制步，完整输入、DDPM100、不录像。
根据seed100001结果与env10的差值，预先固定本轮三个任务：插钉、齿轮、螺母螺栓。新seed结果用于诊断波动；保留所有新旧结果，不用每任务最高seed替换原九任务表。两种随机源同时改变，不能据此单独归因于环境初态或策略采样。
沿用已验证的env100入口；逐任务与Stage1同seed100002的初态及初始传感器输入严格配对。

| 任务 | 原env10参考 | seed100001（env100） | seed100002（env100） | 状态 |
| --- | --- | --- | --- | --- |
| peg_insertion | 30% | 19/100 (19%) | 9/100 (9.00%) | completed |
| gear_assembly | 40% | 20/100 (20%) | 24/100 (24.00%) | completed |
| nut_bolt_assembly | 60% | 46/100 (46%) | 54/100 (54.00%) | completed |

更新时间：2026-11-07T06:03:45Z。
[协议](/data/wangzihao/outputs/manifeel_uvip_e400_seed100002_subset_env100_20261107/protocol.json) · [CSV](/data/wangzihao/outputs/manifeel_uvip_e400_seed100002_subset_env100_20261107/summary.csv) · [原九任务评测](/data/wangzihao/outputs/manifeel_uvip_e400_seed100001_env100_20261107/REPORT.md)
<!-- MANIFEEL_UVIP_E400_SEED100002_SUBSET_ENV100_END -->

<!-- MANIFEEL_UVIP_E400_ENV100000_POLICY42_ENV100_START -->
# ManiFeel E400：复用env10种子，九任务各env100

完成 **900/900** 条；9/9任务。

用户指定九任务统一E400 EMA，复用原env10环境seed100000、独立策略seed42。每任务100个并行环境，500控制步，H16/To2/Ta8/DDPM100，完整输入、保存的normalizer及训练匹配embedding，不录像。
原env10与本轮种子相同，但并行环境数改变可能改变初态/噪声随机数分配，不能称为原10条加90条。保留初始物理状态、传感器哈希和逐步轨迹；原env10、seed100001整轮、seed100002子集分别保留，不拼每任务最高seed。
官方test/mean_score为主指标，九任务完成后才汇总Avg；单个seed组合不报告跨seed SD。

| 任务 | 原env10（100000/42） | env100（100001/100001） | 本轮env100（100000/42） | 完成/目标 | 状态 |
| --- | --- | --- | --- | --- | --- |
| peg_insertion | 30% | 19% | 19.00% | 100/100 | completed |
| usb_insertion | 10% | 12% | 11.00% | 100/100 | completed |
| power_plug_insertion | 20% | 20% | 15.00% | 100/100 | completed |
| gear_assembly | 40% | 20% | 24.00% | 100/100 | completed |
| nut_bolt_assembly | 60% | 46% | 44.00% | 100/100 | completed |
| bulb_installation | 60% | 55% | 45.00% | 100/100 | completed |
| peg_reorientation | 60% | 56% | 44.00% | 100/100 | completed |
| object_search | 100% | 98% | 98.00% | 100/100 | completed |
| ball_sorting | 100% | 94% | 88.00% | 100/100 | completed |
| Avg | 53.33% | 46.67% | 43.11% | | |

更新时间：2026-11-07T06:59:22Z。
[协议](/data/wangzihao/outputs/manifeel_uvip_e400_envseed100000_policy42_env100_20261107/protocol.json) · [CSV](/data/wangzihao/outputs/manifeel_uvip_e400_envseed100000_policy42_env100_20261107/summary.csv) · [逐任务结果](/data/wangzihao/outputs/manifeel_uvip_e400_envseed100000_policy42_env100_20261107/runs) · [日志](/data/wangzihao/outputs/manifeel_uvip_e400_envseed100000_policy42_env100_20261107/queue.log)
<!-- MANIFEEL_UVIP_E400_ENV100000_POLICY42_ENV100_END -->

<!-- MANIFEEL_UVIP_CKPT_SELECTION_SEED100001_ENV100_START -->
# ManiFeel checkpoint selection: env100, seed100001/100001

完成 **4500/4500** 条；45/45任务批次。

新增E20/E50/E100/E200/E600 EMA；每个checkpoint九任务各100个并行环境。环境seed和策略seed均100001。
保留完整输入、训练匹配embedding、normalizer、H16/To2/Ta8/DDPM100、500控制步和官方test/mean_score。初态/初始传感器逐位配对Stage1。
E400复用已经完成的同协议900条，不计入新增4500条。当前用于checkpoint选型，选出最高值不等于独立测试结果；不拼最高seed。
按checkpoint顺序排队，最多4张空闲GPU并行；有效结果保留，仅不完整运行允许同配置重试。

| Task | Stage1 E50 | E20 | E50 | E100 | E200 | E400 (reused) | E600 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| peg_insertion | 30% | 31% | 32% | 25% | 22% | 19% | 18% |
| usb_insertion | 18% | 21% | 19% | 17% | 18% | 12% | 9% |
| power_plug_insertion | 28% | 26% | 17% | 26% | 24% | 20% | 20% |
| gear_assembly | 24% | 31% | 23% | 26% | 18% | 20% | 20% |
| nut_bolt_assembly | 21% | 10% | 24% | 26% | 41% | 46% | 42% |
| bulb_installation | 21% | 9% | 14% | 32% | 40% | 55% | 54% |
| peg_reorientation | 60% | 44% | 59% | 53% | 53% | 56% | 49% |
| object_search | 95% | 88% | 92% | 94% | 98% | 98% | 98% |
| ball_sorting | 80% | 80% | 84% | 87% | 88% | 94% | 93% |
| Avg | 41.89% | 37.78% | 40.44% | 42.89% | 44.67% | 46.67% | 44.78% |

完整选型集最佳统一checkpoint：E400，Avg 46.67%。同分取较早checkpoint。

更新时间：2026-11-07T11:13:28Z。
[协议](/data/wangzihao/outputs/manifeel_uvip_ckpt_selection_seed100001_env100_20261107/protocol.json) · [CSV](/data/wangzihao/outputs/manifeel_uvip_ckpt_selection_seed100001_env100_20261107/summary.csv) · [状态](/data/wangzihao/outputs/manifeel_uvip_ckpt_selection_seed100001_env100_20261107/status.json) · [日志](/data/wangzihao/outputs/manifeel_uvip_ckpt_selection_seed100001_env100_20261107/queue.log)
<!-- MANIFEEL_UVIP_CKPT_SELECTION_SEED100001_ENV100_END -->

<!-- TABERO_VTLA_UVIP_ENV50_F10K_G20K_START -->
# Tabero VTLA+UViP: Firm10k / Gentle20k, env50

完成 **900/900** 条；18/18任务条件。

Firm统一step10000；Gentle统一step20000；无EMA。每任务/条件50条，HDF5初态0–49各一次。固定环境seed11、策略seed0、prompt seed0；不是50seed实验。每任务策略流从同一个seed0初始化，50条之间持续推进，不逐episode重新设seed。
作者minicase_k09：Sim5.1/Lab2.3、k0.9、接触阈值1.0；H50/执行10步、300控制步、连续成功8步。两条件使用不同checkpoint，明确报告为条件分别选型。
逐控制步保留左右指预测/实测/原始实测3D力、13D动作、两种握力标量、接触和夹爪状态。保留原生AG/MG/AA/MA预测及实测值；另计算2min/双指绝对值之和、全帧/接触帧、全部/成功轨迹统计。峰值指标为top5%均值。
下表AG列为原生sum-normal约定、每条成功轨迹全帧均值再跨成功轨迹平均（N），不能不加说明混同论文contact-only定义。完整力数据见各任务force_summary.json及逐步JSONL。

| 条件 | Task | checkpoint | 完成 | 成功 | SR | AG pred (N) | AG meas (N) | 状态 |
|---|---|---|---|---|---|---|---|---|
| firmly | 0 | 10000 | 50/50 | 47 | 94.00% | 56.589 | 43.940 | complete |
| firmly | 1 | 10000 | 50/50 | 48 | 96.00% | 24.959 | 19.859 | complete |
| firmly | 2 | 10000 | 50/50 | 49 | 98.00% | 24.931 | 9.606 | complete |
| firmly | 3 | 10000 | 50/50 | 43 | 86.00% | 13.154 | 4.765 | complete |
| firmly | 5 | 10000 | 50/50 | 41 | 82.00% | 41.352 | 33.734 | complete |
| firmly | 6 | 10000 | 50/50 | 42 | 84.00% | 28.473 | 21.320 | complete |
| firmly | 7 | 10000 | 50/50 | 49 | 98.00% | 41.187 | 28.078 | complete |
| firmly | 8 | 10000 | 50/50 | 49 | 98.00% | 36.846 | 30.896 | complete |
| firmly | 9 | 10000 | 50/50 | 48 | 96.00% | 36.788 | 21.332 | complete |
| gently | 0 | 20000 | 50/50 | 45 | 90.00% | 16.543 | 10.633 | complete |
| gently | 1 | 20000 | 50/50 | 46 | 92.00% | 11.084 | 10.607 | complete |
| gently | 2 | 20000 | 50/50 | 34 | 68.00% | 6.896 | 3.780 | complete |
| gently | 3 | 20000 | 50/50 | 11 | 22.00% | 3.337 | 0.274 | complete |
| gently | 5 | 20000 | 50/50 | 37 | 74.00% | 14.258 | 12.320 | complete |
| gently | 6 | 20000 | 50/50 | 32 | 64.00% | 9.816 | 8.949 | complete |
| gently | 7 | 20000 | 50/50 | 43 | 86.00% | 14.851 | 9.560 | complete |
| gently | 8 | 20000 | 50/50 | 42 | 84.00% | 14.595 | 13.928 | complete |
| gently | 9 | 20000 | 50/50 | 48 | 96.00% | 10.078 | 4.592 | complete |

firmly SR：**416/450 = 92.44%**（九任务等权）。

gently SR：**338/450 = 75.11%**（九任务等权）。

[协议](/data/wangzihao/outputs/tabero_vtla_uvip_firm10k_gentle20k_env50_seed11_20261107/protocol.json) · [CSV](/data/wangzihao/outputs/tabero_vtla_uvip_firm10k_gentle20k_env50_seed11_20261107/summary.csv) · [状态](/data/wangzihao/outputs/tabero_vtla_uvip_firm10k_gentle20k_env50_seed11_20261107/status.json) · [日志](/data/wangzihao/outputs/tabero_vtla_uvip_firm10k_gentle20k_env50_seed11_20261107/queue.log)
<!-- TABERO_VTLA_UVIP_ENV50_F10K_G20K_END -->


## FTP-1原始发布checkpoint：env100接续队列（2026-11-07）

用户要求在Tabero DP本轮全部完成后，按官方发布设置复测六任务原始step19999。每任务100次，总600次，环境seed1000000–1000099；不是固定单seed重复100次，也不把发布脚本默认100次当作论文实际条数的证明。现处于waiting_for_tabero，未启动FTP-1 GPU进程。

[自动更新结果与状态](/data/wangzihao/outputs/ftp1_teacher_official_env100_20261107/REPORT.md) · [完整协议](/data/wangzihao/outputs/ftp1_teacher_official_env100_20261107/protocol.json)。历史env10和UViP数据保留。


## FTP-1+UViP：同seed env100接续复评（2026-11-07）

既有独立验证已完成393/600=65.50%，保留原记录。用户确认后续UniVTAC每任务100个连续环境seed、每seed一次。已将相同已确认EMA组合的复评接在原始FTP-1 env100之后，使用相同1000000–1000099范围及每任务连续100次进程安排，共600条。该范围含10个此前选型seed，故为同seed对照，不标作完全独立验证。

[实时报告](/data/wangzihao/outputs/ftp1_uvip_paired_env100_20261107/REPORT.md) · [协议](/data/wangzihao/outputs/ftp1_uvip_paired_env100_20261107/protocol.json)。


## Tabero Stage1 E100 EMA：追加同协议env50评测

用户追加epoch100，已排在当前Tabero1800条之后、原始FTP-1之前。Firm/Gentle各九任务env50，共900条；同env11/policy0/prompt0、同50个HDF5初态、10并行×5批、同minicase_k09及力记录。E150结果保留。

[E100自动更新报告](/data/wangzihao/outputs/tabero_stage1_e100_env50_seed11_20261107/REPORT.md) · [协议](/data/wangzihao/outputs/tabero_stage1_e100_env50_seed11_20261107/protocol.json)。


---

# 2026-11-09整理前summary完整快照

以下逐字保留整理前的summary，确保迁移不丢数据。此处包含历史结果与已过时的队列状态；本次确认的完成状态见本文件开头，当前8组主实验见 [核心汇总](Rollout_results_summary.md)。

<!-- SUMMARY_SNAPSHOT_BEFORE_20261109_START -->
# Rollout 核心结果汇总

整理日期：2026-11-07。主要来源：[Rollout_results.md](Rollout_results.md)，补充来源在对应小节注明。原始流水记录保留。

## 统计口径

- **envN** 表示每任务、每条件的有效 rollout 条数；并行环境数另写，不与总样本数混用。Tabero 的 Firm / Gentle 分开统计。
- **3 seeds × env100** 表示每任务、每条件共300条。结果为三个评测 seed 的成功率均值 ± 样本标准差（SD，ddof=1，单位为百分点），不是 SE；Avg 先在每个 seed 内对任务等权平均，再跨 seed 统计。
- **选型**表示用这些 rollout 选择 checkpoint；按任务组合的成绩仍是选型集成绩，不是独立验证。所有表格 Avg 均为对应任务集合的等权平均。
- **—** 表示来源中未提供或未核实，不代表0%。不同模型、环境协议、样本量的成绩分别标注。

## 1. ManiFeel

### 当前采用的最终组合：DP + UViP（逐任务checkpoint，env100）

按用户指定，将本轮逐任务最高checkpoint组合作为当前采用的最终组合：**51.33%（462/900）**。环境seed与策略seed均为 **100001**，每任务 **100条**，EMA、完整输入、500控制步、官方 `test/mean_score`。相对同seed Stage1的41.89%为 **+9.44pp**，相对统一E400的46.67%为 **+4.67pp**。

统计性质：在E20/E50/E100/E200/E400/E600六个候选的同一批env100数据上逐任务选最高，因此这是**选型集组合成绩，尚非独立验证结果**；不表示一个统一checkpoint。候选累计5400条（新增4500条、复用E400的900条），组合对应900条；并列取较早checkpoint，不混入其他seed或env10。

| 任务 | 最终采用checkpoint | 成功数 / rollout数 | 成功率 |
| --- | --- | --- | --- |
| peg_insertion | E50 EMA | 32/100 | 32% |
| usb_insertion | E20 EMA | 21/100 | 21% |
| power_plug_insertion | E20 EMA | 26/100 | 26% |
| gear_assembly | E20 EMA | 31/100 | 31% |
| nut_bolt_assembly | E400 EMA | 46/100 | 46% |
| bulb_installation | E400 EMA | 55/100 | 55% |
| peg_reorientation | E50 EMA | 59/100 | 59% |
| object_search | E200 EMA | 98/100 | 98% |
| ball_sorting | E400 EMA | 94/100 | 94% |
| **Avg** | **逐任务组合** | **462/900** | **51.33%** |

并列说明：power_plug_insertion的E20/E100均26%，采用E20；object_search的E200/E400/E600均98%，采用E200。

[逐任务权重及原始结果清单](/data/wangzihao/outputs/manifeel_uvip_ckpt_selection_seed100001_env100_20261107/selected_checkpoints_env100.json) · [六个checkpoint完整对照](/data/wangzihao/outputs/manifeel_uvip_ckpt_selection_seed100001_env100_20261107/REPORT.md)。

### 核心对照

| 类别 | 权重 / 设置 | rollout 数量 | Avg | 结果用途 |
| --- | --- | --- | --- | --- |
| 官方 DP | 论文 Table II：Vision + TacRGB | 50初始环境；3训练种子、最后10个epoch汇总 | 56.44% | 发表值；九任务均值由逐任务均值计算 |
| DP Stage 1 | L1 E50 EMA | 3评测seeds × env100；总2,700条；100并行环境 | 41.74% ± 1.34 | 正式三种子评测 |
| DP Stage 1（同seed对照） | L1 E50 EMA | seed100001 × env100；总900条；100并行环境 | 41.89%（377/900） | 复用上述三种子中的100001；不重复计为新增rollout |
| DP Stage 2（当前采用最终组合） | 逐任务E20/E50/E200/E400 EMA | seed100001/100001 × env100；组合900条；100并行 | 51.33%（462/900） | 六候选同集选型组合；非独立验证 |
| DP Stage 2（正式首版） | 九任务统一E400 EMA | seed100001 × env100；总900条；100并行环境 | 46.67%（420/900） | 完整单seed结果；无跨seed SD；相对同seed Stage 1 +4.78pp |
| DP Stage 2（复用env10种子） | 九任务统一E400 EMA | 环境100000 / 策略42 × env100；总900条；100并行环境 | 43.11%（388/900） | 完整单seed结果；与env10不是相同轨迹 |
| DP Stage 2 | E400 EMA（统一checkpoint） | env10；总90条；10环境 | 53.33% | 已完成选型；候选中统一checkpoint最高Avg |
| DP Stage 2 | 逐任务checkpoint组合（下表） | env10；选型组合对应90条 | 64.44%（58/90） | 选型集重算；组合尚非独立验证 |

官方 DP 数据补充自[ManiFeel 基准结果文档](../../reference/AdaViP/manifeel_benchmark_results.md)。官方为单任务策略，Stage 1 / 2 为本项目对应模型，输入及训练设置并非完全相同。官方 Avg 的 SD 无法由逐任务 SD 直接得到，因此不补写。

| 模型 | peg_insertion | usb_insertion | power_plug_insertion | gear_assembly | nut_bolt_assembly | bulb_installation | peg_reorientation | object_search | ball_sorting | Avg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 官方 DP（Vision + TacRGB） | 21% ± 2 | 49% ± 2 | 51% ± 1 | 57% ± 2 | 78% ± 3 | 72% ± 4 | 39% ± 2 | 69% ± 1 | 72% ± 2 | 56.44% |
| Stage 1 L1 E50 EMA | 28.33% ± 4.73 | 19.33% ± 6.11 | 29.00% ± 5.57 | 25.67% ± 3.79 | 20.33% ± 2.08 | 19.67% ± 5.13 | 59.33% ± 3.06 | 95.00% ± 3.00 | 79.00% ± 1.73 | 41.74% ± 1.34 |
| Stage 1 L1 E50 EMA（seed100001，env100） | 30% | 18% | 28% | 24% | 21% | 21% | 60% | 95% | 80% | 41.89% |
| Stage 2 最终组合（seed100001/100001，env100选型） | 32% | 21% | 26% | 31% | 46% | 55% | 59% | 98% | 94% | 51.33% |
| Stage 2 E400 EMA（seed100001，env100） | 19% | 12% | 20% | 20% | 46% | 55% | 56% | 98% | 94% | 46.67% |
| Stage 2 E400 EMA（环境100000 / 策略42，env100） | 19% | 11% | 15% | 24% | 44% | 45% | 44% | 98% | 88% | 43.11% |
| Stage 2 E400 EMA（env10选型） | 3/10 | 1/10 | 2/10 | 4/10 | 6/10 | 6/10 | 6/10 | 10/10 | 10/10 | 53.33% |
| Stage 2 逐任务组合（env10选型） | 5/10 | 5/10 | 3/10 | 4/10 | 6/10 | 8/10 | 7/10 | 10/10 | 10/10 | 64.44% |

Stage 1 沿用官方 `test/mean_score`、500控制步上限、保存的 normalizer 和语言 embedding；评测 seeds 为100001、100002、100003。Stage 2 同为完整输入、EMA、500步及官方 `mean_score`；早期env10选型环境seed为100000、策略seed为42，本轮env100选型两者均为100001；使用与自身训练匹配的语言embedding。

2026-11-07正式首版由用户指定九任务统一E400；环境seed与独立策略seed均为100001，每任务100条。九任务全部完成，初始物理状态与全部初始传感器输入均通过同seed Stage 1逐位配对；计分检查无分歧。结果为46.67%，较原env10选型53.33%低6.67pp。[完整结果](/data/wangzihao/outputs/manifeel_uvip_e400_seed100001_env100_20261107/REPORT.md) · [协议](/data/wangzihao/outputs/manifeel_uvip_e400_seed100001_env100_20261107/protocol.json)。

按用户要求另对插钉、齿轮、螺母螺栓固定E400、环境/策略seed100002各env100进行探索性复测，已完成，分别为9%、24%、54%。任务根据已观察到的下降选择，两个seed分别保留，不用各任务最高seed替换上述九任务结果。[复测结果](/data/wangzihao/outputs/manifeel_uvip_e400_seed100002_subset_env100_20261107/REPORT.md)。

随后用户指定复用原env10的环境seed100000、策略seed42，九任务统一E400 EMA、各env100，共900条，已完成388/900，Avg 43.11%。该轮与上述结果独立记录；改变并行环境数不保证复现原10条轨迹。[本轮实时结果](/data/wangzihao/outputs/manifeel_uvip_e400_envseed100000_policy42_env100_20261107/REPORT.md)。

2026-11-07已有轨迹排查：同seed Stage1/E400的初态完全一致，27批次共2700条的逐步几何成功判据、记录success和官方分数一致；未见计分异常。E400螺母/灯泡合计净增59次成功，其余七项净减16次；插入类退步轨迹出现末段进展有限，具体接触或模型原因尚未定位。[完整排查报告](/data/wangzihao/outputs/manifeel_e400_failure_audit_20261107/REPORT.md)。

用户随后指定以env100重新选型：E20/E50/E100/E200/E600各九任务，每任务100条，环境/策略seed固定100001/100001，共新增4500条；45项全部完成。沿用相同初态配对和500步协议，已有E400同seed结果复用作对照。六候选最佳统一checkpoint仍为E400（46.67%），逐任务组合为51.33%；本轮属于选型集。[env100选型实时表](/data/wangzihao/outputs/manifeel_uvip_ckpt_selection_seed100001_env100_20261107/REPORT.md)。

### Stage 2 选型明细（每个checkpoint九任务各env10）

| Checkpoint | Avg |
| --- | --- |
| e20 | 44.44% |
| e50 | 43.33% |
| e100 | 45.56% |
| e200 | 45.56% |
| e300 | 45.56% |
| e400 | 53.33% |
| e500 | 47.78% |
| e600 | 40.00% |

| 任务 | 组合checkpoint | 选型成功数 |
| --- | --- | --- |
| peg_insertion | E20 | 5/10 |
| usb_insertion | E20 | 5/10 |
| power_plug_insertion | E20 | 3/10 |
| gear_assembly | E300 | 4/10 |
| nut_bolt_assembly | E400 | 6/10 |
| bulb_installation | E500 | 8/10 |
| peg_reorientation | E50 | 7/10 |
| object_search | E20 | 10/10 |
| ball_sorting | E400 | 10/10 |

8个候选共720条；逐任务按成功数选，并列取较早epoch。来源：[选型CSV](/data/wangzihao/outputs/uvip_selection_env10_20261106/summary.csv) · [组合清单](/data/wangzihao/outputs/uvip_selection_env10_20261106/selected_checkpoints.json) · [Stage 1 正式结果目录](/data/wangzihao/outputs/paper_dp_rollout_20261104/runs)。

## 2. UniVTAC

**后续统一规则（用户确认）：每任务100个连续环境seed，每seed一条轨迹，默认1000000–1000099；对照模型使用同一列表。** 保留各模型原生推理、成功与早停协议。Tabero原有DP和E100均已完成；原始FTP-1正在收尾，FTP-1+UViP按对应任务Teacher完成后接续。[长期协议](../../reference/AdaViP/univtac_evaluation_protocol.md)。

### 核心对照

| 类别 | 权重 / 设置 | rollout 数量 | Avg | 结果用途 |
| --- | --- | --- | --- | --- |
| 独立 DP 基线 | — | — | — | 原汇总未提供独立于Stage 1的DP基线 |
| DP Stage 1 | L1 E300 EMA | 3评测seeds × env100；总1,800条；原生入口逐条运行 | 32.83% ± 0.33 | 正式三种子评测 |
| DP Stage 2（当前L1路线） | 六任务统一E500 EMA | 保留各env10，补各90条至env100；最终总600条，补跑中 | 待env100完成；原env10为50.00%（30/60） | [env100实时结果](/data/wangzihao/outputs/univtac_dp_uvip_e500_env100_20261109/REPORT.md)；合并结果包含原选型样本 |
| FTP-1 官方 | 论文 Table 1 | 论文实际条数在现有记录中未确认 | 66.67% | 发表值 |
| FTP-1 本机复现 | 原始Teacher step19999；官方发布设置 | env10；总60条；逐episode运行 | 75.00%（45/60） | 完成的本机复评 |
| FTP-1 + UVIP | 已确认的逐任务Stage 2 EMA组合 | env100；总600条；每任务5批×20条 | 65.50%（393/600） | 完成的独立环境种子验证；单套env100，无三seed SD |

| 模型 | insert_hole | insert_tube | lift_bottle | lift_can | pull_out_key | put_bottle_in_shelf | Avg |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DP Stage 1 L1 E300 EMA | 7.67% ± 3.21 | 56.67% ± 4.16 | 41.67% ± 4.73 | 3.67% ± 2.52 | 68.67% ± 6.11 | 18.67% ± 0.58 | 32.83% ± 0.33 |
| FTP-1 官方论文 | 64% | 79% | 97% | 65% | 48% | 47% | 66.67% |
| FTP-1 本机官方设置（env10） | 8/10（80%） | 10/10（100%） | 10/10（100%） | 6/10（60%） | 4/10（40%） | 7/10（70%） | 75.00% |
| FTP-1 + UVIP（env100） | 55/100（55%） | 82/100（82%） | 96/100（96%） | 65/100（65%） | 53/100（53%） | 42/100（42%） | 65.50% |

FTP-1 + UVIP 的固定EMA组合：insert_hole **4k**；insert_tube、pull_out_key **10k**；lift_bottle、lift_can、put_bottle_in_shelf **5k**。选型env10为73.33%（44/60），独立验证env100为65.50%，两者分别记录。

本机FTP-1与UVIP沿用官方RGB、逐任务相机选择、contact.yml、mix动作、H32、10步去噪及原生时间聚合；保留本机headless兼容修复。Teacher环境种子1000000–1000009；UVIP验证种子1000010–1000109。Teacher尚无同一套env100配对结果，75.00%与65.50%不是同样本对照。早先全输入/BGR Teacher的43.33%及对应UVIP结果属于另一评测口径，保留在原文件。

来源：[FTP-1 论文数值及官方设置复评记录](Rollout_results.md#ftp-1-teacher官方发布设置复评env10) · [Teacher协议](/data/wangzihao/outputs/ftp1_teacher_official_env10_20261105/protocol.json) · [UVIP env100结果](/data/wangzihao/outputs/ftp1_uvip_selected_env100_20261106/summary.csv)。


### DP+UViP：八个checkpoint的env10选型（2026-11-08）

已完成480/480条。各epoch六任务平均：E20 1.67%、E50 16.67%、E100 25.00%、E200 30.00%、E300 41.67%、E400 40.00%、E500 50.00%、E600 48.33%。E500最高，六任务分别为3/10、9/10、6/10、2/10、8/10、2/10。

用户指定全测新下载的E20、E50、E100、E200、E300、E400、E500、E600，使用EMA。每epoch六任务各10条，环境seed统一1000000–1000009，每seed一条，总48组/480条。原生demo评测入口、六传感器输入、H16、每次执行8步、100步去噪；模型初始化seed0，不另加diffusion seed覆盖。GPU跨任务并行，单个任务内部逐条运行。保留首次有效成功/失败，仅补基础设施错误产生的缺失seed。

这是当前L1 E300 Teacher对应的DP+UViP选型，与FTP-1+UViP队列分别记录。历史DP Stage1已有1800条结果，但环境种子与本轮不同。此次env10不作为已完成的env100主结果。

[实时逐epoch/逐任务表](/data/wangzihao/outputs/univtac_dp_uvip_all_env10_20261108/REPORT.md) · [状态](/data/wangzihao/outputs/univtac_dp_uvip_all_env10_20261108/status.json) · [协议](/data/wangzihao/outputs/univtac_dp_uvip_all_env10_20261108/protocol.json) · [逐条结果](/data/wangzihao/outputs/univtac_dp_uvip_all_env10_20261108/results)。

### DP+UViP E500 EMA：每任务补90条至env100（2026-11-09）

用户指定六任务统一采用E500 EMA，保留原环境seed1000000–1000009的全部有效结果，每任务只新增1000010–1000099的90条，共新增540条，合并后各100条/总600条。使用原评测代码快照和推理参数；正常情况下每任务新增90条在一个进程内连续评测，异常恢复只补缺失seed。有效失败不替换。

原env10为30/60（50.00%），参与了checkpoint选择；合并env100包含这部分样本。因此实时表分别保留原env10、新增env90和合并env100结果。历史Stage1的1800条使用不同环境种子，不能视为本轮同seed配对对照。

[env100实时结果](/data/wangzihao/outputs/univtac_dp_uvip_e500_env100_20261109/REPORT.md) · [状态](/data/wangzihao/outputs/univtac_dp_uvip_e500_env100_20261109/status.json) · [协议](/data/wangzihao/outputs/univtac_dp_uvip_e500_env100_20261109/protocol.json) · [逐条结果](/data/wangzihao/outputs/univtac_dp_uvip_e500_env100_20261109/results)。

### 正在运行：FTP-1原始发布checkpoint本机env100复现

当前快照（2026-11-08 02:43:11 UTC）：原始FTP-1 577/600；FTP-1+UViP新复评 0/600，已启用逐任务接续。运行数据以各REPORT.md为准。


2026-11-07用户要求核实官方与社区复现差异，已建立后台接续队列：Tabero原有DP36组/1800条及新增Stage1 E100的18组/900条全部完成后自动启动。使用六任务各自原始step19999 checkpoint，无UViP；每任务100次，共600次；环境seed1000000–1000099，每任务单worker逐episode运行，使用全部空闲GPU跨任务并行。不新增模型随机种子覆盖，不进行checkpoint或seed筛选。

数量来源为[官方批量脚本](https://github.com/michaelyuancb/ftp1-policy/blob/89fa681d6c014cce28300946b7526db808e0b1c1/UniVTAC/scripts/shell/eval_ftp1_batch.sh)的TOTAL_NUM=100默认值；论文实际条数仍未确认。协议为已验证的官方源码89fa681、IsaacSim4.5/IsaacLab2.1.1、contact.yml、官方RGB/逐任务相机、mix、H32、10步去噪、first20时间聚合K=.01、原生成功/早停。lift_bottle动作上限500，其余五任务300，未统一截断为300。保留本机headless场景查询与有效初始化检查，详见协议。

本轮重新执行完整100次，历史env10保留。既有UViP env100使用1000010–1000109，与本轮重叠90个seed，但不属于完全配对的一组100次。正常策略失败计入；基础设施/初始化异常按官方resume恢复未完成原seed。约31GPU小时来自历史env10耗时外推，4卡约8–10小时，不含Tabero剩余时间和额外重试。

[本轮实时结果](/data/wangzihao/outputs/ftp1_teacher_official_env100_20261107/REPORT.md) · [协议和checkpoint清单](/data/wangzihao/outputs/ftp1_teacher_official_env100_20261107/protocol.json) · [排队状态](/data/wangzihao/outputs/ftp1_teacher_official_env100_20261107/status.json)。完成前不替换上方env10已完成结果。

### 正在运行：FTP-1+UViP同种子env100复评

旧结果已经完成600/600，393次成功，Avg=65.50%，继续保留为种子1000010–1000109的独立验证结果。本轮为与新原始FTP-1统一环境seed和进程安排的复评，已于2026-11-08改为按任务接续：对应原始FTP-1完成100条后，UViP即可使用空闲GPU开始同seed复评。

仍用用户确认的EMA组合：insert_hole4k；insert_tube/pull_out_key10k；lift_bottle/lift_can/put_bottle_in_shelf5k。每任务seed1000000–1000099各一条，单worker连续100条，共600条；官方环境、输入与动作协议与本轮Teacher一致。逐seed保存两模型成败，并生成两者都成功、两者都失败、仅Teacher成功、仅UViP成功的配对计数。相同seed不保证不同GPU/模型逐帧物理状态或策略噪声相同。

这组seed包含此前用于checkpoint选型的1000000–1000009，因此新复评不称为完全独立验证；不覆盖旧独立验证，也不根据两轮分数择高替换。

[同seed复评实时报告](/data/wangzihao/outputs/ftp1_uvip_paired_env100_20261107/REPORT.md) · [协议与权重](/data/wangzihao/outputs/ftp1_uvip_paired_env100_20261107/protocol.json) · [等待状态](/data/wangzihao/outputs/ftp1_uvip_paired_env100_20261107/status.json)。

## 3. Tabero

Tabero 对应的原始大模型是 **VTLA（Field+FS）**，本节按“DP / Stage 1 / Stage 2 / 官方VTLA / 本机复现 / VTLA+UVIP”整理。

当前采用的VTLA主结果为 **env50：Firm 92.44%（416/450，10k），Gentle 75.11%（338/450，20k）**，共900条全部完成。基线采用作者 **minicase_k09官方复现：Firm 91.1%、Gentle 35.8%**；不新增原始VTLA本机复测。固定环境seed11、策略seed0、promptseed0，不是50组seed；Firm/Gentle使用不同checkpoint，分别注明。旧env10保留为历史选型参考。后续Tabero主评测统一采用env50。

### 核心对照

| 类别 | 权重 / 设置 | rollout 数量 | Firm Avg | Gentle Avg | 结果用途 |
| --- | --- | --- | --- | --- | --- |
| 独立 DP 基线 | — | — | — | — | 原汇总未提供独立于Stage 1的DP基线 |
| DP Stage 1（历史环境） | L1 E150 EMA | 3 seeds × env100 / 任务 / 条件；总5,400条；10并行 | 93.22% ± 0.19 | 84.81% ± 0.39 | 正式三种子；Sim5.0/Lab2.2混合协议 |
| DP Stage 1（历史env10复评） | L1 E150 EMA | env10 / 任务 / 条件；总180条；10并行 | 95.56% | 88.89% | Sim5.1/Lab2.3 minicase_k09 |
| DP Stage 2（历史env10选型） | 逐任务EMA组合 | env10 / 任务 / 条件；组合对应180条；10并行 | 94.44%（85/90） | 83.33%（75/90） | minicase_k09；选型集重算 |
| DP Stage1 E150 EMA（env50完成） | 同一checkpoint | 每任务/条件env50；总900条；10并行×5批 | 93.11%（419/450） | 84.00%（378/450） | minicase_k09；seed11/0/0；力记录完整 |
| DP Stage1 E100 EMA（env50完成） | 同一checkpoint | 每任务/条件env50；总900条；10并行×5批 | 90.44%（407/450） | 78.67%（354/450） | minicase_k09；seed11/0/0；力记录完整 |
| DP+UViP（Firm E150 / Gentle E200 EMA）（env50完成） | Firm E150 / Gentle E200 EMA | 每任务/条件env50；总900条；10并行×5批 | 91.11%（410/450） | 74.44%（335/450） | minicase_k09；seed11/0/0；力记录完整 |
| VTLA 官方论文 | Field+FS；论文Table 3 | 现有记录未注明实际条数 | 86% | 52% | 论文原协议：Sim5.0/Lab2.2、k=0.6 |
| VTLA 官方复现 | Field+FS；minicase_k09 | 每条件450条；9任务即env50；总900条 | 91.1% | 35.8% | 作者发表的复现值 |
| VTLA 本机复现 | 原始Field+FS step49999 | env10 / 任务 / 条件；总180条；原生逐episode | 88.89% | 30.00% | minicase_k09 |
| VTLA + UVIP（env50完成） | Firm step10000 / Gentle step20000；无EMA | env50 / 任务 / 条件；总900条；固定seed配置11/0/0 | 92.44%（416/450） | 75.11%（338/450） | minicase_k09；条件分别选型；非单一checkpoint |

当前统一环境为Isaac Sim5.1 / Isaac Lab2.3、minicase接触绑定、k=0.9、接触阈值1.0；九任务均最多300控制步、连续8步成功。DP保留H16 / 执行8步 / DDPM100，VTLA保留H50 / 执行10步。历史Stage 1三种子结果使用Sim5.0 / Lab2.2 + minicase + k=0.9，不能当成当前统一环境的三种子对照。

本轮同步记录AG/MG/AA/MA的预测值与实测值，以及逐控制步左右指3D力、13D动作、接触与夹爪状态；明确区分论文2min与当前sum-normal握力、全帧/接触帧、成功/全部轨迹统计，保留数据供后续重算。[VTLA+UViP env50完整结果](/data/wangzihao/outputs/tabero_vtla_uvip_firm10k_gentle20k_env50_seed11_20261107/REPORT.md)。

### VTLA+UViP env50与作者复现结果对照

| 模型 / 条件 | SR | AG pred / meas（N） | MG pred / meas（N） | AA pred / meas（N） | MA pred / meas（N） |
| --- | --- | --- | --- | --- | --- |
| 作者VTLA / Firm | 91.1% | 33.77 / 20.76 | — | — | — |
| 作者VTLA / Gentle | 35.8% | 6.58 / 4.49 | — | — | — |
| VTLA+UViP / Firm（10k） | **92.44%** | 33.81 / 23.73 | 69.89 / 47.18 | 2.15 / 1.96 | 7.16 / 8.36 |
| VTLA+UViP / Gentle（20k） | **75.11%** | 11.27 / 8.29 | 29.94 / 24.43 | 1.07 / 1.07 | 4.44 / 8.80 |

**成功率差值：Firm +1.34pp；Gentle +39.31pp。**

AG为平均握力，MG为最高5%握力的均值；AA为平均施加力，MA为最高5%施加力的均值；pred为预测、meas为实测。以上本轮力指标先按原生评测统计每任务的成功轨迹，再对九任务等权平均。AG采用sum-normal、全帧均值，实测握力保留控制器滤波；AA与MG/MA保留原生预测/实测各自的取样定义，逐步数据另支持统一口径重算。

已核对[作者官方复现表](https://github.com/NathanWu7/Tabero/blob/main/docs/REPRODUCTION.md#local-reproduction-results)及[README复现表](https://github.com/NathanWu7/Tabero#experimental-results)：minicase_k09公布了SR、AG pred、AG meas，未在这两张表公布MG、AA、MA，故记为“—”，不拿论文旧环境的数值填补。作者力数值按原文引用，其聚合细节与本轮是否完全一致尚未独立验证，力值先作参考比较。

Gentle成功率提高的同时，本轮记录的握力也偏高，不能据此宣称同等力度下的提升或确证提升机制。两条件使用不同checkpoint；作者SR为发表复现值，不是同初态配对本机对照。

[逐条件比较数据](/data/wangzihao/outputs/tabero_vtla_uvip_firm10k_gentle20k_env50_seed11_20261107/comparison_with_author_vtla.json) · [完整env50结果](/data/wangzihao/outputs/tabero_vtla_uvip_firm10k_gentle20k_env50_seed11_20261107/REPORT.md)。

### 逐任务结果

| 模型 | 条件 | 0 | 1 | 2 | 3 | 5 | 6 | 7 | 8 | 9 | Avg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DP Stage1 E150 EMA（env50） | Firm | 49/50 | 46/50 | 49/50 | 39/50 | 43/50 | 47/50 | 47/50 | 50/50 | 49/50 | 93.11% |
| DP Stage1 E150 EMA（env50） | Gentle | 48/50 | 45/50 | 46/50 | 11/50 | 46/50 | 44/50 | 47/50 | 43/50 | 48/50 | 84.00% |
| DP Stage1 E100 EMA（env50） | Firm | 49/50 | 49/50 | 49/50 | 32/50 | 39/50 | 45/50 | 46/50 | 50/50 | 48/50 | 90.44% |
| DP Stage1 E100 EMA（env50） | Gentle | 49/50 | 43/50 | 46/50 | 7/50 | 40/50 | 42/50 | 46/50 | 34/50 | 47/50 | 78.67% |
| DP+UViP（Firm E150 / Gentle E200 EMA）（env50） | Firm | 50/50 | 43/50 | 49/50 | 39/50 | 36/50 | 50/50 | 47/50 | 48/50 | 48/50 | 91.11% |
| DP+UViP（Firm E150 / Gentle E200 EMA）（env50） | Gentle | 47/50 | 41/50 | 45/50 | 8/50 | 36/50 | 41/50 | 49/50 | 22/50 | 46/50 | 74.44% |
| DP Stage 1（历史3 seeds × env100） | Firm | 100.00% ± 0.00 | 88.00% ± 4.00 | 99.33% ± 0.58 | 78.33% ± 1.53 | 87.00% ± 1.00 | 95.33% ± 1.53 | 93.67% ± 0.58 | 100.00% ± 0.00 | 97.33% ± 0.58 | 93.22% ± 0.19 |
| DP Stage 1（统一环境env10） | Firm | 10/10 | 10/10 | 10/10 | 7/10 | 9/10 | 10/10 | 10/10 | 10/10 | 10/10 | 95.56% |
| DP Stage 2组合（env10选型） | Firm | 10/10 | 10/10 | 9/10 | 7/10 | 9/10 | 10/10 | 10/10 | 10/10 | 10/10 | 94.44% |
| VTLA本机复现（env10） | Firm | 10/10 | 10/10 | 10/10 | 9/10 | 6/10 | 6/10 | 10/10 | 10/10 | 9/10 | 88.89% |
| VTLA + UVIP step10000（env50） | Firm | 47/50 | 48/50 | 49/50 | 43/50 | 41/50 | 42/50 | 49/50 | 49/50 | 48/50 | 92.44% |
| VTLA + UVIP组合（历史env10选型） | Firm | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 8/10 | 10/10 | 10/10 | 9/10 | 96.67% |
| DP Stage 1（历史3 seeds × env100） | Gentle | 97.33% ± 1.15 | 87.33% ± 0.58 | 93.00% ± 1.00 | 21.67% ± 2.89 | 93.67% ± 2.08 | 93.67% ± 2.52 | 95.00% ± 1.73 | 87.00% ± 3.61 | 94.67% ± 3.06 | 84.81% ± 0.39 |
| DP Stage 1（统一环境env10） | Gentle | 9/10 | 9/10 | 10/10 | 2/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 88.89% |
| DP Stage 2组合（env10选型） | Gentle | 10/10 | 10/10 | 10/10 | 3/10 | 9/10 | 9/10 | 10/10 | 4/10 | 10/10 | 83.33% |
| VTLA本机复现（env10） | Gentle | 8/10 | 1/10 | 0/10 | 0/10 | 5/10 | 1/10 | 8/10 | 1/10 | 3/10 | 30.00% |
| VTLA + UVIP step20000（env50） | Gentle | 45/50 | 46/50 | 34/50 | 11/50 | 37/50 | 32/50 | 43/50 | 42/50 | 48/50 | 75.11% |
| VTLA + UVIP组合（历史env10选型） | Gentle | 10/10 | 10/10 | 8/10 | 4/10 | 9/10 | 8/10 | 10/10 | 10/10 | 10/10 | 87.78% |

### 历史 Stage 2 / UVIP env10选型明细

| DP Stage 2 EMA | Firm Avg | Gentle Avg |
| --- | --- | --- |
| E20 | 82.22% | 64.44% |
| E50 | 87.78% | 65.56% |
| E100 | 92.22% | 78.89% |
| E150 | 93.33% | 76.67% |
| E200 | 92.22% | 80.00% |

| VTLA + UVIP（无EMA） | Firm Avg | Gentle Avg |
| --- | --- | --- |
| 5k | 86.67% | 75.56% |
| 10k | 95.56% | 70.00% |
| 20k | 86.67% | 80.00% |
| 30k | 93.33% | 77.78% |
| 40k | 94.44% | 70.00% |
| 50k | 93.33% | 73.33% |

| 任务 | DP Stage 2 EMA组合 | VTLA + UVIP组合 |
| --- | --- | --- |
| 0 | E100 | step5000 |
| 1 | E100 | step20000 |
| 2 | E150 | step20000 |
| 3 | E200 | step5000 |
| 5 | E20 | step30000 |
| 6 | E200 | step30000 |
| 7 | E20 | step30000 |
| 8 | E100 | step20000 |
| 9 | E200 | step20000 |

每任务按Firm + Gentle共20条的成功数选择一个checkpoint，并列取较早epoch/step；不分别挑选两个条件的最优模型。DP Stage 2共5个候选、900条；VTLA+UVIP共6个候选、1,080条，另有Stage 1同环境复评180条。逐任务组合仍为暂定选型结果，尚无独立大规模验证。

来源：[官方发表及复现值的原始摘录](Rollout_results.md#tabero-官方发表结果与复现基线) · [本机VTLA结果目录](/data/wangzihao/outputs/tabero_teacher_official_env10_20261105/results) · [选型CSV](/data/wangzihao/outputs/uvip_selection_env10_20261106/summary.csv) · [组合清单](/data/wangzihao/outputs/uvip_selection_env10_20261106/selected_checkpoints.json) · [实际执行协议记录](../logs/AdaViP/2026-11-06-stage2-env10-selection-launch.md)。


### 已完成：Tabero DP主结果（env50）

已完成1800/1800条（2026-11-07 16:41:49 UTC）：Stage1固定E150 EMA，Firm/Gentle各九任务env50，共900条；DP+UViP的Firm用E150 EMA、Gentle用E200 EMA，各450条，共900条。合计1800条。Stage1优先，使用所有空闲GPU；对应任务/条件的Stage1完整env50完成后，DP+UViP即可进入空闲槽位。首批10条的结果与力数据检查已通过，已解除单任务预检等待。

两组统一minicase_k09、Isaac Sim5.1/Lab2.3、300控制步、连续8步成功；固定env seed=11、policy seed=0、prompt seed=0。每任务/条件取HDF5初态0–49，采用10环境并行×5批完成env50；不是50个种子。扩散策略随机流从seed0初始化一次并跨批连续传递。50并行的启动检查触发RTX渲染资源错误，没有产生有效轨迹，已归档并统一降为已验证的10并行。UViP开始前逐组核对Stage1的初态张量、种子及指令完全一致。

保存逐步13D动作、预测/实测左右力向量、控制器握力/施加力/夹爪状态，以及每条轨迹有效步mask。AG/MG/AA/MA按原生old_eval=False口径计算，先成功轨迹均值再任务等权；所有正常策略失败计入成功率，未完成时不填最终Avg。旧Sim5.0/Lab2.2结果不替代本轮对照。

[运行状态与结果](/data/wangzihao/outputs/tabero_dp_main_env50_seed11_20261107/REPORT.md) · [完整状态](/data/wangzihao/outputs/tabero_dp_main_env50_seed11_20261107/status.json) · [队列日志](/data/wangzihao/outputs/tabero_dp_main_env50_seed11_20261107/queue.log)。本轮完成后再处理UniVTAC尚缺的DP Stage2主结果。

### 已完成：Tabero Stage1 E100 EMA（同协议env50）

已完成900/900条（2026-11-07 17:58:20 UTC）。用户追加评测epoch100，权重已核实内部epoch=100、architecture=tabero_field_l1_v1、EMA319个张量。Firm/Gentle各九任务，任务ID为0/1/2/3/5/6/7/8/9，每组env50，共18组/900条。E150原结果保留，E100独立记录。

协议与本轮E150一致：minicase_k09、Sim5.1/Lab2.3、k=.9/contact1.0、300控制步/连续8步成功；env seed11、policy seed0、prompt seed0；相同HDF5初态0–49，10并行×5批，策略随机状态跨批连续。每批执行前与对应E150的初态张量、seed和指令核对；保存相同逐步力/动作/有效步mask及AG/MG/AA/MA。评测器、分批执行器、力统计代码与E150逐字节相同。

E100已完成，原始FTP-1已经自动接续。E100结果单独保留。

[E100实时结果](/data/wangzihao/outputs/tabero_stage1_e100_env50_seed11_20261107/REPORT.md) · [协议](/data/wangzihao/outputs/tabero_stage1_e100_env50_seed11_20261107/protocol.json) · [排队状态](/data/wangzihao/outputs/tabero_stage1_e100_env50_seed11_20261107/status.json)。

### DP env50完整力指标（N）

成功轨迹内统计，再对九任务等权平均；沿用原生sum-normal口径。

| 模型 | 条件 | SR | AG pred / meas | MG pred / meas | AA pred / meas | MA pred / meas |
|---|---|---|---|---|---|---|
| DP Stage1 E150 EMA | Firm | 93.11% | 32.55 / 20.88 | 67.72 / 43.09 | 1.79 / 2.55 | 6.67 / 9.95 |
| DP Stage1 E150 EMA | Gentle | 84.00% | 12.20 / 9.63 | 28.82 / 23.62 | 0.73 / 1.06 | 2.62 / 6.08 |
| DP Stage1 E100 EMA | Firm | 90.44% | 32.61 / 21.43 | 68.41 / 43.80 | 1.88 / 2.76 | 6.91 / 10.65 |
| DP Stage1 E100 EMA | Gentle | 78.67% | 12.58 / 9.72 | 30.75 / 24.82 | 0.86 / 1.09 | 3.00 / 6.75 |
| DP+UViP（Firm E150 / Gentle E200 EMA） | Firm | 91.11% | 32.44 / 21.57 | 67.91 / 44.02 | 1.95 / 2.46 | 6.69 / 9.26 |
| DP+UViP（Firm E150 / Gentle E200 EMA） | Gentle | 74.44% | 15.90 / 12.21 | 41.19 / 30.51 | 0.99 / 1.33 | 3.82 / 7.71 |

## 4. 未纳入核心结果的记录

- **FTP-1 + UVIP固定seed1000017、env50探索性验证**：原文件快照为168/300条完成（2026-11-07 02:41:07 UTC），未完成，不计算最终Avg。
- 早期DP checkpoint筛选、FTP-1非官方全输入/BGR对照、社区自报、单任务专家诊断、运行日志、重试过程及种子批次分析继续见[原始记录](Rollout_results.md)。
- 已有结果整理与本轮新评测状态分别注明；新Tabero DP队列见上节。官方DP补充与旧UniVTAC Stage 2补充均已单独注明本地来源；其余数值来自原始汇总或该汇总链接的选型CSV。逐任务组合均从已完成数据重算，未增加新样本。

<!-- SUMMARY_SNAPSHOT_BEFORE_20261109_END -->
