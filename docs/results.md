# 结果与证据边界

**结果快照：2026-11-13 13:25 UTC。** 本页压缩自[完整总览](archive/reports/All_results_summary.md)，不把整理文档的时间当作新的结果时间。训练消融在该快照为 175/306 组；实时进度以评测机[队列报告](/data/wangzihao/outputs/manifeel_ablation_20261112/REPORT.md)为准。

## 三个 benchmark 的主结果

| Benchmark | 方法 | 报告结果 |
| --- | --- | --- |
| ManiFeel | DP Stage1，L1 E50 EMA | 41.74% ± 1.34（三评测 seed） |
| ManiFeel | DP + UVIP，逐任务选 E20/E50/E200/E400 | 51.33%（462/900，选型组合） |
| UniVTAC | DP Stage1，L1 E300 EMA | 32.83% ± 0.33（三评测 seed） |
| UniVTAC | DP + UVIP，统一 E500 EMA | 42.83%（257/600） |
| UniVTAC | FTP-1 + UVIP，逐任务固定 EMA 组合 | 65.33%（392/600） |
| Tabero | DP Stage1，E150 EMA | Firm 93.11%；Gentle 84.00% |
| Tabero | DP + UVIP，Firm E150 / Gentle E200 | Firm 91.11%；Gentle 74.44% |
| Tabero | VTLA + UVIP，Firm 10k / Gentle 20k | Firm 92.44%；Gentle 75.11% |

ManiFeel/UniVTAC 每任务 env100；Tabero 每任务、每条件 env50。三评测 seed 不是三训练 seed。完整权重、逐任务计数、力指标、基线与协议均见[完整总览第4节](archive/reports/All_results_summary.md)。

51.33% 是同一评测集逐任务选 epoch 的结果，不是统一 checkpoint 或独立测试集成绩。UniVTAC Stage2 与 FTP-1 的主结果也包含已参与选型的环境 seed。不能把跨 benchmark、跨协议的结果合成一个总成功率。

## ManiFeel：统一 E400 的训练消融

| 模型 | 定义 | 九任务结果 |
| --- | --- | --- |
| Stage1 | 固定 L1 E50 Teacher，参考 | 377/900，41.89% |
| Full | utility + FiLM + utility-query | 420/900，46.67% |
| B | 无 utility | 400/900，44.44% |
| C | 无 FiLM | 421/900，46.78% |
| D | 无 utility-query | 快照中未齐 |
| E | 无 utility、无 FiLM | 402/900，44.67% |
| F | task 内打乱 utility 监督 | 快照中未齐 |

同协议对照必须使用 Full **46.67%**，不能使用逐任务选型的 51.33%。E 仍包含新融合与 actor 训练，不等于 Stage1 继续训练。

Full−B 为 +2.22pp，配对 bootstrap 95% 区间 [−0.67,+5.11]；Full−C 为 −0.11pp [−3.11,+2.89]；Full−E 为 +2.00pp [−1.22,+5.11]。这些区间只描述固定任务/评测批次，不包含训练 seed、任务抽样或选型不确定性。

F E400 在已完成的相同八任务上为 337/800，Full 为 400/800；缺电源插头，不能报九任务平均。F 的早期 epoch 并不一致更差。完整学习曲线与状态见[训练消融归档](archive/reports/ablation.md)。

## 目前可以怎样表述

- Stage2 在部分 DP 任务上有提升，但现有消融不支持“FiLM 提升平均性能”；utility 的独立增益仍需验证。
- 推理时关闭 FiLM 掉分，说明已训练策略依赖该路径，不能替代重新训练的结构消融。
- ManiFeel 的收益集中在螺母、灯泡等任务，插入类存在退步；不能称为各任务普遍改善。
- ball_sorting 的官方指标不验证完整物理排序，94% 不应写成 94% 完成真实排序。
- Tabero 的成功率与力指标需要一起报告；低力不自动代表更好的 Gentle 行为。
- 启动 OOM 或没有有效 rollout 的失败属于基础设施缺项，不计为零成功率，也不替换已有效的策略失败。

机制解释与下一步见[架构与后续工作](architecture.md)；原始 CSV/JSON、轨迹与复算证据保留在[完整总览](archive/reports/All_results_summary.md)的来源链接中。

## H200 训练状态（2026-11-13 23:20 CST）

同步前调度快照：`C_teacher_residual` B32（484745）、等更新 B64（486761）、B128（486763）、B256（486770）均 RUNNING；对应 CPU 发布器 484746/486762/486764/486771 在运行。本次同步没有启动、重启或更改这些训练。

这些是训练状态，不是新增成功率或收敛结论；本页主结果快照保持不变。等更新组的比较点为 408,000/816,000 次实际 optimizer update，不能直接将数据 epoch 当作原 B32 的 E200/E400。[已有 H200 实现与预检证据](archive/logs/AdaViP/2026-11-12-c-teacher-residual.md)已归档；本次迁移验证另见[同步记录](archive/operations/h200_source_merge_20261113.md)。
