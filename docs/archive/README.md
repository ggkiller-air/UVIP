# 历史证据归档

以下文件保留原实验快照、详细推导和时间顺序。它们不是并列的最新入口；日常从[主文档](../README.md)开始。旧方案中关于 benchmark、仓库维护或任务状态的描述以原文日期为准。

| 用途 | 文件 |
| --- | --- |
| 三 benchmark 完整结果、逐任务与所有 epoch | [All_results_summary.md](reports/All_results_summary.md) |
| 早期主实验汇总与原始详表 | [Rollout 汇总](reports/Rollout_results_summary.md) · [完整历史](reports/Rollout_results.md) |
| 重新训练消融定义与进度记录 | [ablation.md](reports/ablation.md) |
| 两轮机制研究与轨迹分析 | [analysis.md](reports/analysis.md) |
| 失效定位与反事实检查 | [初始分析](reports/failure_analysis.md) · [归因与修复候选](reports/failure_attribution_and_fixes.md) |
| Teacher 残差方案精确训练规格 | [architecture_next_steps.md](reports/architecture_next_steps.md) |
| 架构、轨迹、跨 benchmark 专项审计 | [架构](reports/architecture_review_agent.md) · [轨迹](reports/trajectory_review_agent.md) · [跨 benchmark](reports/cross_benchmark_review_agent.md) |
| 逐次开发与实验记录 | [AdaViP](logs/AdaViP/) · [UniVTAC](logs/UniVTAC/) |

归档保留所有已有文档；整理仅调整位置和内部链接。外部 `/data/...` 证据仍在评测服务器，不上传权重或轨迹。

## H200 历史文档

- [2026-11-04 方法绘图说明](reports/UVIP_Method_For_Figure.md)：保留当时结构说明；当前实现边界以[架构页](../architecture.md)为准。
- [五路线训练进度旧快照](reports/UVIP_5_Routes_Progress_2026-11-03.md)：文件最后更新时间为 2026-11-09；`human` 为当时交接状态，不是最新评测结论。
- 2026-11-06 loss 曲线、CSV 与作图脚本仍保留在 H200 `/public/home/wangzihao/projects/UVIP/.local/root-files/uvip_loss_review_20261106/` 及 `.local/root-files/` 中的 PNG，不作为新结果发布。

## 归档分类

| 分类 | 内容 |
| --- | --- |
| [实验日志](logs/README.md) | AdaViP、UniVTAC、Tabero、OpenViTac 的逐次记录 |
| [操作记录](operations/README.md) | 历史迁移、旧同步任务与分仓状态 |
| [Tabero 部署报告](reports/Tabero/) | RTX 功能验收与评测边界 |
| [UniVTAC 旧结果](reports/UniVTAC/legacy_results.md) | 保留原协议的早期结果 |
| [旧计划](plans/) | 任务拆解、资产计划与历史建议 |

归档不产生新的实验结论。安装所需 requirements/constraints、许可证、上游包 README 继续随源码维护。
