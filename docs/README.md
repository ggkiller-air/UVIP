# UVIP 文档

日常只需看下面四个入口；详细表格、旧方案和逐次日志集中保留，避免把不同时间点的结论混在一起。

| 要解决的问题 | 入口 |
| --- | --- |
| 目前结果怎样、哪些结论还不能下 | [结果](results.md) |
| 三个 benchmark 怎样评测和比较 | [实验协议](protocols.md) |
| 架构证据与下一步验证什么 | [架构与后续工作](architecture.md) |
| H200 如何同步，怎样保留现有环境与训练 | [可直接转发的 prompt](H200_SYNC_PROMPT.txt) |

H200 当前统一入口、保留路径和验收结果见 [H200 同步记录](operations/h200_sync_20261113.md)。

工程细节见[目录迁移记录](operations/workspace_migration.md)和[依赖版本](../dependencies/README.md)。

需要追溯时再进入：

- [历史报告](archive/README.md)：完整逐任务表、学习曲线、机制与失败分析。
- [AdaViP 技术参考](reference/AdaViP/) · [UniVTAC 技术参考](reference/UniVTAC/)：安装、实现和旧实验说明，使用前核对原文日期。
- [AdaViP 开发日志](archive/logs/AdaViP/) · [UniVTAC 开发日志](archive/logs/UniVTAC/)：逐次实验与修改记录。

维护规则：新结果更新 `results.md` 并注明快照时间；协议变化更新 `protocols.md`；架构决策更新 `architecture.md`。详细证据写入对应日志或归档，并从主文档链接，不再新增 `summary_v2`、`final_final` 等平行总览。新训练的“建议、已实现、已启动、已完成”分别标明。
