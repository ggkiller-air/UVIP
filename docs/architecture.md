# 架构证据与后续工作

本页归并截至 **2026-11-12** 的架构、轨迹与跨 benchmark 审计。下面的 R0/R1/Rshuffle 方案仍是待验证规格；本次同步导入了 H200 已有的单个 Teacher 残差候选，没有启动新实验。

## 已确认的结构事实

- ManiFeel DP Stage2 继承 Teacher encoder/normalizer，但重新学习 U-Net 与融合，因此局部 FiLM 零初始化不等于保留整个 Teacher 策略。
- utility 是固定 Teacher 模仿损失对输入 mask 的有符号敏感度；它不是成功概率、物理可靠度或低力效用。
- utility 输入 context detach，动作路径使用的 utility 也 detach；encoder 仍会随动作训练变化。表示漂移是否造成预测问题尚未测明。
- utility/action 共用全局梯度裁剪，即使计算图隔离也可能共享裁剪系数；不能据此直接推断优化器更新同比缩小。
- ManiFeel 同时有 utility→FiLM 与 utility→query；FTP/VTLA 的接入不同，不能把一种 backbone 的消融结论直接外推到另一种。

现有结果没有支持通过增加 hypernet 规模解决问题。优先检查完整策略保持、utility 的增量价值与任务间得失；数据边界见[结果](results.md)。

## 优先验证同一组 Teacher 残差对照

| 对照 | 条件残差 | utility |
| --- | --- | --- |
| R0 | context-only attention，无 FiLM | 无 |
| R1 | context + utility-query，无 FiLM | 原固定 Teacher 标签 |
| Rshuffle（第三名额） | 与 R1 相同 | task 内整向量固定打乱 |

三者继承同一 Teacher E50 EMA encoder、normalizer、U-Net；使用同一公共初始化、样本顺序与动作更新预算。优先 R0/R1 成对，资源允许再做 Rshuffle。

条件形式为 `c = z + W_out h(tokens, query)`。`W_out` 的权重和 bias 全零初始化；残差相加之后不新增 LayerNorm。R0 query 为 `z`，R1 为 `z + query_projection(stop_grad(u_hat))`，保留原 detach 约定。

验收先证明初始化时同观测、同扩散噪声下的完整采样动作与 Teacher 一致，checkpoint 恢复后也一致；再检查新层的 optimizer、EMA、保存和梯度路径。三者共同采用 action/utility 分组裁剪，不能单独把它解释为 utility 的收益。

固定 E200 为开发比较点、E400 复核，不逐任务挑 epoch；同时报告 Teacher 成功→失败与失败→成功。R1 优于 R0 且优于 Rshuffle，才支持这套结构中正确 utility 的增量价值。只有能力保持而没有新增成功，不称为方法提升。

精确 batch、protocol clock、冻结/解冻、梯度与停止条件以[完整训练规格](archive/reports/architecture_next_steps.md)为准。该文件也说明现有消融未齐时如何安排优先级。

## Tabero 与 FTP 分开处理

Tabero 的直接证据涉及动作块切换时目标力下降、反馈状态与开度不协调及掉落；固定旧 utility/FiLM 没有可靠恢复。下一步候选是相邻窗口对同一未来绝对时刻的 force/aperture 一致性，并配同预算、权重零的对照，保留合法释放。不能直接用提高力或平滑 FiLM 代替验证。

FTP/VTLA 保留原生 Teacher 路径，优先比较同预算 action-LoRA-only 对照；不能照搬 DP 未继承 actor 的解释。颜色、视图等输入协议统一修正，不能按成绩选择 RGB/BGR。

追溯依据：[架构审计](archive/reports/architecture_review_agent.md)、[轨迹审计](archive/reports/trajectory_review_agent.md)、[跨 benchmark 审计](archive/reports/cross_benchmark_review_agent.md)、[失效归因](archive/reports/failure_attribution_and_fixes.md)。

## H200 已实现的候选（2026-11-13 同步）

已合并 `C_teacher_residual`：继承 Teacher U-Net，`c = z + w_out(h)`，`w_out` 权重和 bias 为零，残差后不加 LayerNorm；保留 C 的 utility-query、detach 和 global clip1。另有可恢复的流式 mmap 缓存、Teacher 完整采样一致性验证、DDP 等更新训练及 portable raw/EMA 检查。

原 H200 预检日志记录了初始化完整采样、全状态恢复和便携推理通过；这是既有实现的验证证据，不是本次目录同步重跑 GPU 的结果。该候选**没有**实现成对 R0、Rshuffle 或 action/utility 分组裁剪，尚不能回答上述 utility 增量问题。代码来源及保留的运行快照见[同步记录](archive/operations/h200_source_merge_20261113.md)和[详细开发日志](archive/logs/AdaViP/2026-11-12-c-teacher-residual.md)。
