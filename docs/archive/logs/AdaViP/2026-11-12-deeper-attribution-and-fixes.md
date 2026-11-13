# 深入归因、候选保护及下一批固定诊断

用户要求更详细归因并给出改进建议。本机8张3090中GPU2约4MiB/0%空闲，其他卡约20–24GiB占用；使用自动队列，只评测，不触碰H200。

主文档：[failure_attribution_and_fixes.md](../../reports/failure_attribution_and_fixes.md)。输出：`/data/wangzihao/outputs/uvip_attribution_20261112`。

完成：

- 三对已保存的Student观测（72/80、104/112、112/120）×对应旧/新完整扩散RNG，比较full、utility整体保持、utility→FiLM保持、utility→query保持、context→FiLM保持、FiLM关闭。12个full重复及24个旧状态路径identity检查全部逐位通过。五个预先确定的掉落案例均主要跟随新观测；保持旧utility没有消除低力。该结果不支持优先以utility时间平滑作为修复。
- 失误时刻关FiLM在4/5处恢复较高预测力，utility零效果不均一；firm语言均提高预测力，但不是Gentle改进。原Teacher同状态在4/5处更高，索引5则可在约20N稳定抓持，强调过渡状态而非力值绝对大小。
- 全部9对FTP丢失成功视频已有CPU抽帧；检查近终帧发现多条仍夹持、未像Teacher落桌，不能概括成未抓住。视频拼接原尺寸960×320，实际相机位于x=160..800，抽取640×320的head+wrist；不把RGB抽帧当精确姿态测量。
- task8固定10-env原控制器3/10，保护4/10；共同成功1条、新增3条、丢失2条，尚无稳健改善证据。保护为`min(native d_cmd, clamp(policy d_pred,0,.04))`，只限制力反馈的额外张开，不调kp/k/阈值、不改模型。原律和保护律逐帧复算通过，检查文件guard_validation_t8.json。所有物理记录按active截断；仍报告渲染差异。

在运行／预先固定的后续：

- task5相同full/no_extra_open各10-env，检查成功率及力；不会根据结果再改保护参数。
- 路径细分：三对观测的失误时刻保持完整FiLM系数、保持整个context，以及分别换回上一时刻front/wrist/marker/state输入。仅27次批量推理，全部10环境保留；混合输入作为局部反事实，不称真实物理状态。
- FTP只固定1000006（超时近终态）和1000012（显式滑移早停）两个历史丢失成功seed，Teacher/Student各一条，共4条。原生RGB和动作协议，单独隔离策略RNG13；每10次推理保存输入和RNG，逐动作记录物体高度、竖直对齐、inhand位移。可能不重现旧结局，禁止换seed。

持久执行：gpu_queue.py最多使用8张空闲卡；extend_queue_once.py等待当前批次完成并释放锁后只追加一次上述细分和FTP作业，防止双协调器；summarize_results.py --watch自动更新LIVE_FINDINGS.md及attribution_summary.json。初始manifest和代码hash、扩展前manifest及扩展hash分别保留。任何失败阻断依赖并保留日志，未完成结果不伪装为完成。

改进建议分层：当前不推荐简单提高握力、改firm、扫checkpoint或只平滑utility。优先验证抓持阶段的跨块力—开度一致性、保留Teacher actor及零初始化条件残差、适度约束FiLM与其动作敏感度；标签position/force/padding实际贡献尚需审计，不因系数直接认定谁主导。训练项仅为后续方案建议，没有提交训练。
