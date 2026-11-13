# E500 EMA：保留env10，每任务补90条

用户要求：“E500每个task补跑90条吧做成完整数据”。六任务统一E500 EMA；保留2026-11-08选型中环境seed1000000–1000009的所有首次有效结果，新增1000010–1000099，每任务90条，共新增540条。合并后600条，各任务env100。

原E500六任务成功数：insert_hole3、insert_tube9、lift_bottle6、lift_can2、pull_out_key8、put_bottle_in_shelf2；共30/60=50.00%。已核对六个结果文件、种子集合、checkpoint路径、EMA、逐条原始日志。原结果保留在原目录，并复制到本轮`imported_env10/`，没有重跑或覆盖。

运行目录：`/data/wangzihao/outputs/univtac_dp_uvip_e500_env100_20261109`。

- `REPORT.md`、`summary.csv`分别列原env10、新增env90、合并env100；完整分母达到100/任务后才显示env100成功率。
- `protocol.json`记录复用来源、种子列表、checkpoint与进程安排。原env10参与了checkpoint选择，合并env100不是完全独立的验证样本，新增env90单独汇总。
- `results/E0500/`保留首次有效成功/失败、原始日志和GPU来源；基础设施错误只补缺失seed，有效失败不重跑。
- `source`沿用上一轮冻结快照；实际路径在protocol中。demo、六传感器、H16、执行8步、100步去噪、初始化seed0，无额外diffusion seed覆盖。lift_bottle动作上限500，其余任务300。
- 正常情况下每任务新增90条在一个进程内连续运行；与原env10属于两次启动，进程分段如实记录。
- `coordinator.py`从已验证的上一轮队列派生，只调整条数和汇总；保留空闲GPU检测、后台独立进程、重启恢复、首次有效结果去重与异常日志。`prepare.py`可审阅导入过程。

启动前检查：六任务原60条全部可追溯；每任务缺失集合精确等于1000010–1000099；模拟启动检查确认命令`--start_seed 1000010 --max_seed 1000099 --total_num 90`，无diffusion seed覆盖。初始状态为原60条已完成、新增0/540。

2026-11-09 02:02 UTC独立后台启动，coordinator PID2250666。空闲GPU4、6、7均为RTX3090/24GB，启动前2MiB、0%利用率。首批insert_hole→GPU4/PID2250722，insert_tube→GPU6/PID2250728，lift_bottle→GPU7/PID2250735；其余三个任务等待空闲卡接续。未修改其他GPU上的工作。

已在`/root/Project/UVIP/docs/archive/reports/Rollout_results_summary.md`的UniVTAC部分更新八epoch完成结果，以及E500补至env100的入口。当前600条结果待补跑结束；原env10的50.00%不充作env100结果。

## 08:08 UTC后：GPU迁移与DP对照

用户要求使用新空闲卡，并在REPORT加入DP对照。检查时已完成420/600有效条数：insert_hole16/100、insert_tube94/100、lift_bottle41/100、pull_out_key71/100。lift_can与put_bottle_in_shelf仍只有原env10；其新进程分别卡在GPU5的显存分配错误及GPU1的渲染错误循环，尚未加载策略。原监控只判断日志是否更新，持续错误日志导致其未检测到无进展；已如实修复。

停止并保留两组失败初始化的日志，保留全部420条有效结果，使用空闲GPU2、7继续两任务剩余seed1000010–1000099。GPU2、7启动前均为RTX3090/24GB、2MiB/0%。只终止本队列已核实PID/start_ticks的错误进程，其他任务未变更。旧日志未删除。

新增监控：连续显存/渲染错误且超过120秒无有效条数推进时恢复；策略初始化超过15分钟或加载后45分钟无新有效episode时恢复。检查日志使用有界首尾读取，已确认无模型加载的两个旧错误日志不再反复全文扫描。验证了错误循环、正常短初始化、初始化超时、正常新增episode、45分钟无进展等分支。

REPORT的DP对照来自历史180个十条批次，逐文件复算三组各env100的均值/样本标准差，与既有汇总一致：Avg32.83%±0.33；证据保存为`dp_baseline.json`，另生成`comparison.csv`。对照表只对完成env100的任务计算差值；未完成项及总Avg留空。注明两轮环境seed、进程分批、策略RNG不同，是描述性对照。修改了生成REPORT的coordinator，自动刷新不会抹掉新增对照。
