# UniVTAC DP+UViP 八个 checkpoint，env10

用户于2026-11-08指定“全测，env10”。评测新下载的E20、E50、E100、E200、E300、E400、E500、E600 EMA；六任务各10条，共48组/480条。固定环境seed1000000–1000009，每seed一条。本轮用于checkpoint选择，覆盖默认env100条数；不自动扩展到env100或追加DP Stage1。

运行目录：`/data/wangzihao/outputs/univtac_dp_uvip_all_env10_20261108`。

- `REPORT.md`、`summary.csv`：每epoch/每任务实时结果。
- `protocol.json`：完整协议；原生demo、六传感器、H16、执行8步、100步去噪、模型初始化seed0，无额外diffusion seed覆盖。
- `results/E*/任务.json`：保留每seed首次有效成功或失败。
- `runs/E*/任务/attempt*/worker.log`、`native/`：每次启动日志、原生结果和视频。
- `coordinator.py`、`coordinator.pid`、`queue.log`、`status.json`：独立后台队列，自动使用空闲GPU；恢复仅补缺失seed，最多三次启动；有效失败不重测。相同seed进程内基础设施错误最多再试一次，seed列表不外扩。
- `source/`：本轮代码快照；资产与环境依赖链接到已有安装。快照评测入口只新增输出路径环境变量，未改成功、早停或动作上限。

部署入口原先只支持旧Stage2的Teacher完整config格式，并总是构造普通Stage2Policy。本次增加L1 Teacher的architecture/tasks契约校验，按architecture构造L1Stage2Policy，保留旧分支及strict=True权重加载、utility RMS契约校验。源文件：`policy/multitask_dp/deploy_policy.py`。不计算checkpoint文件哈希。

启动前E20 EMA已在CPU通过真实部署入口的严格权重加载，并用完整输入验证输出为有限的[1,8,8]动作；结果见`preflight.json`。后台调度与快照脚本编译通过，八个文件均存在，48组/480条清单检查通过。

2026-11-08 11:42 UTC启动，coordinator PID2142898；首组E20 insert_hole在空闲GPU1（RTX3090，24GB，启动前3MiB/0%）上运行，worker PID2142957。其余GPU当时忙碌，FTP-1+UViP仍在GPU0、GPU2运行。首条实际仿真有效完成后队列允许扩展到其他空闲卡。原有FTP队列未修改。

入口已添加到`/root/Project/UVIP/docs/archive/reports/Rollout_results_summary.md`的UniVTAC部分。历史DP Stage1已有1800条结果，但不是本轮相同环境seed；本轮选型结果不得写成已完成的env100正式验证。

启动后检查：八个checkpoint的policy_config均与本地E300 Teacher完整config一致，Teacher protocol_id一致，EMA键名/形状一致，记录于`checkpoint_metadata_checks.json`。队列结果恢复测试通过（有效失败不被后续成功覆盖、错误不计有效条数、不补其他seed、重复恢复幂等），见`queue_checks.json`。首条实际仿真已正常落盘，已自动推进至下一seed，首条期间无rollout异常；队列已解除首条预检限制，可自动使用其他空闲GPU。
