# 定点错误诊断自动队列

用户明确授权：不知道哪张卡会空闲，将需要做的诊断排队，卡空出来就运行。延续本机只评测、不操作H200、不训练、不大规模搜索的范围。

输出目录：`/data/wangzihao/outputs/uvip_targeted_debug_20261111`。

- FTP：lift_can / insert_tube / insert_hole，分别只使用正式评测保存的一条初始观测。原生wrapper；固定噪声13/29；Teacher、LoRA-only、FiLM-only、full、full重复、utility置零。对比RGB/BGR，并在有真实腕相机的两任务上测试去腕相机。原始Teacher重建与full重复是硬检查。仅推理敏感度，不宣称SR或接触阶段因果。
- Tabero：Gentle task8/task5，每个任务Stage1 E150与Stage2 E200各重放HDF5索引0..9，共40条。seed11、policy_seed0、原生10-env/300step；和正式batch00的初始物理状态及prompt逐项核对。只在复制的原生评测入口增加读数，原目录及模型均不改。补录机器人关节/连杆位姿、所有刚体root_state和原有控制器力；不是目标物体专属接触力。物理读数对应最后apply_actions子步、最终物理积分前；记录此时序限制。
- 捕获策略决策0、40..120间隔8、144、200、248步的原始观测与推理RNG；同状态重放只取0/64/80/96，保留整批推理以维持数值路径，仅汇总原episode仍active的样本。比较Teacher/full/full重复/utility置零/FiLM关闭/firm语言替换；恢复原TF32设置，核验原动作重建。
- 模型代码快照独立保存；Tabero model.py和uvip.py与正式评测源逐字一致。脚本、manifest与模型源码hash另存。新诊断不修改主结果表。
- `gpu_queue.py`后台独立进程每30秒检查GPU；连续两次显存占用<512MiB、可用>=18000MiB且利用率<10%，并启动前再次检查。用户随后取消两卡限制，可使用全部8张空闲卡；每项最多2小时。只可能终止自己创建的超时进程组，不触碰其他任务。
- FTP先lift_can通过再放行另两项；Tabero先task8 Stage1捕获通过再放行其余捕获；重放依赖对应两次捕获成功。不盲重试，失败阻断依赖。队列重启若发现旧running记录会拒绝重复启动，要求先核实旧进程。
- 队列生成`status.json`和`QUEUE_REPORT.md`，后者自动汇总已完成结果；根目录analysis.md与failure_analysis.md已添加入口。报告的自动数值摘要不替代后续物理事件复核。

验证：CPU队列测试覆盖空闲判定边界、并发上限、成功依赖、失败阻断、拒绝重复旧running作业；脚本编译和bash语法检查。真实GPU运行状态及runtime导入检查记录在输出目录，不能将CPU检查当GPU验证。

启动记录：2026-11-11 12:36 UTC，后台协调器PID2502288，独立session，已生成并持续刷新status.json及QUEUE_REPORT.md。启动时8张3090均占用约20–24GiB，9项全部pending，状态waiting_for_idle_gpu，没有启动新GPU作业。FTP与Tabero各自原生Python环境的模块导入/--help均退出0，捕获脚本参数检查通过，3项CPU队列测试通过；预检见preflight.json。固定前10初态包含task8的5条与task5的3条旧结果丢失成功配对，另含共同成功及其他结果，所有样本保留。
