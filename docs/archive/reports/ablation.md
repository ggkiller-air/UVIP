# ManiFeel 重新训练消融评测

**全部结果统一入口：** [All_results_summary.md](All_results_summary.md)（2026-11-13 13:25 UTC，175/306组有效消融结果），含主实验、完整学习曲线、逐任务表、机制证据和可下载CSV；下方保留历史进展。

2026-11-12。用户已授权测试[ModelScope B–F checkpoint](https://www.modelscope.cn/models/ggkiller/UVIP/tree/master/ManiFeel/ablation)，直连下载、使用空闲3090。本机只做推理评测，不训练、不访问H200。详细队列与结果见 [REPORT.md](/data/wangzihao/outputs/manifeel_ablation_20261112/REPORT.md)。

## 2026-11-13 13:14 UTC：持续运行，E完成，D/F缺项恢复

已完成174/306组、17400条，34/34 checkpoint下载并校验完成；当前GPU0/2运行，其余GPU仍被其他任务占用。不是没有实验可跑。

共同E400：Full420/900(46.67%)；B400/900(44.44%)；C421/900(46.78%)；E402/900(44.67%)。Full−E=+2.00pp，固定任务内配对bootstrap95%区间约[-1.22,+5.11]pp，单训练seed，不支持宣称稳健增益。

F完成8/9任务，缺power_plug。只在同8任务上比较：Full400/800(50.00%)，F337/800(42.125%)，Full多63条(+7.875pp)，八项均更高。不得写成完整九任务平均；早期E20/E50/E100的F并不低于Full，因此这不是跨训练时点的一致结论。打乱标签的损害也不能单独替代Full对无utility的增益证据。

学习曲线中C在E200为414/900(46.00%)，Full402/900(44.67%)，E398/900(44.22%)，B394/900(43.78%)。FiLM缺乏平均收益支持不是仅E400一个点的现象，但尚不能断言所有时点/seed等效。

发现D E400首个peg预检，以及F E400 power_plug均在policy.to(device)阶段CUDA OOM退出，没有evaluation/rollout_metrics，没有有效episode成绩。D整组被预检规则阻塞，不能当成D性能为零。已启动安全恢复：让当前两个worker正常结束，短暂禁止新启动，然后保留原失败目录，在attempt1用完全相同checkpoint/seed/env100做一次有界重试；优先补共同E400。D首项通过后解锁后续任务。恢复状态见[recovery_status.json](/data/wangzihao/outputs/manifeel_ablation_20261112/recovery_status.json)。没有中断有效rollout或其他进程。

## 2026-11-12 11:31 UTC：第一批完整结果与论文判断

当前完成18/306组（1800条）：共同E400的B/C各九任务已完成；E在跑，D/F未完成。34个checkpoint下载和散列校验全部完成。只有GPU2实际可用，其余卡有其他进程；未抢占。

| 对照 | 成功/900 | 成功率 | Full减该对照 | 固定任务内配对bootstrap95%区间 |
| --- | --- | --- | --- | --- |
| Full E400 | 420 | 46.67% | — | — |
| B：无utility | 400 | 44.44% | +2.22pp | −0.67～+5.11pp |
| C：无FiLM | 421 | 46.78% | −0.11pp | −3.11～+2.89pp |
| Stage1 E50 | 377 | 41.89% | +4.78pp | +1.22～+8.33pp |

这些区间只反映固定九任务内初态抽样，不包含训练seed变化、任务抽样及checkpoint选型的不确定性。Full/B只有Full成功98条、只有B成功78条；Full/C为96/97，任务级有升有降。不能将不显著解释为等效，或用推理关闭FiLM的强退步抵消重新训练C的结果。

**目前的判断：整体Stage2有收益，但“utility与hypernet两项核心设计均带来增益”还不成立。** 无FiLM保留全部平均收益；utility只有较小、尚不稳定的差值。之前51.33%为逐任务选epoch组合，不能用它对照此处统一E400消融。Full E400的公平对照就是46.67%。

最有信息价值的剩余工作是当前共同E400的D/E/F，不需要先等所有306组结束：

- F（打乱utility监督）检验标签与状态的正确对应是否有用；与Full结构相同，但仍仅单训练seed。
- E（无utility且无FiLM）检验当前收益是否主要来自新融合、重训等共有变化；E若接近Full，核心方法贡献必须收缩。
- D（无utility query）与C一起定位utility主要作用路径。若C保持而D下降，更支持query路径，并不支持FiLM不可缺少。

第二层验证应优先固定共同E200（已有Full同协议数据），看结论是否只属于E400；之后对最终有区分力的少数组合用**预先固定的新环境/策略seed**做九任务验证。新评测seed不能替代新训练seed；真正的训练稳健性仍需H200端至少若干独立训练重复，本机不提交训练。现有学习曲线清单保留，未加checkpoint/参数搜索；其余epoch不是论文成立的必需前置条件。

停止或改写论文主张的条件：如果完整E400及共同第二时点、独立评测批次均显示E/F不弱于Full，则当前数据不足以支持utility机制的性能贡献，应撤回原双模块增益叙事；如果只有FiLM无收益而正确utility在query路径有效，应简化设计和贡献，而不是继续找FiLM获胜的seed。当前还不能在D/E/F缺失时宣布整个方法无效，也不能宣布文章已经有足够证据。

[配对复算数据](/data/wangzihao/outputs/manifeel_ablation_20261112/evidence_audit.json) · [脚本](/data/wangzihao/outputs/manifeel_ablation_20261112/evidence_audit.py)。首批45组共同E400尚余27组；按目前一张卡和已观察耗时，粗估还需7–10小时，资源变化可能延长。

## 固定范围

| ID | 目录 | 训练消融 | 已上传epoch |
| --- | --- | --- | --- |
| B | no_utility | 移除utility预测/监督/条件；保留context FiLM与context query | 20/50/100/200/300/400/500 |
| C | no_film | 移除FiLM；保留utility与utility query | 20/50/100/200/300/400；500尚缺 |
| D | no_utility_query | query只用context；utility与utility FiLM保留 | 20/50/100/200/300/400/500 |
| E | no_utility_no_film | 移除utility和FiLM；保留context query attention | 20/50/100/200/300/400/500 |
| F | shuffled_utility | 完整结构；监督换成固定task内整向量打乱 | 20/50/100/200/300/400/500 |

共34个checkpoint，约159.11GiB。已固定远端revision和逐文件SHA256；并行两路直连下载。初始磁盘494GiB可用，无需删文件；保留100GiB余量。仅检查完成标记与大小/散列通过的文件，`.part`绝不进入评测。缺失C E500不拿latest替代。

先跑共同E400的45组九任务对照，再补其他固定epoch的学习曲线；总306组、30600条env100。既有同协议完整模型E400单checkpoint为对照，不用主表逐任务选epoch的组合。多个epoch结果保留，不分别挑每种消融的最高值证明模块作用。

## 评测口径与启动条件

- ManiFeel用已有验证过的env100并行运行环境；环境/独立策略seed均100001，500控制步、EMA、H16/To2/Ta8/DDPM100、完整输入、不录像。成功率采用官方`test/mean_score`并核对逐环境记录。
- 每组开始前核对同任务历史Stage1 env100初始物理状态与传感器，要求逐位一致。不同env数量不能当作同一批轨迹。
- 每个消融结构先完成一组真实env100并通过严格加载、初态与计分验证，才展开该结构其他任务。保留所有有效失败，不换seed。
- B/E跳过utility-only第一epoch；保存global_step按原Full protocol clock计入跳过槽位。比较同时说明这一训练预算差别，不把epoch400内部保存`epoch=401`误当错checkpoint。
- 用户补推送后已核对commit `367317d7d9260a16ddd71e6d44838c3fe0bc2ae8`；该commit的130个训练相关Python文件按训练时算法计算SHA256，与checkpoint记录**完全一致**。B/C/D/E E400实际EMA严格加载通过；两项结构/打乱标签检查通过。已写入`SOURCE_READY.json`，解除代码等待，GPU空闲及先行诊断完成后自动评测。F下载完成后按相同严格加载和训练契约检查进入预检。
- 旧失效诊断队列优先完成，随后新队列可使用0–7所有空闲GPU；不抢占他人进程。每卡一个worker，启动前重新检查显存和利用率。

[协议](/data/wangzihao/outputs/manifeel_ablation_20261112/protocol.json) · [下载日志](/data/wangzihao/outputs/manifeel_ablation_20261112/download.log) · [远端清单](/data/wangzihao/outputs/manifeel_ablation_20261112/remote_listing.json)。尚无完成评测时不填写成功率。
