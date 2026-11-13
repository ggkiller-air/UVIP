# ManiFeel L1+UViP analysis

**全部结果统一入口（2026-11-13 13:25 UTC快照）：** [All_results_summary.md](All_results_summary.md)，汇总三benchmark主结果、175/306组训练消融、逐任务/epoch、机制研究与失败归因。下方按日期保留历史进展；最新训练建议以总览第8节为准。

**2026-11-13最新：** 消融已完成174/306组。E400 E无utility/FiLM=44.67%，Full=46.67%；F已完成8项同子集337/800，Full400/800。D首项与F缺项为启动OOM、没有成绩，已安排保留日志的同配置恢复。详见 [ablation.md](ablation.md) 顶部及实时报告。

**2026-11-12 三agent架构审计：** 已复查1600条、80万帧轨迹，定位任务得失、后程完成差异及ball原生成功判据的语义限制。推荐Teacher完整策略保留的context/utility-query残差配对方案，精确H200训练规格见 [architecture_next_steps.md](architecture_next_steps.md)，未提交训练。

**最新论文证据判断（2026-11-12 11:31 UTC）：** 训练消融B/C各九任务env100完成：Full46.67%、无utility44.44%、无FiLM46.78%。当前不支持FiLM提升平均性能，utility收益尚弱；D/E/F待完成，不能预先宣布文章成立。公平比较使用统一E400，不与51.33%的逐任务epoch组合混用。详细统计和后续判定条件见 [ablation.md](ablation.md)。

**详细归因与改进建议入口：** [failure_attribution_and_fixes.md](failure_attribution_and_fixes.md)。新增固定观测×噪声实验表明，5个掉落案例的低力主要跟随新观测，保持旧utility未消除；完整FiLM系数保持未恢复低力转折，context保持恢复4/5处；两个任务的控制器保护均未证明可靠改善。已补成功与力联合曲线及Soft/Gentle解释边界。新增队列与完成结果分别见[执行报告](/data/wangzihao/outputs/uvip_attribution_20261112/QUEUE_REPORT.md)、[自动更新的归因结果](/data/wangzihao/outputs/uvip_attribution_20261112/LIVE_FINDINGS.md)。候选改进尚未完成验证时不写成有效结论。

**2026-11-12 进展：** 已有实际掉落过程证据。旧Tabero主实验task8的23条丢失成功均出现“动作块切换时预测力下降、控制器开度增大、持续接触丢失”；新捕获5条对应类型失败均先抬起后掉落。第一批7/9完成，两项历史重放数值校验失败；保留失败并新增固定计算设置的同状态检查，不混为原实验完成。详见[本轮结果、曲线与限制](../logs/AdaViP/2026-11-12-targeted-debug-results.md)和[自动队列报告](/data/wangzihao/outputs/uvip_targeted_debug_20261111/QUEUE_REPORT.md)。

**2026-11-11 自动排队入口：** 用户已授权空闲卡出现后自动执行本机定点诊断。9项作业（FTP三项同输入分路检查、Tabero四项10-env轨迹捕获及两项同状态重放），可使用全部8张空闲卡，按任务依赖并发，不训练、不扫参。GPU进展与完成结果自动更新到 [诊断队列报告](/data/wangzihao/outputs/uvip_targeted_debug_20261111/QUEUE_REPORT.md)，机器状态见 [status.json](/data/wangzihao/outputs/uvip_targeted_debug_20261111/status.json)。错误原因的已知证据和解释边界见 [failure_analysis.md](failure_analysis.md)。下文“未启动新rollout”指此前离线审计阶段；实时执行状态以队列报告为准。

**2026-11-12 训练消融评测：** 用户已提供ModelScope上的B–F训练完成checkpoint，正在直连下载并排队env100配对评测；新推送367317d与checkpoint训练源码散列完全匹配，代码等待已解除；详见 [ablation.md](ablation.md)。当前有34个checkpoint，no_film E500未上传，先比较共同E400。

启动日期：2026-11-09。用户授权在本机空闲3090上按优先级开展分析；本轮只评测现有模型，不启动训练。训练消融待用户与H200端确认。主实验汇总仍见 [Rollout_results_summary.md](Rollout_results_summary.md)。

**2026-11-11研究重点更新：先解释失败，再决定实验。** 老师要求分析FTP-1未提升、lift_can下降、Tabero DP Gentle退步及力偏大的原因。已有结果与代码的定点复核已整理至 [跨框架错误分析](failure_analysis.md)：FTP退步集中4cm罐；Tabero Gentle净损失31/43来自task8/5，接触建立时间相近但持续性下降；共同成功初态子集的握力上升仍存在。还核实FTP训练／部署输入差异、DP新actor带来的对照混杂、utility损失与低力要求的差别。当前尚不能把这些现象归因到某个模块；未启动新训练、rollout或扫参。下文两轮ManiFeel研究继续作为局部证据保留，不作为跨框架普适性的证明。

**最新状态（2026-11-10）：两轮均已完成。** 第一轮75组/750条；第二轮30/30项（90条既有seed复评捕获、9项同状态重放、120条区域干预），无执行失败。第二轮已获得utility→FiLM/query→融合→动作的同状态响应证据，以及螺母任务中近/远目标干预的不同后果。最终解释和复核见文末“第二轮最终结果”；前文“初查”“首批”保留为历史阶段记录。

## 固定方案与优先级

当前模型固定为 **L1 E50 Teacher对应的Stage2 E400 EMA**，统一用于三个任务；不采用逐任务挑选checkpoint。任务为 `nut_bolt_assembly`、`peg_reorientation`、`peg_insertion`，分别覆盖已有提升、接近持平和退步情形；任务选择依据已有开发结果，本轮作为探索性分析。

| 优先级 | 实验 | 操作与问题 |
| --- | --- | --- |
| P0 | 无干预完整模型＋独立校准 | 验证记录代码不改变原生conditioning；建立同初态对照和独立均值 |
| P1 | utility_mean | 固定utility为每任务校准均值，同时进入FiLM context和attention query；检验样本相关utility的推理作用 |
| P1 | film_mean | 用校准均值替换五路Δγ/β，其他路径不变；检验动态调制 |
| P1 | film_off | 设置Δγ=β=0，即恒等映射；检验调制分支的推理作用 |
| P2 | film_scale025 / film_scale050 | 使用x′=x+α(Δγ·x+β)，α=0.25/0.5；复用full和film_off作为α=1/0端点 |
| P3 | utility_film_mean / utility_query_mean | 分别只固定utility→FiLM或utility→query，分辨两条路径的作用 |
| 同步 | 曲线、模态attention、行为轨迹 | 所有运行保存逐决策utility、五路FiLM参数及幅度、四head×七token的attention；原始逐步动作、几何状态及成功时刻同步保存 |

## 样本、配对与校准

- 首轮每批 **env10**、500控制步，沿用H16/To2/Ta8/DDPM100、完整输入、EMA、保存的normalizer及Stage2匹配的语言embedding。环境数固定，不能把env10与既有env100视作相同轨迹。
- 每任务独立校准批次seed **910000**，共30条。校准使用完整模型的轨迹，先对每条轨迹首次成功前的决策取均值，再对10条轨迹等权平均；失败轨迹保留。它是独立rollout校准，不称为留出演示集。
- 评测批次seeds **910101/910102/910103**，每seed10条；每任务、每模式30条。环境seed和独立策略RNG seed使用同一整数。8种模式×3任务×3批×10条=720条评测；加30条校准，共 **75组 / 750条**。
- 每个干预批次启动前与同任务、同seed的full基线逐位核对初始物理状态和初始传感器；检查实际utility与FiLM替换值。校准数据不取自被评测批次。
- 成功率使用官方 `test/mean_score`，与逐步成功判据及每环境最大reward交叉检查。报告配对新增/丢失成功数；区间仅描述固定三个评测批次中的环境抽样，不包含训练seed方差。
- GPU首次检查：1/2/7各2MiB、0%利用率；0/3/4/5/6有其他任务。最多3个worker，仅在1/2/7空闲时启动，不中断其他任务。首个真实校准批次通过后才扩展并行。
- 有效成功与失败都保留。只对没有完整结果的执行失败最多重试一次；初态不一致、干预检查失败等方法学错误直接停止对应依赖，不通过换seed修补。

## 记录与解释边界

当前实现为七个模态token的attention，不是空间attention map。记录采用独立Q/K重建，不改变原生 `need_weights=False` 的推理调用。γ/β作用为 `x′=(1+Δγ)x+β`；图中同时保留原特征范数和绝对/相对调制幅度，不能将相对幅度当成模态贡献百分比。

本轮utility是训练RMS归一化后的有符号Teacher损失差预测，不是物理因果utility。时间曲线先对齐控制步和真实成功时刻；没有核实物体—目标接触信号前，不把手指夹持信号或时间分段标成接触阶段。代表轨迹固定展示env0，不按成功或图形美观筛选。

推理干预不能替代重新训练的架构消融；性能下降可能包含分布偏移，未见下降也不证明训练时模块无用。当前只有一个训练seed、三个任务、每模式每任务30条，属于机制探索；不会据此宣称九任务平均改善或显著普适收益。预期走势不是结论，负结果同样记录。

离线utility预测准确性检查需要独立episode及对应Teacher标签；本轮暂不生成大规模K64标签，不把无专家动作的on-policy轨迹当作监督utility真值。该项待核实留出资产后单独安排。

## 完成后解读（2026-11-10）

本轮于2026-11-09 14:34:14 UTC全部完成：75组/750条，其中30条校准、720条评测；无失败任务、无重试。复核全部75组的trace有限性、原生conditioning一致性、实际干预值和计分一致性，63组干预全部通过初态/初始传感器逐位配对。

三个任务各30条，完整E400成功率为37.78%（34/90）；同时固定两条路径的utility降到28.89%（26/90，−8.89pp），固定FiLM降到11.11%（10/90，−26.67pp），关闭FiLM降到10.00%（9/90，−27.78pp）。本轮只含三个任务和新env10批次，不能与九任务51.33%的选型组合直接比较。

- **FiLM推理作用最清楚。** 螺母螺栓从18/30降到固定FiLM的4/30、关闭FiLM的1/30；重定向从13/30降到6/30、7/30。说明当前训练模型依赖该分支及其输入相关变化，但固定完整FiLM也移除了观测context的变化，不能把全部下降归因于utility。
- **样本相关utility有正向支持，主要来自螺母螺栓。** 该任务完整模型18/30，固定utility12/30；三个评测批次分别从8/5/5变为4/4/4。重定向13/30→11/30，插钉3/30→3/30；不足以声称所有任务均依赖utility。
- **强度曲线提供一致的补充证据。** α=0/0.25/0.5/1时三任务平均为10.00%/14.44%/18.89%/37.78%；单任务曲线不全部严格单调，尤其插钉基线只有3次成功，解释受低成功率限制。
- **两条utility路径均值得保留为训练消融对象。** 仅固定utility→FiLM或utility→query时，三任务平均都为34.44%（31/90），同时固定为28.89%。样本量较小，不能用这个差值宣称两路径存在已证实的协同机制或贡献可相加。

这些结果支持继续在ManiFeel做机制实验；H200端的无utility、无FiLM、静态FiLM等匹配重训仍有必要。当前推理干预只回答已训练模型的依赖，不能排除分布偏移，不能替代训练消融。条件bootstrap区间未覆盖训练方差、未做多重比较校正；个别零差值产生的退化[0,0]区间不构成等效性证明。

## 内部轨迹初查（第二轮前的历史记录，2026-11-10）

已对full模型三个任务各30条轨迹复算：只取首次成功前决策，失败轨迹保留全部决策，先逐episode统计再等权平均。结果保存在 [内部统计JSON](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/internal_trace_statistics.json)，由 [复算脚本](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/summarize_internal_traces.py)生成。

- utility预测与五路FiLM参数均有轨迹内变化，并非每任务固定常数。螺母螺栓五路FiLM参数的通道平均时间标准差约0.126–0.175；这些数值是内部参数描述，不是贡献度。
- 螺母螺栓四个attention head的平均归一化熵约0.897/0.954/0.920/0.953（均匀七token分布为1）；max probability>0.99的帧占比均为0。当前L1模型没有表现出旧HyperResNet那种近乎固定单模态饱和，不能把旧模型的机制结论直接迁移。
- 目前已完成的是“内部动态记录＋模块依赖干预”；尚未完成“同一状态下utility如何改变FiLM、融合和动作”的因果链分析。不同干预rollout会改变后续状态，不能将不同策略同一时间步的曲线差直接归因于utility。
- 下一项机制分析应固定同一观测和扩散采样噪声，分别干预utility两条路径，记录Δγ/β、融合表示、动作位移/旋转变化；再对齐经核实的接触事件或几何进展。当前trace未保存完整观测或足以重建动作的tokens/context，需要额外采集代表状态。现有曲线尚不能证明“接触后触觉接管”或“通过某种纠偏实现成功”。

## 运行与产物

- [固定协议](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/protocol.json)
- [代码快照指纹](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/source_manifest.json)
- [任务清单及进程状态](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/jobs.json)
- [队列日志](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/queue.log)
- [逐次运行目录](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs)

新增probe专项测试：10/10通过，覆盖attention重建、无干预conditioning/动作逐位一致、八种模式实际替换路径、校准排除成功后帧及episode等权。

首个真实校准批次已通过500步评测：记录前后conditioning逐位相同，全部trace有限，attention归一误差小于2e-7，官方成功率与逐步计分一致；校准成绩不放入评测表。首张曲线已生成并目视检查。

全仓测试初次412通过、2跳过、16失败；对失败项隔离被占用的默认GPU后复核，12通过、1个CUDA测试跳过，剩余3项是旧训练数据目录缺失（`pih_quan_June06`、`sorting_quan_Aug8`）导致的历史配置检查失败，不影响本轮模拟器入口。[测试记录](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/test_rerun.log)。

<!-- L1_ANALYSIS_LIVE_START -->
更新时间：2026-11-09T14:34:14Z。状态：**complete**；已完成 **75/75组，750/750条**（含独立校准）。

| 模式 | nut_bolt_assembly | peg_reorientation | peg_insertion | 三任务Avg |
| --- | --- | --- | --- | --- |
| full | 18/30（完成） | 13/30（完成） | 3/30（完成） | 37.78% |
| utility_mean | 12/30（完成） | 11/30（完成） | 3/30（完成） | 28.89% |
| film_mean | 4/30（完成） | 6/30（完成） | 0/30（完成） | 11.11% |
| film_off | 1/30（完成） | 7/30（完成） | 1/30（完成） | 10.00% |
| film_scale025 | 2/30（完成） | 11/30（完成） | 0/30（完成） | 14.44% |
| film_scale050 | 4/30（完成） | 11/30（完成） | 2/30（完成） | 18.89% |
| utility_film_mean | 15/30（完成） | 13/30（完成） | 3/30（完成） | 34.44% |
| utility_query_mean | 16/30（完成） | 11/30（完成） | 4/30（完成） | 34.44% |

完整三批完成后才计算每任务配对差及条件bootstrap区间；部分结果不填最终Avg。校准批次不计入该表。

| 任务 | 干预 vs full | ΔSR（pp） | 新增 / 丢失成功 | 条件95%区间（pp） |
| --- | --- | --- | --- | --- |
| nut_bolt_assembly | utility_mean | -20.00 | 1 / 7 | [-36.67, -3.33] |
| peg_reorientation | utility_mean | -6.67 | 2 / 4 | [-20.00, +6.67] |
| peg_insertion | utility_mean | +0.00 | 0 / 0 | [+0.00, +0.00] |
| nut_bolt_assembly | film_mean | -46.67 | 0 / 14 | [-63.33, -30.00] |
| peg_reorientation | film_mean | -23.33 | 3 / 10 | [-43.33, -3.33] |
| peg_insertion | film_mean | -10.00 | 0 / 3 | [-20.00, +0.00] |
| nut_bolt_assembly | film_off | -56.67 | 0 / 17 | [-73.33, -40.00] |
| peg_reorientation | film_off | -20.00 | 2 / 8 | [-40.00, -0.00] |
| peg_insertion | film_off | -6.67 | 1 / 3 | [-20.00, +3.33] |
| nut_bolt_assembly | film_scale025 | -53.33 | 0 / 16 | [-70.00, -36.67] |
| peg_reorientation | film_scale025 | -6.67 | 2 / 4 | [-23.33, +10.00] |
| peg_insertion | film_scale025 | -10.00 | 0 / 3 | [-20.00, +0.00] |
| nut_bolt_assembly | film_scale050 | -46.67 | 2 / 16 | [-66.67, -23.33] |
| peg_reorientation | film_scale050 | -6.67 | 4 / 6 | [-26.67, +13.33] |
| peg_insertion | film_scale050 | -3.33 | 1 / 2 | [-16.67, +6.67] |
| nut_bolt_assembly | utility_film_mean | -10.00 | 3 / 6 | [-30.00, +6.67] |
| peg_reorientation | utility_film_mean | +0.00 | 4 / 4 | [-16.67, +16.67] |
| peg_insertion | utility_film_mean | +0.00 | 0 / 0 | [+0.00, +0.00] |
| nut_bolt_assembly | utility_query_mean | -6.67 | 1 / 3 | [-20.00, +3.33] |
| peg_reorientation | utility_query_mean | -6.67 | 2 / 4 | [-20.00, +6.67] |
| peg_insertion | utility_query_mean | +3.33 | 1 / 0 | [+0.00, +10.00] |

区间按固定seed批次内的配对环境重采样；仅一个训练seed，未校正多个探索比较，不用于宣称训练消融显著性。

已生成的代表轨迹（固定env0，非择优；PNG/PDF）：
- nut_bolt_assembly / 910101：[utility、调制和attention曲线](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/nut_bolt_assembly_910101_full_attempt0/mechanism_env0.png) · [FiLM通道热图](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/nut_bolt_assembly_910101_full_attempt0/film_channels_env0.png)。
- peg_reorientation / 910101：[utility、调制和attention曲线](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/peg_reorientation_910101_full_attempt0/mechanism_env0.png) · [FiLM通道热图](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/peg_reorientation_910101_full_attempt0/film_channels_env0.png)。
- peg_insertion / 910101：[utility、调制和attention曲线](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/peg_insertion_910101_full_attempt0/mechanism_env0.png) · [FiLM通道热图](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/peg_insertion_910101_full_attempt0/film_channels_env0.png)。
- nut_bolt_assembly / 910102：[utility、调制和attention曲线](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/nut_bolt_assembly_910102_full_attempt0/mechanism_env0.png) · [FiLM通道热图](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/nut_bolt_assembly_910102_full_attempt0/film_channels_env0.png)。
- peg_reorientation / 910102：[utility、调制和attention曲线](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/peg_reorientation_910102_full_attempt0/mechanism_env0.png) · [FiLM通道热图](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/peg_reorientation_910102_full_attempt0/film_channels_env0.png)。
- peg_insertion / 910102：[utility、调制和attention曲线](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/peg_insertion_910102_full_attempt0/mechanism_env0.png) · [FiLM通道热图](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/peg_insertion_910102_full_attempt0/film_channels_env0.png)。
- nut_bolt_assembly / 910103：[utility、调制和attention曲线](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/nut_bolt_assembly_910103_full_attempt0/mechanism_env0.png) · [FiLM通道热图](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/nut_bolt_assembly_910103_full_attempt0/film_channels_env0.png)。
- peg_reorientation / 910103：[utility、调制和attention曲线](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/peg_reorientation_910103_full_attempt0/mechanism_env0.png) · [FiLM通道热图](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/peg_reorientation_910103_full_attempt0/film_channels_env0.png)。
- peg_insertion / 910103：[utility、调制和attention曲线](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/peg_insertion_910103_full_attempt0/mechanism_env0.png) · [FiLM通道热图](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/runs/peg_insertion_910103_full_attempt0/film_channels_env0.png)。

[调制强度—成功率曲线](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/film_strength.png)。

[逐批CSV](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/summary.csv) · [配对统计](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/paired_statistics.json) · [实时状态](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/status.json) · [绘图日志](/data/wangzihao/outputs/manifeel_l1_analysis_20261109/report.log)。
<!-- L1_ANALYSIS_LIVE_END -->

<!-- L1_MECHANISMS_LIVE_START -->
# ManiFeel机制研究运行报告

更新时间：2026-11-10T03:13:23Z；状态：complete。完成30/30项：捕获9/9，重放9/9，区域干预12/12。

捕获90条既有seed复评（不算新独立评测）；区域干预120条。重放固定同一观测、完整10环境batch及噪声13/29。近目标指keypoint距离≤成功阈值+5mm；门控排除已成功轨迹。

| 螺母装配策略 | 已完成条数 | 成功数 | 触发episode | 干预决策 / 成功前决策 |
| --- | --- | --- | --- | --- |
| full | 30/30 | 18 | 0 | 0 / 1741 |
| utility_mean_near | 30/30 | 19 | 21 | 846 / 1743 |
| utility_mean_far | 30/30 | 12 | 30 | 1046 / 1773 |
| film_mean_near | 30/30 | 17 | 21 | 886 / 1783 |
| film_mean_far | 30/30 | 4 | 30 | 1618 / 1857 |

当前作业：

[几何分析](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/geometry/REPORT.md) · [重放机制汇总](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/replay_summary/REPORT.md) · [任务状态](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/jobs.json) · [协议](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/protocol.json)。

同状态动作变化是模型敏感度，不等同真实物体运动；区域干预不是接触干预。不同策略进入区域的概率会变化，不能把近/远区效果相加成贡献率。
<!-- L1_MECHANISMS_LIVE_END -->

## 机制研究第二轮：固定状态重放与几何区域干预（2026-11-10）

用户授权自主开展机制研究并并行分工。本机仍仅评测，使用空闲GPU0/4/7；不启动H200训练。由三个子任务分别实现同状态动作重放、独立核验任务几何、审查实验并汇总内部链条。

1. **优先：同状态、同噪声反事实。** 在原三个任务、三个评测批次上重新运行完整E400并保存原始观测、采样前generator状态、原始动作及决策前几何；固定9个决策索引0/8/16/24/32/40/48/56/62，每次保留完整10环境。相同捕获观测用相同DDPM100噪声13/29重放完整模型、utility两路径各自/共同固定、FiLM固定/关闭、同区域utility交换。保存utility→FiLM/query→attention/conditioning→动作的中间变化；full-repeat必须逐位一致，跨GPU原动作重建误差单独记录。
2. **近目标／远目标区域干预。** d为官方四keypoint平均距离，near定义为d≤成功阈值+5mm，far为其补区域；两者均排除已经成功的环境，当前区域每次决策重新计算。不是接触信号，不假定阶段单向推进。分别只在near或far固定utility或FiLM，共4种策略。基于旧full数据中门控暴露量，**本轮闭环仅做螺母螺栓**：near在21/30条、844/1741个成功前决策出现；重定向只有9/1331个、插钉只有3/1798个，不能支持同样有信息量的区域实验。这一范围在新干预结果产生前固定。
3. **机制解释与可视化。** 旧数据已独立重建720条轨迹的官方成功判据，无分歧。进一步区分没有到达目标附近和进入附近后仍失败，按episode汇总内部量；不把相邻帧当独立样本，不按结果筛选展示轨迹。utility交换只在同任务、同近/远区域的成功前状态之间进行；单例及成功后状态不参与交换效果统计。

计划规模：90条既有seed复评用于状态捕获（不是新增独立测试），9个离线重放作业，120条螺母区域干预；共30个后台作业。固定状态重放观察的是动作命令变化，不能直接称为真实物体纠偏；平移命令×0.01m、轴角命令×0.05rad，螺母保留第7维夹爪，两个peg只统计实际执行的6维。

目前从旧轨迹得到的机制线索：螺母固定FiLM丢失的14个原成功环境，全部没有进入剩余间隙≤5mm的区域；关闭FiLM丢失17个原成功环境，其中16个未进入该区域。固定utility丢失7个，其中3个仍到达目标附近。这支持优先检验“接近过程”和“近目标细化”的不同作用，但尚不构成接触机制解释。近目标时预测触觉utility也未呈现简单上升，不预设“utility上升→触觉接管”的故事。

[固定协议](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/protocol.json) · [旧轨迹几何研究](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/geometry/REPORT.md) · [第二轮实时报告](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/REPORT.md)。

### 第二轮机制产物与首批验收

- [同状态内部链条与动作变化](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/replay_summary/REPORT.md)：随9个重放作业自动更新；原生动作重建与重复对照分开核验。图标题注明当前run/episode数，未完成时标为PARTIAL。
- [utility两路径的动作方向关系](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/path_interactions/REPORT.md)：复用同状态输出，比较单路径变化向量、夹角与联合变化的非加性残差。先噪声、再采样时刻、episode和run逐层等权；小范数向量不计算cosine。首个螺母run中平均动作路径cosine为−0.330，说明这些均值干预的动作响应可部分反向；不是收益协同或正确性证明，等待其余run。
- [近/远目标区域闭环几何](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/geometry_followup/REPORT.md)：随每组完成自动更新，独立重建实际门控，覆盖率与完整30条分开注明。[首次近区触发前的动作/几何一致性](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/region_prefix_audit.json)另存。
- [螺母操作周期探索](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/nut_cycles/REPORT.md)：使用旧full的全部30条轨迹，不增加rollout。固定峰检测得到触觉utility峰间隔的episode中位数56控制步（IQR56–64）。固定lag0下，utility与手指目标开度的episode相关中位数+0.292、与Z旋转命令+0.582、与物体净姿态变化−0.694、与gap进展−0.454。全部lag0/8/16均保留；这项由例图引出的探索提示utility可能随操作周期变化，不能据此证明接触识别或重抓，也不能把高utility等同高即时进展。

实现验证：capture/gate专项及原probe共12项通过，重放及原probe19项通过，路径组合数值检查4项通过（重叠项不累加）。全仓435通过、3跳过，仍有3项已知旧训练数据目录缺失导致的配置测试失败。真实GPU首个完整重放的9个capture原动作全部逐位重建，18次full-repeat全部通过。首个near干预完整500步、触发前动作及几何完全一致；后续通过后台队列继续完成，不用首批结果提前下总体结论。

## 第二轮最终结果（2026-11-10）

全部30项于 **03:13:23 UTC** 完成：9项原轨迹捕获、9项离线重放、12项区域干预，无执行失败；两个CPU汇总监视器正常结束。90条捕获来自第一轮既有seed，不能作为额外90个独立测试样本。以下均使用固定E400模型，未增加训练seed。

### 1. 动态调制的作用更明显地体现在接近目标的过程中

螺母螺栓每种策略30条、三个固定env10批次；near为四keypoint平均距离≤官方成功阈值+5mm，far为其补区域。表中的“固定”均指替换成独立校准均值。

| 策略 | 成功数 | 曾达到near | 相对full新增 / 丢失成功 |
| --- | --- | --- | --- |
| 完整模型 | 18/30 | 21/30 | — |
| 仅near固定utility | 19/30 | 21/30 | 1 / 0 |
| 仅far固定utility | 12/30 | 19/30 | 1 / 7 |
| 仅near固定FiLM | 17/30 | 21/30 | 0 / 1 |
| 仅far固定FiLM | 4/30 | 7/30 | 0 / 14 |

在这个阈值和均值干预下，远区固定FiLM既降低成功率，也将到达目标附近的轨迹从21条降到7条；近区固定仅少1次成功。utility远区固定同样比近区固定更有破坏性。它们支持“当前模型的动态调制参与接近目标的行为”的解释；不能由19对18声称near固定utility有益，也不能声称near调制无用。far与near的干预次数和状态分布不同，且门控随轨迹变化，不能据此计算单位决策的重要性或把区域效果相加。该几何距离不是接触测量。

[区域干预与几何报告](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/geometry_followup/REPORT.md) · [成功与near到达率图](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/geometry_followup/gated_geometry.png)。

### 2. utility确实通过两条内部路径改变动作，FiLM路径响应更大

相同原始观测、完整batch布局及扩散噪声下，分别仅替换utility进入FiLM或query的值；两种干预的utility扰动相同，未替换的那条路径保持原值。两条路径均改变融合表示和最终动作，排除了不同rollout后续状态差异这个混杂。按噪声、决策、episode、run逐层汇总得到：

| 任务（每项3批、30原始episode） | 仅utility→FiLM：动作归一化ΔRMS | 仅utility→query：动作归一化ΔRMS | 同时固定utility：融合表示相对变化 |
| --- | --- | --- | --- |
| nut_bolt_assembly | 0.00518 | 0.00197 | 0.05400 |
| peg_reorientation | 0.00375 | 0.00191 | 0.04678 |
| peg_insertion | 0.00453 | 0.00134 | 0.04059 |

三个任务中，utility→FiLM引起的动作响应均大于utility→query；这是本次扰动下的模型敏感度，不是收益贡献比例。以螺母为例，同时固定utility改变FiLM参数RMS0.06683、query RMS0.03800，融合表示相对变化5.40%，平移动作命令ΔRMS0.08496mm。固定完整FiLM的动作变化更大，但它同时移除了观测context驱动的动态，不能全部归因于utility。

同区域交换utility也产生非零响应，说明该结果不限于均值这一种替换值；这种交换仍可能偏离自然联合分布。所有动作量均指执行chunk的有效维度及命令变化，不是实际物体位移或纠偏收益。

[内部链条完整报告](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/replay_summary/REPORT.md) · [螺母内部链条图](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/replay_summary/nut_bolt_assembly_mechanism_chain.png)。

### 3. 两条路径不是简单同向叠加

三个完整螺母批次的两条单路径动作变化cosine均值为 **−0.233**，相对非加性残差为0.0618；两个peg任务cosine分别约−0.009和−0.002。因此，螺母中联合干预的动作变化可以小于单独FiLM路径干预，存在部分方向抵消。这里比较的是干预响应向量，不能据此声称两路径的任务收益存在协同或相互妨碍。[完整报告](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/path_interactions/REPORT.md)。

### 4. utility随操作周期变化，而不是简单跟随即时进展

全部30条螺母full轨迹中都观察到重复触觉utility峰，固定检测器下逐episode峰间隔中位数为56控制步。lag0的逐episode Spearman中位数：与手指目标开度+0.292、Z旋转命令+0.582，与物体8步净姿态变化−0.694、同期gap进展−0.454。所有固定lag0/8/16都报告，不选择最好看的lag。

这提供了“感知调制随开合／回转操作周期变化”的具体候选机制，适合用对齐曲线展示。它属于由既有图形产生的探索性假设，缺少实际手指开度和接触力记录，不能称为已证明的重抓、接触识别或防滑机制。[完整周期报告](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/nut_cycles/REPORT.md) · [固定代表轨迹对齐图](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/nut_cycles/nut_cycle_example.png)。

论文优先使用区域干预与内部链条两组图；周期图作为探索性解释，两路径方向分析作为补充。ManiFeel足以支撑继续开展这套分析，尤其螺母任务；训练设计是否带来收益仍需H200上的匹配重训。当前结果支持模块依赖和内部作用路径，尚不能证明utility预测准确性，也不能替代训练消融。

### 最终复核与保留的例外

- 同状态重放的162/162次full-repeat逐位一致，81/81个捕获状态的原动作逐位复现。210条完整轨迹的官方成功判据与独立几何重建无分歧；21组决策前几何及门控独立重建通过。
- 21/21组初始state和六路观测hash与第一轮full逐位一致；9/9组捕获的整条动作/几何/成败记录与原full逐位一致。12组干预共7,560个环境决策mask与独立规则重建一致，其中4,396个active；utility/FiLM实际替换值与mask及校准值逐位一致。
- 60条near-only轨迹与full在首次触发前的动作/几何比较，**58条逐位一致，2条例外**。两条例外是同一原始episode（nut、seed910103、env7）在utility_mean_near和film_mean_near下的轨迹；二者全程未触发干预，与full均失败。最早几何差异在控制步448出现，动作从449开始偏离。它们在不同GPU运行，具体数值/环境偏离原因未确定；不能把连续轨迹差异归因于门控，不能声称全部前缀精确复现。所有原始数据保留；这个例外不改变上表成功数。[逐条前缀审计](/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/region_prefix_audit.json)。
- 最终区域图与螺母内部链条图已目视核对；完整结果保留三个批次和全部失败，不因图形或表现筛选。以上均为固定模型、有限任务的探索性机制研究。

## 后续probe建议与本机数据核查（尚未启动）

用户询问是否补充需要拟合的probe。这里区分已有只读记录器（代码也称probe）、现有utility预测器的直接评测、以及冻结表示后另拟合的线性probe。

- **优先：直接验证现有utility预测质量。** 在有专家动作、对应Teacher协议标签的独立episode上，评测现有utility输出的相关性、误差与模态排序，并与每任务常数预测比较；无需另训一个probe替代原预测器。先核实Teacher与Stage2各自的数据暴露和训练前留出划分；既有训练演示事后切分不能称为策略未见测试集。Teacher标签只是该Teacher和损失定义下的参考，不是物理因果真值。
- **补充：冻结表示的线性probe。** 比较FiLM前后传感器表示对相对位姿或几何误差的可解码性，使用同一观测集合、同等probe容量与调参预算，按完整episode划分拟合/验证/测试；同一轨迹的帧、noise重复和不同干预副本不得跨集合。检查state输入是否直接含目标量，设置state-only/简单输入基线，避免把输入直通解释为学到了机制。现有90条捕获轨迹提供探索数据，但样本量有限、已用于机制探索；接触或滑动标签并未保存。可解码性提高不等于策略实际利用该信息或产生收益。
- **最终比较宜等H200消融模型。** full/no-utility/no-FiLM模型在相同固定观测上的probe更有解释力，避免各模型各自rollout状态不同。小线性probe本身不需要H200级算力；按当前本机仅评测的分工，建议H200负责拟合与涉及演示/Teacher的工作，本机负责rollout、冻结特征提取和最终评估。暂未启动新训练或GPU实验。

本机核查：`/data/wangzihao/datasets/manifeel`可见Power Plug数据、旧probe子集及归档，不能称完全没有数据；但当前配置所指的E50 utility标签、E500标签参考库和legacy K64库路径均不存在于本机。当前三任务完整演示与匹配留出标签尚未核实可用，不能直接启动监督utility评测。若H200导出特征、标签及完整episode/split/模型协议元数据，可只传这些紧凑产物，无需搬整个图像数据集。
