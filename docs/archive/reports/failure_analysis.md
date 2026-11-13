# UViP 跨任务／跨框架错误分析

更细的模块归因、观测／噪声交叉实验和按优先级排列的改进建议已单列到 [failure_attribution_and_fixes.md](failure_attribution_and_fixes.md)。该文区分已验证的执行通道、局部推理敏感度和仍待训练对照确认的解释。

**2026-11-12 新发现：已定位到动作块边界的力—开度失配。** 原主实验task8的23条丢失成功，全部在持续接触丢失时出现8步块边界、预测握力下降和控制器开度目标增大；task5为10/13条。新捕获task8的5条丢失成功都先抬起后掉落。冻结状态的控制律复算支持“力命令突降会驱动夹爪张开”，但尚不能把突降归因于utility或FiLM，也未证明改控制器能恢复成功。见[详细证据与复现限制](../logs/AdaViP/2026-11-12-targeted-debug-results.md)及[物体高度／实际开度／实测力曲线](/data/wangzihao/outputs/uvip_targeted_debug_20261111/numerical_audit_20261112/task8_lost_dynamics.png)。第一批7/9成功，两项历史动作重放校验失败被保留；新增固定数值算法的同状态重放另行记录。下文为11月11日离线审计，不能当作新增证据的最终结论。

**2026-11-11 后续执行：** 用户授权将定点诊断排队，等空闲3090自动启动。已制定9项固定作业，可使用全部8张空闲卡，按任务依赖并发；实时进度和完成摘要见 [自动队列报告](/data/wangzihao/outputs/uvip_targeted_debug_20261111/QUEUE_REPORT.md)。本文以下离线发现仍与新增GPU证据分开，不能把待执行项写成结论。

2026-11-11。依据本地 [核心结果表](Rollout_results_summary.md)、完成的逐episode记录、实际部署源码和训练实现；没有从本次消息的图片提取新数值。本轮只做已有数据的离线诊断，未启动训练、新rollout、checkpoint或超参数搜索。研究问题改为：哪些能力改善、哪些失败增加，以及改变来自utility、融合结构、动作微调还是评测接口。

**当前判断：不能把结果解释为“框架完全无法利用UViP”，也不能继续概括为“跨backbone普遍有效”。** 已确认训练／部署输入差异、不同路线的训练对照混杂、力目标与柔顺要求的不一致，并把主要退步定位到特定物体和接触行为。模型内部哪个模块造成这些失败，尚需定点反事实验证。此前对两轮ManiFeel机制研究的评价不等于对整个跨benchmark方法的评价。

## 1. 正负收益集中在哪里

| 路线 | 已观察结果 | 能说明什么／不能说明什么 |
| --- | --- | --- |
| ManiFeel DP | 同seed主表377→462/900；nut +25、bulb +34、sorting +14，三项占净增85中的73 | 收益高度集中；逐任务挑checkpoint的选型集，不能归因于utility单个模块或宣称九任务均提升 |
| UniVTAC DP | 三seed基线32.83%→Stage2 42.83%；insert_tube 56.67→94%，lift_can 3.67→19% | 提升主要在弱基线任务；两组评测seed/RNG协议不同，仅描述性比较 |
| FTP-1 | 393→392/600；insert_tube +5、lift_can −7 | “平均没提升”不等于动作或每个任务都没变；lift_can在DP和FTP下方向不同，不能只归因于任务无用 |
| Tabero DP | Firm −9/450；Gentle −43/450 | Gentle任务8净损失21、任务5净损失10，合计31/43；高基线天花板不能解释这些实际退步 |
| VTLA+UViP | 对作者minicase结果：Gentle 35.8→75.11%，AG meas 4.49→8.29N | 成功增加伴随握力增加，不能称同等力度下提高；作者结果不是本机同初态完整对照 |

另复查已有本机VTLA env10与UViP env50中的同一前10个HDF5索引：Firm80→81/90，Gentle27→68/90。说明Gentle收益不完全来自引用外部基线；但旧Teacher是共享原生RNG流，Student按任务独立RNG，前10条还参与选型，**这不是新的独立验证或精确配对因果实验**。[复算明细](/data/wangzihao/outputs/uvip_failure_audit_20261111/vtla_previous_env10_diagnostic.json)。

[失败集中位置图](/data/wangzihao/outputs/uvip_failure_audit_20261111/failure_concentration.png)

## 2. FTP-1：lift_can不是笼统的“抓取变差”

600对环境seed结果重新核对。lift_can的100组can_size和grasp_noise完全匹配，但没有宣称物理轨迹和策略采样噪声逐位匹配。

| 罐直径 | episode数 | FTP-1成功 | +UViP成功 | 丢失／新增成功 |
| --- | --- | --- | --- | --- |
| 4cm | 39 | 23 | 17 | 6 / 0 |
| 5cm | 31 | 27 | 25 | 2 / 0 |
| 6cm | 30 | 21 | 22 | 1 / 2 |

净损失7次，其中6次来自4cm罐。9条Teacher成功、Student失败的轨迹中，只有seed1000012记录了in-hand位移>5cm的显式早停，另外8条没有early_stop记录、达到原生评测步数上限；不能把全部退步称为滑落。两种模型全体显式早停分别4次和5次。可定位的丢失seed为1000006/12/19/38/41/59/70/71/72，完整结果保留，不择优挑成功。探索性discordant-pair检验为p≈0.065，未校正多任务比较且策略噪声未固定，不将−7pp当作已证实的稳定总体效应。

**任务语义需要纠正。** 实际部署的 [lift_can.py](/data/wangzihao/outputs/ftp1_teacher_official_env100_20261107/official_repo/UniVTAC/envs/lift_can.py:90) 成功判据为物体z<0.01m且局部X轴与世界竖直轴绝对点积>0.99；脚本演示包含转向、释放。语言prompt却是“grasp ... lifts it vertically without slippage”。因此错误分析必须检查闭合、转向、释放、最终姿态，不能只量抬升高度。这个语义差异对Teacher和Student共用，**本身不能解释二者差值**，但会改变我们该观察的失败事件。

**确定存在的训练／部署差异。** [FTP数据实现](../../../code/AdaViP/adavip/advanced/data.py:135) 为六任务均构造BGR双相机；[正式评测记录](../logs/AdaViP/2026-11-05-ftp1-official-stage2-env10.md) 明确采用RGB，只有lift_can和insert_tube保留腕部相机，其余四任务为头部单相机。单相机兼容代码保证token位置正确，并不等于utility/context训练见过这种缺失分布。

- 该接口差异会影响训练分布内的utility标签、预测器和FiLM；值得优先验证。
- 不能用缺腕相机解释lift_can，因为它评测时仍有双相机；insert_tube同样双相机但表现提高。
- RGB/BGR差异也作用于原Teacher；需要Teacher和Student的同观测、同噪声对照，不能只给Student换颜色后用更高的SR改主表。
- 当前FTP的新增utility/context前端从随机初始化开始，观测特征冻结，utility梯度止于detached context；action LoRA与context/FiLM同时学习。即使改了行为，也不能直接判定变化由utility分数造成。

[全部FTP配对与分组](/data/wangzihao/outputs/uvip_failure_audit_20261111/ftp_paired.json)。

## 3. Tabero DP：定位到接触维持问题，并非只看SR

重算900对初态的Stage1/Stage2结果、同prompt与同控制协议；对Gentle任务5/8的200条已有轨迹读取控制器记录，按每条首次结束截断。没有新增rollout。

任务8是chocolate pudding，任务5是tomato sauce；Gentle分别43→22/50、46→36/50。配对拆分分别是丢失23／新增2、丢失13／新增3。

下表只看“Stage1成功、Stage2失败”的同一初态。双侧接触定义为两指原始局部力范数都>1N；不是目标物体专用接触，也不等于稳定抓住。首次接触步为0-based；接触比例按每对共同有效长度计算，再episode等权。

| 量 | task8 Stage1 → Stage2（23对） | task5 Stage1 → Stage2（13对） |
| --- | --- | --- |
| 首次双侧接触步均值 | 63.8 → 65.7 | 70.8 → 71.0 |
| 共同有效时间内双侧接触占比 | 56.6% → 19.6% | 46.9% → 18.3% |
| 首次接触后40步的接触占比 | 99.5% → 77.5% | 99.0% → 66.7% |

因此值得优先检验的是**接触后抓持维持、开度与力目标的配合、转移和释放时机**。已有数据支持接触持续性变差，但没有保存完整物体位姿／物体专用接触，不能确定是滑落、挤出、提前释放还是接触到非目标物体。全episode力峰也升高，不过失败轨迹更长，不把这个峰值比较当作已证实的接触瞬间过冲。

### 力增加不是仅仅成功样本构成变化

主表Gentle成功轨迹的实测AG为9.63→12.21N。改为**每任务仅保留两模型都成功的相同初态**，episode内平均、九任务等权，仍是 **9.59→12.25N**；预测AG为12.04→15.88N。该子集是描述性选择，不能当无偏因果估计；轨迹、结束时间仍可不同。

task8共20条共同成功，AG meas21.63→27.20N；task5共33条共同成功，12.87→15.70N。同一初态成功子集上的力差仍存在，排除了“全部只是换了一批成功对象”的解释。[共同成功力图](/data/wangzihao/outputs/uvip_failure_audit_20261111/common_success_force.png)。

同时，丢失成功的轨迹往往表现为短时接触后长期无接触，整段平均力可以更低；不能拿“失败episode均力低”反推其力控制更柔和。

[任务／力统计JSON](/data/wangzihao/outputs/uvip_failure_audit_20261111/tabero_paired.json) · [逐episode配对CSV](/data/wangzihao/outputs/uvip_failure_audit_20261111/tabero_episode_pairs.csv) · [接触诊断CSV](/data/wangzihao/outputs/uvip_failure_audit_20261111/tabero_focus_trace.csv)。

## 4. 哪些设计差异可能解释这些现象

### 已确认的结构与目标事实

1. **DP对照包含重新学习动作策略。** [Tabero Stage2初始化](../../../code/AdaViP/adavip/tabero/uvip.py:54)只继承encoder和normalizer，U-Net是新的；原有late-language conditioning被新的utility-query attention融合输出替代，并非对原策略施加一个小残差。ManiFeel／UniVTAC DP同样属于这类训练设计。正向与负向SR差值均混合了动作重训、融合改变、额外训练和utility作用。ManiFeel已完成的推理干预仅说明该训练后模型依赖相应路径。
2. **FTP／VTLA保留原生多模态融合，只改观测token和action LoRA。** 没有DP路线新增的utility query或新的融合attention。FiLM是按通道仿射调制，不是受约束的模态权重；utility高并不保证该模态被放大，更不保证更安全。context有一条直接到FiLM的路径，模型可能利用context而较少利用utility。当前没有原生高级模型的同状态中间量，不能断言被大模型忽略或被归一化抵消。
3. **utility对应模仿损失敏感度，不对应闭环任务收益或低力约束。** DP Teacher无模态dropout，遮蔽标签是分布外移除敏感度。Tabero DP目标为 `(7 L_position + 0.6 L_force)/13`；VTLA保留原生32维weighted_full目标，还包括19维padding误差。系数不等于实际梯度贡献，当前尚未量出padding或position主导程度。不能从这个目标直接推出utility会鼓励gentle或防滑。
4. **Gentle/Firm在本轮主要是语言风格条件，不是握力上限约束。** 主表成功判据是任务几何及保持时间，相关目标接触阈值为下限，并非低握力要求。更大力可能提高完成率，同时违背gentle的本意；因此VTLA的SR提升尚不是同等力度下的控制提升。
5. **控制器会把预测力转成夹爪开度修正。** [实际控制代码](/data/wangzihao/outputs/tabero_dp_main_env50_seed11_20261107/Tabero/source/tac_manip/tac_manip/tasks/manipulation/libero/mdp/force_position_action.py:450)在接触阈值满足时令 `f_eff=f_pred+0.9*abs(f_pred)`，对正挤压力即1.9倍，然后与测量力之差共同修正预测夹爪开度。200条聚焦轨迹全部通过该公式核验，固定力override均关闭。这是模型力误差影响实际动作的明确通道；k=0.9在本机各模型和作者minicase基线中相同，不能单独拿k解释模型间差值，也不能据此改k以追成绩。
6. **原生高级模型标签预算与DP不同。** FTP/VTLA用K8，DP用K64；K8未保存独立重复方差。此前K64审计已显示Tabero多数标签符号的Monte Carlo不确定性不高，因此不能把Tabero DP失败简单归咎于打分噪声。VTLA的position/force/padding分量值得先离线分解，FTP的K8只需在固定小样本上核对稳定性。

### 按证据排序的解释

| 候选解释 | 当前证据 | 仍需区分 |
| --- | --- | --- |
| Tabero的语言—力—开度配合在Stage2被改变，接触维持退化 | 同初态Gentle力增加；task5/8接触建立相近但接触维持下降；新actor与新融合 | 错在力头、开度/位姿轨迹、语言融合还是utility引导；不能只归因于力过大 |
| FTP的新增模块对训练／部署输入差异敏感 | BGR双相机训练 vs RGB部分单相机评测，代码和日志一致 | 基础模型与UViP各受影响多少；它不是lift_can退步的充分解释 |
| utility目标没有识别任务真正需要的量 | 模仿损失与force语义／闭环成功不同；VTLA含padding；无held-out预测质量证据 | 是否预测不准、目标本身不合适，或预测虽准但下游没利用 |
| FTP微调扰动了原有能力，收益不足抵消 | lift_can损失集中小罐；原模型强，full加LoRA＋FiLM后有增有减 | action LoRA漂移、FiLM扰动及二者交互，需要分路反事实 |
| 整个框架无法使用UViP | **当前不支持此总括结论**；DP有局部提升、ManiFeel有作用路径、VTLA行为显著变化 | 这些变化是否由有意义的utility驱动，仍需训练对照和定点检查 |

## 5. 下一步仅做能区分原因的定点诊断

以下为待执行方案，不计入已完成结果，不改变主表、不启动大规模搜索。

1. **FTP接口及作用路径检查（优先，不先重训）。** 固定lift_can与insert_tube作为负／正对照；再用一个单相机任务检查V2缺失影响。在同一原始观测、同一噪声下对比正式输入与训练输入协议，记录utility、FiLM相对改变量、进入原生attention后的表示和有效8D动作。再做原Teacher、仅现有LoRA、仅现有FiLM、二者共同启用的四种推理状态。关闭FiLM后仍有训练过的LoRA，不能把它称为原Teacher。各状态只回答敏感度与分路变化，不替代LoRA-only等匹配重训。
2. **Tabero接触失败定点复现。** 固定Gentle task8/5；从本次已列出的丢失成功组和共同成功组按索引取样，不按复现结果换样本。补录目标物体位姿、相对夹爪姿态、实际指关节、目标物体接触、预测/有效/实测力，核实“未稳定夹住／滑落／挤出／提前释放／放置失败”。用相同观测交换firm/gentle prompt，并检查力头与开度输出，区分语言不敏感和接触反馈失效。记录接触时刻，不用整个episode均力代替局部失误。
3. **H200离线标签审计。** 先复用已有Teacher逐条件position/force/padding分量和训练日志，检查utility符号、预测误差、物体尺寸／语言条件分组。若需补算，仅固定少量窗口用独立噪声验证K8稳定性，不全库重标、不先调utility权重。FTP使用全部50演示且无留出，训练集拟合不能称泛化准确率；这点要在probe方案里保留。
4. **训练对照等待现有H200作业，但核对其真正回答的问题。** DP需要匹配新actor、新融合和训练预算的no-utility/no-FiLM对照；FTP需要与同预算action-LoRA-only区分；Tabero需要报告成功率和握力的联合结果。没有这些对照，不把“多训了一个新策略”的效应全部写成utility收益。

每项诊断都固定模型与样本，先看能否排除一个竞争解释；如差异为零或不足以解释失败，保留负结果，不扩展成checkpoint／阈值扫参。原生VTLA本机env50同协议基线仍缺失；若论文要作正式同力度收益比较，应单独补齐，不能由上述旧env10诊断代替。

## 复算与验收

[离线脚本](/data/wangzihao/outputs/uvip_failure_audit_20261111/analyze.py)复算FTP600对、Tabero900对、聚焦200条完整控制器轨迹；检查唯一ID、相同prompt和协议、原始成功总数、有效帧截断、实测AG与原生汇总一致、固定力override关闭以及前馈公式。生成JSON、逐episode CSV、PNG/PDF；失败集中位置图已目视核验。新增rollout=0，训练=0；未改现有checkpoint、评测控制器或主结果。[完成记录](/data/wangzihao/outputs/uvip_failure_audit_20261111/COMPLETE.json)。
