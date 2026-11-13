# UViP架构下一步：保留已有能力，定位utility真正贡献

2026-11-12。用户要求三个子agent分别审计架构/训练目标、离线轨迹、跨benchmark接口。本文是可交给H200端实现的新训练规格，**不是已实现或已启动的新训练**。3090继续现有评测；未访问H200，未修改运行中的模型/队列。

## 当前证据选择了什么方向

统一E400，Full420/900，无utility400/900，无FiLM421/900；D/E/F尚未完整结束。优先保留Teacher策略、精简条件路径，不增加hypernet规模。以前“推理关FiLM掉分”证明已训练策略依赖该路径，不能推翻重新训练无FiLM追平的结果。

| 任务 | Stage1 E50 | Full E400 | 无utility B | 无FiLM C | Full−Stage1 |
| --- | --- | --- | --- | --- | --- |
| Peg插入 | 30 | 19 | 19 | 20 | −11 |
| USB插入 | 18 | 12 | 4 | 10 | −6 |
| 电源插头 | 28 | 20 | 21 | 25 | −8 |
| 齿轮装配 | 24 | 20 | 23 | 22 | −4 |
| 螺母螺栓 | 21 | 46 | 51 | 43 | +25 |
| 灯泡 | 21 | 55 | 50 | 61 | +34 |
| 重定向 | 60 | 56 | 53 | 57 | −4 |
| 物体搜索 | 95 | 98 | 96 | 97 | +3 |
| 球任务原生判据 | 80 | 94 | 83 | 86 | +14 |

各格为100初态中的成功数，不能换成独立训练重复。螺母/灯泡/球合计+73，其余合计−30；净+43不是各任务普遍改善。[任务得失图](/data/wangzihao/outputs/uvip_architecture_review_20261112/task_tradeoffs.png)。

- B的螺母51比Full46高，C的灯泡61比Full55高：两个大收益任务不能分别简单归功于utility/FiLM。
- USB Full/B/C有不同成功集合。Full与B为12条Full独有、4条B独有、0共同；Full与C为12/10/0。提升不表现为原有成功集合的稳定扩张。失败的最近原生阈值余量中位约12mm，并非普遍只差最后一点。
- 螺母/灯泡四模型的成功全在250步之后，Full成功步中位约423.5/430；现有数据支持后段完成能力差异，不直接证明更准确的早期接触感知。逐帧物理分解见[轨迹报告](trajectory_review_agent.md)。
- 球任务需要单独限制表述：实际原生success基于带旋转偏置的keypoint高度差，不是完整的物理排序判据。80万帧审计中的该任务success可逐位复算，主表官方指标保持；不能把94%称为94%完成真实排序。缺失动态球中心/姿态时，不推定具体由抬升还是旋转贡献。

已有完整模型学习曲线还揭示时间上的取舍：Peg从E50的32降到E400的19、E600的18；USB从E20的21降到12/9；灯泡则从E20的9升到E400的55。更长训练同时改善某些任务、损伤另一些任务，支持检查技能保持与任务间优化干扰，不能简单归因于模型不够大。训练已经采用task-balanced sampler；C E400累计九任务样本数均约290万，最大/最小相差不足0.2%，不支持“只是某任务采样太少”的简单解释。任务梯度冲突尚未测量。保留Teacher初始化也只保证起点，不保证后续无遗忘；验收必须检查训练中的任务得失曲线。

## 架构中确定存在的通道和未证实解释

1. Stage2 DP只复制Teacher encoder/normalizer，U-Net和融合重新学习。局部FiLM零初始化本来就有；整策略没有保留Teacher动作函数。插入任务退步与这一设计风险相容，但尚未证明唯一原因。
2. utility输入context detach，动作又使用utility detach；utility监督不会直接优化encoder。encoder从E7随动作训练改变，可能让predictor追踪移动表示。漂移是否导致预测错误仍未测，不盲目删除detach。
3. utility/action共用全局clip1；即使梯度图隔离，也会共用裁剪系数。确定会改变进入AdamW的梯度，不能直接说有效学习率或最终更新同比缩小。F的结果可能包含优化耦合，需要已有clip telemetry判断量级。
4. utility是固定Teacher模仿损失的mask敏感度，不能称为成功概率、传感器真实可靠度或低力效用。硬mask本身还可能偏离完整输入Teacher的训练分布。
5. ManiFeel有utility→FiLM和utility→query两路，FTP/VTLA只有FiLM出口加action LoRA。ManiFeel去FiLM有效不能直接外推到高级模型。

## 推荐只建一个新训练family，最多三条

| Run | 完整Teacher策略初始化 | 新残差分支 | utility监督 | 作用 |
| --- | --- | --- | --- | --- |
| R0 | 相同Teacher E50 EMA encoder、normalizer、U-Net | context-only attention，无FiLM | 无，沿原B/E跳过utility-only阶段 | 能力保留与继续训练基线 |
| R1 | 与R0相同 | context + utility的query，无FiLM | 原固定Teacher K64标签 | 与R0隔离utility贡献 |
| Rshuffle（第三名额） | 与R1相同 | 与R1同结构 | 原task内整9维向量固定打乱 | 检验正确状态—utility对应是否必要 |

建议优先R0/R1成对；第三个名额给Rshuffle，避免三个毫不相干的新结构各跑一条。现有D/E/F完成前可以准备实现，但资源紧张时先等这些结果；若已有空闲H200名额，也只把这对当能力保留的开发验证，不预先承诺能挽救utility贡献。

### 精确前向规格

保留Teacher原本的语言条件context `z`，复制Teacher EMA U-Net。新的U-Net输入为：

`c = z + W_out h(tokens, query)`

其中 `h`复用C式cross-attention与FF；R0的query为`z`，R1为`z + query_projection(stop_grad(u_hat))`。不使用FiLM。`W_out`是256→256线性映射，**权重与bias全部零初始化**，约6.6万参数。残差相加之后不能再新增LayerNorm，否则初始`c`不等于Teacher `z`。现有LayerNorm可以留在`h`内部。保留utility两处detach。

复制actor但喂全新融合向量不满足保留能力要求；只做FiLM零初始化也不满足。初始化必须满足相同观测和固定扩散噪声的完整采样动作与Teacher一致。初始化后按照相同训练协议更新权重，不宣称后续训练仍严格等于Teacher。

### 优化与工程要求

- R0/R1/Rshuffle共同采用action和utility**分组裁剪**，各自clip1；action组包含可训练encoder、actor、query、attention、FF、W_out，utility组仅predictor。不把分组裁剪单独声称为性能修复；它是这组对照排除辅助梯度范数耦合的共同设置。
- 共用原Teacher/labels/normalizer/task embeddings，batch32、相同65265窗口、同一seed及采样顺序、相同actor更新数。R0跳utility-only epoch1，但保留原2040步protocol clock与LR/解冻时点。
- 先建立canonical公共初始化，再删除R0不需要的utility/query参数，确保共享随机初始化一致。utility-only阶段不更新actor或W_out。
- 当前训练代码的模块冻结/optimizer分组是显式列表；W_out必须加入正确的A/B/C训练范围、optimizer、EMA、保存、strict-load及恢复。否则会“有残差层但不学习”。
- W_out=0导致第一步h/query梯度为0，是合法初始化结果；不能为通过旧gradient-route断言而改成随机非零。应检查W_out先收到梯度、后续h路径能收到梯度。
- 同Teacher逐位初始化验证覆盖context、同noise/time去噪预测、完整采样动作；恢复checkpoint后的动作同样一致。共同固定E200为开发比较点、E400复核，不按任务挑epoch；不与旧51.33%选型组合混用。
- 与旧Full/C比较时，这是actor继承、残差条件化、简化FiLM和裁剪共同变化的工程结果。只有R1−R0、R1−Rshuffle才针对这套结构中的utility贡献，不能把所有提升归utility。

### 验收与停止条件

除了九任务官方SR，固定报告Teacher成功→失败、Teacher失败→成功，以及各任务得失。R0/R1都恢复插入能力而没有差别，说明策略保留有效但utility未证明。R1稳定优于R0且优于Rshuffle，才支持正确utility信息的增量价值。若三者都接近Teacher且无新增成功，只能称能力保留，不能称方法提升。独立评测seed与训练seed重复分别记录；100并行环境不是100次训练。

## Tabero/FTP的分开处理

- Tabero直接证据是目标力突降与当前反馈状态不匹配，导致额外张开和掉落。若要新训，优先相邻窗口对**相同未来绝对时刻**的force/aperture预测一致性；配同采样/计算量而一致性权重0的对照，保留合法释放。没有证据支持只平滑utility/FiLM或统一提高力。SR和AG/MG必须一起验证。
- FTP/VTLA保留了原生Teacher路径，优先同预算action-LoRA-only对照；不能照搬DP“未复制actor”的解释。FTP颜色/缺视图协议需要整体对齐，不能按成绩选择RGB/BGR。
- VTLA labels已记录position/force/padding分量，但本机没有原shards；先利用已有分量核对utility来源，不能仅凭19维padding断言主导，也不先重算全库标签。

## 复核来源

[架构agent](architecture_review_agent.md) · [轨迹agent](trajectory_review_agent.md) · [跨benchmark agent](cross_benchmark_review_agent.md)。轨迹审计产物在[trajectory目录](/data/wangzihao/outputs/uvip_architecture_review_20261112/trajectory)，现有消融进度仍见[ablation.md](ablation.md)。新训练仅有规格，未提交H200。
