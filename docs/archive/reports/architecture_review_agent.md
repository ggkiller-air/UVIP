# 架构与训练目标审计：基于 B/C E400 的建议

2026-11-12。只读实际评测快照及 Git 提交367317d，未训练、未访问H200、未改运行源码或队列。

**结论：目前最值得做的是保留强基线的策略能力、隔离 utility 的优化耦合，并简化调制路径。没有证据支持继续增大 hypernet 或强迫模型更多依赖 utility。** Full420/900、B无utility400/900、C无FiLM421/900，意味着已有收益不能归功于FiLM必要性。D/E/F未完成，不能提前宣布utility无效。

## 1. 六个代码事实及其解释边界

1. **utility 并未作为辅助任务直接塑造 encoder。** [stage2_l1_policy.py:63](/data/wangzihao/outputs/manifeel_ablation_20261112/source/adavip/manifeel/stage2_l1_policy.py:63)先对context detach再预测utility，第65行再次detach给动作分支。因此utility监督只更新predictor；动作loss会更新context encoder、query/FiLM等，却不会改善utility预测器。不能把它称为常见的“多任务监督改善表征”。这是有意的语义隔离，不是应直接删除的bug。

2. **固定Teacher标签配上了会变化的predictor输入。** [stage2_policy.py:90](/data/wangzihao/outputs/manifeel_ablation_20261112/source/adavip/manifeel/stage2_policy.py:90)在C阶段解冻encoder；[train_stage2_t2.py:40](/data/wangzihao/outputs/manifeel_ablation_20261112/source/scripts/manifeel/train_stage2_t2.py:40)定义E7起为C。标签仍是固定Teacher的loss差。预测器必须追踪action训练造成的context变化。这是潜在表征漂移，**尚未测量误差随encoder变化的关联，不能认定就是性能下降原因**。删除detach会改变utility语义，需要单独对照，不能称为修复。

3. **两条context通路可绕过utility。** [stage2_l1_policy.py:69](/data/wangzihao/outputs/manifeel_ablation_20261112/source/adavip/manifeel/stage2_l1_policy.py:69)的FiLM读context+utility，第75–77行query=context+utility残差。B仍有context FiLM，E仍有context attention；utility不是必经瓶颈。这个旁路有保留基础能力的价值，不能通过删除它来人为制造utility必要性。C保留utility query并追平Full，使“FiLM增益冗余”成为具体竞争解释，等待D验证。

4. **整策略从来不是Teacher的identity延续。** [stage2_policy.py:110](/data/wangzihao/outputs/manifeel_ablation_20261112/source/adavip/manifeel/stage2_policy.py:110)明确只继承encoder/normalizer，U-Net新建；[reference_diffusion_policy.py:72](/data/wangzihao/outputs/manifeel_ablation_20261112/source/adavip/manifeel/reference_diffusion_policy.py:72)定义U-Net。FiLM最后层及query投影本来就已零初始化([stage2_policy.py:22](/data/wangzihao/outputs/manifeel_ablation_20261112/source/adavip/manifeel/stage2_policy.py:22)、[stage2_policy.py:56](/data/wangzihao/outputs/manifeel_ablation_20261112/source/adavip/manifeel/stage2_policy.py:56))，但全新attention/FF与actor并不保持Teacher动作。因此再建议“FiLM从零初始化”没有新增价值。

5. **detach不意味着优化互不干扰。** [stage2_ablation_workspace.py:351](/data/wangzihao/outputs/manifeel_ablation_20261112/source/adavip/manifeel/stage2_ablation_workspace.py:351)使用L_action+0.05L_utility；第357行对所有可训练参数共同clip1。两组梯度即使参数互斥，公共系数仍为min(1,1/sqrt(||g_action||²+||g_utility||²))。F的打乱标签可能改变utility梯度，从而改变进入AdamW的动作梯度。**AdamW有历史矩与归一化，不能直接把clip系数叫作有效学习率缩放。** 新训练已有[分组梯度/clip日志](/data/wangzihao/outputs/manifeel_ablation_20261112/source/adavip/manifeel/stage2_main_ablation.py:89)，但本机公开checkpoint的epoch_metrics为空，未获得实际量级；不能声称耦合主导。

6. **utility是Teacher的模仿敏感度，不是动作可靠性或低力目标。** [标签定义](/data/wangzihao/outputs/manifeel_ablation_20261112/source/scripts/manifeel/generate_l1_k64_labels.py:146)是归一化动作denoising MSE的masked−full差，硬置零token/flags/语言；[实际mask](/data/wangzihao/outputs/manifeel_ablation_20261112/source/adavip/manifeel/l1_utility_labels.py:55)。当前Teacher在完整输入训练，硬mask本身可能产生分布外敏感性。用它预测9维分数后过MLP并不保证按“传感器可靠度”使用。已有全部65265窗口训练、没有独立Stage2验证集，训练拟合相关性不能代替utility泛化。

## 2. 最多三个候选，按值得验证的顺序

### 候选A：分开utility与动作的梯度裁剪——优先验证可解释性

**假设：**正确/打乱utility的对照混入了公共clip的优化影响。

**最小改动：**保留完整结构、标签、detach、数据顺序、optimizer/schedule、0.05权重；只将一次clip拆为两组：utility_predictor参数一组，其余有action梯度的参数一组，各自clip1。E1只训练utility，仍只clip该组。encoder应属于action组，不能遗漏。

**最低必要对照：**Full-separated与F-separated两条同预算运行；已有Full/F-global作为参考。不能只训Full-separated然后把任何提升解释成utility更有效。先利用现有telemetry或短段记录clip触发频率、两组范数、公共系数与分组系数差值；若公共clip极少触发或两者几乎一致，该候选直接降级，不需要跑完600epoch。

**判据：**分组clip后正确标签仍优于打乱标签，才能更清楚支持信息内容；如果差距消失且原差距对应clip差异，应改写机制。该方案也可能仅改善可解释性、不提高成功率，不预先承诺性能。

### 候选B：继承Teacher actor + 零初始化的条件残差——优先尝试提高可靠性

**假设：**当前新actor/新融合丢掉了Teacher能力，utility与调制只是重新学习中的一小部分收益。

**精确结构：**保留Teacher encoder/normalizer并严格复制Teacher U-Net；将新的condition设为c=z_T+W_out h，其中h为现有attention+FF输出，W_out最后线性层权重/bias全零。z_T必须是Teacher原本接入U-Net的语言条件context，而不是任意pooling。先用C式query路径、**不加FiLM**，避免同时引入尚无收益证据的调制；保持现有训练预算/冻结阶段。初始所有观测、同一扩散噪声的动作必须与Teacher逐位相同。

**最低必要对照：**Residual-query-utility与Residual-context-only两条，共同继承actor、共同零残差；它们才隔离utility。与旧Full的差值是整套保留能力设计的工程比较，不能单归因于utility。只继承actor却继续喂全新融合condition不成立，因为输入分布已变。

**判据：**更少Teacher成功→新模型失败，同时增加原失败→成功；若只是恢复Teacher无新增成功，则保留能力成功但没有证明utility增益。若两条新方案一样好，utility不是该改进的原因。该方案需新增小的256→256输出映射，量级约6.6万参数，不扩大backbone。

### 候选C：冻结L1 context/encoder的query-only策略——仅在漂移证据出现后

**假设：**predictor追不上action训练改变的context，导致utility条件不稳定。

**最小实现：**以C式无FiLM模型为基础，E7以后仍冻结全部原L1 obs_encoder；保留utility predictor、query、attention、actor正常训练，不新增第二套视觉encoder。更激进的双encoder同时推理成本更大，先不推荐。

**必要对照：**同冻结设置、context-only query的E式模型；与已有C/E可形成encoder解冻×utility的对照。先在固定离线观测上量出Teacher/context漂移与utility预测误差的关系，没这个证据不优先占训练资源。

**判据：**冻结后utility预测更稳定且正确utility相对无utility的收益增加，才支持漂移解释。若成功率下降，说明action encoder适应收益更大；不能凭utility误差更小宣称改进。旧非L1 S1/S3实验不等价：当前Stage2L1Policy明确只允许s0，需另做显式L1变体并保留原配置。

## 3. 如果只能马上申请两个训练名额

先完成现有E/F/D结果，并读取已有clip日志。若耦合量级明显且F结论关键，选候选A的配对两条；若目标优先提升稳定性且无FiLM结果持续成立，选候选B的配对两条。**不建议每个想法各跑一条：那样有三个模型，却没有一个足够解释因果的对照。** 共同固定E200做第一决策点、共同E400复核，不按任务选最优epoch；新的环境seed与新的训练seed分别报告。

当前不优先：扩大hypernet、更多attention层、强制删除context以迫使utility生效、把utility改成无监督自由门控但仍叫原语义utility、盲目平滑utility、将所有Teacher标签重算K128、给Gentle统一提高力。它们均没有对准目前最有证据的瓶颈。

## 4. 与主agent讨论后的收敛方案：同一family，最多3个run

主agent提出R0/R1/Rshuffle，建议采用它作为资源有限时的最终候选组合，前述A/C作为诊断依据和后备而非同时启动：

- R0：Teacher EMA encoder+normalizer+U-Net，c=z_T+W_out h，W_out零初始化，context-only query、无FiLM。
- R1：相同结构仅加入utility→query；无FiLM。R0/R1共同使用utility/action两组clip（R0无utility组），公共初始化、数据顺序、协议时钟一致。
- Rshuffle：R1完全同结构，换现有固定task内整向量打乱监督。第三个名额用于这个控制，不再新增架构。

R0/R1比只跑R1对C更可解释：后者同时改变actor、条件残差和clip，只能是工程对比。R0/R1直接检验utility能否超过保留Teacher能力的共同基线。新family与旧Full比较不能把改善拆分给actor继承/残差/分组clip任一项。

实现预检不能遗漏：

1. z_T是Teacher原本输入U-Net的late-language context，严格复制的是Teacher EMA actor。验证相同obs、固定noise/timestep的denoising输出，以及完整固定随机流的action chunk，与Teacher一致。
2. 新W_out必须显式进入A/B/C冻结、optimizer、EMA、存档和strict-load；当前set_stage_trainability是硬编码模块列表，新模块很容易漏掉。
3. R0跳utility-only A后仍前移原2040协议槽位，保持数据采样epoch、LR和E7解冻边界。报告实际optimizer步数差。
4. 先建立canonical公共初始化再prune；若直接不创建utility层，后续随机head初始化会偏移。
5. W_out=0使第一步新attention/query分支梯度为零，这是预期的identity启动，不是断路bug。旧“所有action模块有梯度”断言需分初始/后续两阶段验证，不能靠把W_out设成随机非零绕过。
6. 标签仍代表固定Teacher敏感度，不应改名为新actor效用。新family不增加标签重算或新backbone。

是否立即训练：可现在准备精确配置与CPU/定点前向验证；若H200资源紧，等E/F完整同E400结论再占两条训练。若确有闲置名额，可以配对启动作为保留能力的工程验证，但不能提前承诺支持原utility叙事。没有理由单独训练R1并用C当唯一消融。
