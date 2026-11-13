# 跨benchmark架构复核与两项最小改进建议

2026-11-12。只检查本机既有代码/轨迹/报告；未访问H200、未训练、未启动GPU或修改运行源。以下为独立审计，供主agent合并。

## 源码版本核对

报告中的FTP/VTLA源码链接使用当前工作树以便阅读；随后逐文件SHA256比对确认，下列6个文件与**已跑正式评测的冻结快照完全一致**：FTP的`integration.py`、`modulation.py`、`advanced/ftp1_run.py`、`advanced/data.py`对应[FTP adapter_source](/data/wangzihao/outputs/ftp1_uvip_paired_env100_20261107/adapter_source)；VTLA的`tabero/vtla.py`、`advanced/tabero_run.py`对应[VTLA source](/data/wangzihao/outputs/tabero_vtla_uvip_firm10k_gentle20k_env50_seed11_20261107/source)。因此所述实际接入和随评测归档的训练实现并非仅引用刚更新的未运行代码。注意：训练脚本归档一致不等于对H200历史运行二进制、依赖或优化器实际轨迹作独立认证；本轮没有访问H200，梯度裁剪造成性能差异仍是假设。

## 1. 最重要的结构区别：当前不是同一个模块在所有backbone上被验证

| 路线 | UViP接入 | 已知收益/退步 | 对架构结论的限制 |
| --- | --- | --- | --- |
| ManiFeel/Tabero DP | 新attention融合、utility-query、FiLM、新actor；复制旧encoder/normalizer | ManiFeel Full E400420/900、无utility400、无FiLM421；Tabero Gentle退步 | C保留utility-query，故“无FiLM追平”只支持该DP中的FiLM可被别的路径替代，不能推出高级模型去FiLM后utility仍发挥作用 |
| FTP-1 | 原生多专家融合前的视觉/触觉token FiLM，加action expert LoRA；无新增utility-query | tube改善、can下降，整体近持平 | utility只有FiLM出口；动作变化也可能来自LoRA。应有同预算LoRA-only训练对照 |
| VTLA | 原生Pi0前缀视觉/触觉FiLM，加原生action expert LoRA；无新增utility-query | Gentle SR提高且力度高于作者引用值 | 外部作者值不是完整本机配对；新成功不能直接等于更gentle，ManiFeel query机制也不能直接解释VTLA收益 |

源码：[Tabero DP初始化及条件路径](../../../code/AdaViP/adavip/tabero/uvip.py:50)、[FTP接入/LoRA范围](../../../code/AdaViP/adavip/ftp1/integration.py:47)、[FTP模块定义](../../../code/AdaViP/adavip/ftp1/modulation.py:14)、[VTLA FiLM路径](../../../code/AdaViP/adavip/tabero/vtla.py:22)、[VTLA可训练范围](../../../code/AdaViP/adavip/tabero/vtla.py:63)。

**跨架构贡献目前应写成“不同接入下的utility条件化尝试”，不能把同一套query/FiLM因果机制外推到所有模型。** 若D/C表明主要收益来自query，这实际上提示高级模型的现有接入可能没有移植到有效路径，需另作验证；现在直接把utility注入大模型query是新架构假设，不是已证实修复。

## 2. 可证伪的失效解释

### A. 完整Teacher行为没有在DP Stage2起点保留；强Teacher容易被重训扰动

Tabero明确只复制encoder/normalizer，U-Net保持新初始化，旧conditioning也被新attention输出替代。FiLM零初始化仅保证局部token变换初始identity，不保证整个动作函数identity。新融合/新actor可让弱基线变好，也会让强Teacher原有抓持过渡变差。

这能解释跨benchmark方向不一致的可能性，但并未证明所有收益都是重训。关键反证是：匹配训练的E若明显弱于Full，说明共有新融合/重训不能解释全部收益；若E追平，则需要收缩utility/FiLM贡献。FTP/VTLA本来就保留原Teacher并零初始化新增调制，因此不能拿“没有完整Teacher初始化”直接解释它们的失败，只能检查后续LoRA与调制漂移。

### B. Tabero不是“握力太低”一个标量问题，而是状态与力—开度过渡不协调

已有实证：task8原主实验23条lost在chunk边界出现预测squeeze突降、单指目标张开与接触丢失；新5案例先抬起后掉落。索引5 Teacher约18–20N稳定成功，而Student先约62N再降约19N时掉落。相同目标力对应的实测力/滤波/开度状态不同。

保持上一时刻完整FiLM系数仍未恢复高力，而保持context在4/5处恢复；旧state在3处明显有效、另1处腕相机/触觉有效。因此先惩罚FiLM系数时间变化并没有对准已确认主因。强制高力、firm prompt、单边禁止额外张开也没有证明Gentle修复（task8 3→4且仅1共同成功；task5 9→9）。必须允许合法释放。

[定点证据及完整反事实](failure_attribution_and_fixes.md:1)。证据是局部干预与控制律通道，不足以将context/state敏感性称作状态传感器坏了或任务阶段分类错误。

### C. 标签目标与想证明的物理性质并不相同，而且不同backbone目标不同

- FTP使用有效8维action mask，在120D空间里排除了无效padding；不能把VTLA padding风险套用FTP。[FTP loss](../../../code/AdaViP/adavip/ftp1/modulation.py:78)、[数据mask](../../../code/AdaViP/adavip/advanced/data.py:150)。
- Tabero DP使用7维position权重1、6维force权重0.1的13维目标；utility是该Teacher模仿损失的mask差，不是稳定抓取或Gentle评分。[DP loss](../../../code/AdaViP/adavip/tabero/model.py:143)。
- VTLA原生weighted_full还有19维padding，权重1；force权重0.1。不能仅据维数断言padding实际主导。好消息是**标签生成已保存每个条件的position/force/padding分量**，可无需重新跑Teacher先分解差值：`U=(7ΔLpos+0.6ΔLforce+19ΔLpadding)/32`（以实际padding权重1为前提）。[VTLA损失](../../../code/AdaViP/adavip/tabero/vtla.py:182)、[已保存components](../../../code/AdaViP/adavip/advanced/tabero_run.py:61)。本机尚未定位到这些原始label shards，因此本轮没有宣称完成分量占比测量。

有一个容易忽略的优化耦合：FTP、VTLA把utility与action参数放在同一个全局梯度裁剪里。虽然action对utility预测器detach，utility的梯度范数仍会影响全局裁剪系数，从而共同缩放送入AdamW的action/LoRA梯度。最终参数更新是否变小还取决于AdamW的一阶/二阶矩、历史裁剪系数与epsilon等，不能直接等同于学习率变小或有效更新缩小。位置：[FTP clip](../../../code/AdaViP/adavip/advanced/ftp1_run.py:196)、[VTLA clip](../../../code/AdaViP/adavip/advanced/tabero_run.py:114)。这只是确定存在的耦合通道，尚无分量梯度证据说明它造成退步。先记录裁剪前两路norm与clip系数，若极少触发或utility贡献很小就排除此解释，不先再训“分组裁剪版”。

### D. FTP输入协议差异应修正，但不是lift_can退步的充分解释

训练cache用cv2.imdecode直接保存BGR，六任务构造双相机；正式评测RGB且四任务单相机。代码：[解码](../../../code/AdaViP/adavip/advanced/data.py:63)、[相机组装](../../../code/AdaViP/adavip/advanced/data.py:152)。缓存manifest明确BGR，不能不改cache身份直接RGB后仍复用旧utility标签。若将部署RGB确定为唯一协议，Teacher打分、Student输入、缺视图mask应一致；单相机任务需同样缺视图/标签，而不是凭空补腕相机。

lift_can和insert_tube评测都有双相机，因此缺腕相机无法解释二者一降一升。Teacher也暴露于颜色差异；新RNG13四条几何补录是1000006双方失败、1000012双方成功，未复现历史差异。保留这些反证，不把FTP全部can退步归到UVIP导致滑落。

## 3. 只建议两项新训练方向，按顺序做

### R1（通用架构，优先）：保留完整Teacher动作路径的条件残差

假设：DP的重训/conditioning替换损害已有技能，真正需要的是在Teacher动作路径上补条件修正。

最小改动：继承Teacher actor、encoder和normalizer；保留原`z_teacher`给原actor；把新增融合输出通过零初始化输出投影作为残差，`z_action=z_teacher+W_zero h(...)`。初始化时在相同obs/noise/time上强制动作/去噪预测逐位等于Teacher。**只继承U-Net但将输入换成任意新融合向量不满足这一要求。** 不同时改utility定义、force权重、控制器或训练预算。先以现有D/C/F结果决定是否保留FiLM：C若持续追平、query有效，优先无FiLM版本。

必要对照是同样Teacher续训+相同残差结构的no-utility版本；两臂同预算、相同初始化，共有变动不应计作utility增益。可以先在ManiFeel完成这两臂，不同时复制到全部benchmark。验收除平均SR，还看相同初态lost/gained以及原本强任务的能力保留。

FTP/VTLA已有完整原生路径和零初始调制，暂不重做“再零初始化”。它们优先补**native action-LoRA-only**同预算对照，判断新增调制是否带来超出普通继续微调的收益。若无，则先停止扩大高级模型方案。

### R2（Tabero特定，次优先）：相邻动作块的力—开度联合一致性

假设：闭环观测变化触发大幅目标力切换，配合反馈状态导致开口；不是utility预测短时抖动本身。

最小改动：保留模型与数据，用相邻观测窗口预测重叠未来绝对时刻的力/开度目标，增加一致性监督。只比较同一绝对执行时刻的重叠命令，不能把不同时间的真实减力/释放都拉平；扩散预测须用可比噪声/时间，或重构clean action后对齐。若训练数据具备实时力、contact与release信息，可进一步约束控制律映射后的开度差；否则先做重叠动作一致性，不使用评测特权状态作模型输入。

必要对照是同样相邻窗口采样/计算预算但一致性权重0；与原数据策略差异区分。权重只设一个预先固定量级并报告，先小批check监督是否惩罚正常释放，不做大网格。验收必须同时看SR、共同成功AG/MG、chunk-boundary开度/力突变、抬起后掉落、末端合法释放。若只是更用力而SR上升，不能算Gentle改进。

**暂不建议现在训练：**统一提高力、把Gentle改firm、只平滑utility/FiLM、直接全库K8→K64、仅据padding维数重标、在所有backbone同时加新的phase网络。这些没有被当前证据选为最小必要修复。
