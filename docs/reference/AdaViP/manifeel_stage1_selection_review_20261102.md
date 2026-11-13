# Stage1 选择复核（2026-11-02）

建议保留已选定的 **L1 E50 EMA，无输入 dropout、无 Future 辅助目标**，作为完整输入动作 teacher。本次是结果与协议复核；没有新训练、修改 checkpoint 或重建 Stage2 标签。

## 已完成结果

新 batch64/E500 系列已完成14个模型、126项任务、1260条 rollout，零评测失败。以下使用官方 `test/mean_score`，均为九任务、每任务env10、最多500步、保存的EMA/normalizer、完整输入、环境种子100000及独立策略RNG42。

| 模型 | E50 | E100 | E200 |
| --- | --- | --- | --- |
| 原L1，无dropout | 44.44% | 40.00% | 46.67% |
| L1 dropout10 | 26.67% | 27.78% | 21.11% |
| Future D，V+T raw64 | 33.33% | 30.00% | 33.33% |

原L1 E50/E200已有单独env50复评：45.56%（205/450）与42.44%（191/450）。因此不能仅凭env10中E200最高而换掉E50。没有多训练种子或多评测种子证据，不宣称统计显著赢家；env10/env30/env50结果分别保留。

D在部分任务有收益，但没有九任务总体收益。E50时，原L1与D在除Object Search以外的八任务均为30/80成功；Object Search分别10/10与0/10。该拆分只作诊断，不替代九任务主指标。所有本轮Future checkpoint的Object Search均为0/10，不能把Future结论外推为所有表示学习目标都无效。

## 同epoch训练与评测核对

直接读取原L1、L1 dropout、Future D三个E50 checkpoint：数据manifest指纹一致；48个normalizer张量逐项完全相同；global_step与EMA step均55700；各任务累计采样次数完全一致。batch64、500-epoch预算、AdamW配置、warmup500一致。原L1与dropout配置差异集中于workspace/encoder入口、full-input probability及运行路径/resume字段。

共同策略、语言编码器、数据集和schema推理源码相同；workspace增加了可覆盖的mask采样入口及日志。冻结语言embedding归档逐字节相同。此前原L1 E50通过同一冻结评测器复测Object Search，轨迹与历史参考完全一致。上述检查缩小了数据/normalizer/评测路径差异，不能证明所有训练实现无误或确定下降的唯一原因。

审计证据：运行目录 `diagnostics/stage1_selection_20261102/{matched_e50_audit.json,audit.py,audit.log}`。

## L0 E500 的重要口径更正

用户确认L0指历史选定的Stage0 E500。直接读取该checkpoint的配置和EMA状态：`full_input_probability=0.8`，保存的实际概率buffer为80%完整输入、其余九种移除各约2.22%。因此它训练时已有20%模态移除，不能称作“无dropout L0”。完整输入评测与训练不使用dropout是不同概念。

L0将七路token共同融合，使用可学习missing token与七个presence标记；L1采用六传感器融合后拼接语言，dropout版本将移除token/语言清零。L0和L1之间还有数据划分、normalizer、续训调度及训练历史差别；L0 E500的env30九任务均值为33.33%，不能当作同协议、只改变dropout的对照。证据：同目录 `l0_e500_audit.json`；checkpoint实际概率buffer已核验。

## 原因判断的边界

训练数据为400条演示、71,265个相邻窗口，窗口并非同等数量的独立演示。数据规模可能限制泛化，但当前没有数据量扫描，不能把dropout/Future下降直接归因于数据少；同样数据下原L1表现更好。恢复batch64/E500后仍下降，也不能继续用旧batch32/E100比较中的batch/预算变化解释本轮差距。

dropout10不是逐特征10%的nn.Dropout，而是90%完整样本、10%均分九种移除：单个视觉/触觉/状态/语言，以及整组视觉/触觉。缺状态、缺语言或缺整组视觉会增加条件动作预测的歧义；共享参数下目标干扰是候选机制，尚未通过逐mask训练对照或梯度分析验证。模态移除主要服务缺模态稳健性，不能假定完整输入成功率随之提高。[ModDrop](https://arxiv.org/abs/1501.00102)；多目标梯度干扰的相关研究：[PCGrad](https://papers.nips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)。

若后续要对无dropout L1施加缺模态干预来生成Utility标签，须单独验证：缺模态输入对它属于训练分布之外，损失差不能自动解释为可靠的传感器边际价值。已完成Stage2实验实际使用的历史L0 E500初始化/标签来源保持原始标注。

## 环境种子与结果选择

实际调用是 `runner.run -> env.seed(test_seed) -> env.reset()`；wrapper为整个进程的Python/NumPy/PyTorch RNG设种子，任务reset使用形状含`num_envs`的批量随机张量。当前一个任务的seed100000生成整批env10的不同初始条件，并没有逐环境设置100000+i。策略扩散采样另用独立Generator(seed42)。env10是一个评测种子下的10条rollout，不是10个独立seed。

改变环境数可能改变随机数分配和策略批量采样；不能默认env50的前10个等同env10。复现应固定任务、环境数、环境/策略种子及代码，并核验保存的初始状态/传感器。当前同协议checkpoint间已做逐位配对核验。

成功视频可以明确标作定性案例。任务子集如用于明确研究问题，应公开任务清单与筛选规则，所有方法统一条件，并保留完整九任务成绩；根据已观察成功结果挑环境/种子，再称总体成功率，会产生选择偏差。当前没有执行此类筛选，也未启动新的seed搜索。
