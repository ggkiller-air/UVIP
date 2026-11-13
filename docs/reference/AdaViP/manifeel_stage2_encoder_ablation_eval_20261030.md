# Stage2 编码器消融评测（S0–S4）

后续评测默认 **env10**；已完成的32项env50结果直接保留，尚未完成的76项改为env10。本轮S2/S3/S4共108项任务，计划2360条rollout。

协议：每条最多500步；EMA；完整传感器；T=2；100步DDPM；环境种子100000、策略种子42；单评测种子。

主指标为官方 `test/mean_score`。每个已完成单元格注明实际环境数。Avg SR为九任务成功率的等权平均，九任务完成前不计算；混合env10/env50行也按任务等权，不能按rollout数加权。不同环境数的估计精度不同。

S0为最初版Stage2 Transformer（保留Utility/FiLM），引用原有env10评测；S1为ResNet全程冻结策略，补充env10评测。S2为共享编码器、ResNet从C阶段以1e-5训练；S3为独立E500初始化Action编码器；S4为独立随机初始化Action ResNet/时序投影。S3/S4从B阶段训练。

代码：`81579c080e6d` 加保留的本地评测修复。checkpoint直连下载，不做哈希校验。

更新时间：2026-10-30T13:01:26.343962+00:00。

| 策略 | Epoch | 已完成任务 | peg_insertion | usb_insertion | power_plug_insertion | gear_assembly | nut_bolt_assembly | bulb_installation | peg_reorientation | object_search | ball_sorting | Avg SR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| <span style="display:block;background-color:#dcfce7;color:#166534;">S0 原版Transformer</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">20</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">9/9</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">50.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">70.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">70.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">50.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">20.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">20.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">40.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">10.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">80.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">45.56%</span> |
| S1 | 20 | 9/9 | 50.00% (n=10) | 60.00% (n=10) | 60.00% (n=10) | 40.00% (n=10) | 30.00% (n=10) | 0.00% (n=10) | 30.00% (n=10) | 0.00% (n=10) | 80.00% (n=10) | 38.89% |
| S2 | 20 | 9/9 | 40.00% (n=50) | 32.00% (n=50) | 50.00% (n=50) | 34.00% (n=50) | 16.00% (n=50) | 22.00% (n=50) | 40.00% (n=50) | 2.00% (n=50) | 72.00% (n=50) | 34.22% |
| S3 | 20 | 9/9 | 36.00% (n=50) | 16.00% (n=50) | 54.00% (n=50) | 34.00% (n=50) | 16.00% (n=50) | 18.00% (n=50) | 38.00% (n=50) | 0.00% (n=50) | 74.00% (n=50) | 31.78% |
| S4 | 20 | 9/9 | 28.00% (n=50) | 24.00% (n=50) | 42.00% (n=50) | 36.00% (n=50) | 18.00% (n=50) | 24.00% (n=50) | 44.00% (n=50) | 10.00% (n=50) | 52.00% (n=50) | 30.89% |
| &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; |
| <span style="display:block;background-color:#dcfce7;color:#166534;">S0 原版Transformer</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">50</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">9/9</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">40.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">40.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">20.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">60.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">50.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">30.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">50.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">10.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">90.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">43.33%</span> |
| S1 | 50 | 9/9 | 60.00% (n=10) | 30.00% (n=10) | 30.00% (n=10) | 40.00% (n=10) | 50.00% (n=10) | 30.00% (n=10) | 50.00% (n=10) | 0.00% (n=10) | 60.00% (n=10) | 38.89% |
| S2 | 50 | 9/9 | 56.00% (n=50) | 38.00% (n=50) | 40.00% (n=50) | 42.00% (n=50) | 38.00% (n=50) | 40.00% (n=10) | 60.00% (n=10) | 0.00% (n=10) | 70.00% (n=10) | 42.67% |
| S3 | 50 | 9/9 | 50.00% (n=10) | 40.00% (n=10) | 50.00% (n=10) | 30.00% (n=10) | 50.00% (n=10) | 30.00% (n=10) | 60.00% (n=10) | 0.00% (n=10) | 70.00% (n=10) | 42.22% |
| S4 | 50 | 9/9 | 30.00% (n=10) | 50.00% (n=10) | 50.00% (n=10) | 40.00% (n=10) | 40.00% (n=10) | 20.00% (n=10) | 70.00% (n=10) | 10.00% (n=10) | 30.00% (n=10) | 37.78% |
| &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; |
| <span style="display:block;background-color:#dcfce7;color:#166534;">S0 原版Transformer</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">100</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">9/9</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">30.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">60.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">40.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">30.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">50.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">30.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">40.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">0.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">90.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">41.11%</span> |
| S1 | 100 | 9/9 | 60.00% (n=10) | 60.00% (n=10) | 60.00% (n=10) | 50.00% (n=10) | 30.00% (n=10) | 40.00% (n=10) | 50.00% (n=10) | 0.00% (n=10) | 70.00% (n=10) | 46.67% |
| S2 | 100 | 9/9 | 40.00% (n=10) | 50.00% (n=10) | 60.00% (n=10) | 60.00% (n=10) | 30.00% (n=10) | 30.00% (n=10) | 60.00% (n=10) | 0.00% (n=10) | 50.00% (n=10) | 42.22% |
| S3 | 100 | 9/9 | 50.00% (n=10) | 0.00% (n=10) | 60.00% (n=10) | 30.00% (n=10) | 50.00% (n=10) | 30.00% (n=10) | 30.00% (n=10) | 0.00% (n=10) | 60.00% (n=10) | 34.44% |
| S4 | 100 | 9/9 | 30.00% (n=10) | 10.00% (n=10) | 30.00% (n=10) | 40.00% (n=10) | 50.00% (n=10) | 20.00% (n=10) | 60.00% (n=10) | 10.00% (n=10) | 60.00% (n=10) | 34.44% |
| &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; |
| <span style="display:block;background-color:#dcfce7;color:#166534;">S0 原版Transformer</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">200</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">9/9</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">40.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">20.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">40.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">30.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">70.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">70.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">50.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">0.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">90.00% (n=10)</span> | <span style="display:block;background-color:#dcfce7;color:#166534;">45.56%</span> |
| S1 | 200 | 9/9 | 40.00% (n=10) | 10.00% (n=10) | 60.00% (n=10) | 30.00% (n=10) | 40.00% (n=10) | 80.00% (n=10) | 50.00% (n=10) | 0.00% (n=10) | 80.00% (n=10) | 43.33% |
| S2 | 200 | 9/9 | 30.00% (n=10) | 20.00% (n=10) | 50.00% (n=10) | 50.00% (n=10) | 20.00% (n=10) | 50.00% (n=10) | 50.00% (n=10) | 0.00% (n=10) | 60.00% (n=10) | 36.67% |
| S3 | 200 | 9/9 | 40.00% (n=10) | 0.00% (n=10) | 40.00% (n=10) | 40.00% (n=10) | 40.00% (n=10) | 70.00% (n=10) | 40.00% (n=10) | 0.00% (n=10) | 80.00% (n=10) | 38.89% |
| S4 | 200 | 9/9 | 10.00% (n=10) | 0.00% (n=10) | 50.00% (n=10) | 40.00% (n=10) | 30.00% (n=10) | 20.00% (n=10) | 60.00% (n=10) | 0.00% (n=10) | 50.00% (n=10) | 28.89% |

S0历史结果来源：`/data/wangzihao/outputs/manifeel/eval/stage2_t2_10ckpt_n10_steps500_20261026/results.json`；仅引用Transformer分支的E20/E50/E100/E200，未启动S0重测。

本轮运行目录：`/data/wangzihao/outputs/manifeel/eval/stage2_encoder_ablation_s234_e20_e50_e100_e200_n50_seed42_20261030`。详细进度见`status.json`；逐任务日志见`logs/`。目录名中的n50为历史名称，实际环境数以本表和每项evaluation.json为准。

## Stage0 Teacher 选择与 SR 汇总

这里的 **Stage0 Teacher** 是全传感器多任务 reference policy（训练batch64），与上表的 **S0（最初版Stage2 Transformer）** 是两个模型。历史汇报中也曾将这个Stage0称为Stage1；此处沿用Stage0命名。

当时正式测过 **6个checkpoint：E18、E276快照、E300、E400、E500、E600**。下表共8组评测设置：前五行env10初筛，后三行env30配对评测；E600没有这一轮env10结果。所有SR使用官方`test/mean_score`，完整传感器、EMA、最多500步、100步DDPM；Avg SR按九任务等权平均。

| Checkpoint | 环境数/任务 | peg_insertion | usb_insertion | power_plug_insertion | gear_assembly | nut_bolt_assembly | bulb_installation | peg_reorientation | object_search | ball_sorting | Avg SR（成功总数） | 选择记录 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [E18](/data/wangzihao/checkpoints/manifeel/full_sensor_stage0_batch64_20261018/checkpoints/epoch18.ckpt) | 10 | 40.00% | 10.00% | 20.00% | 20.00% | 10.00% | 0.00% | 10.00% | 50.00% | 90.00% | 27.78%（25/90） | 验证loss最优的早期候选 |
| [E276快照](/data/wangzihao/checkpoints/manifeel/full_sensor_stage0_batch64_20261018/checkpoints/latest.ckpt) | 10 | 30.00% | 10.00% | 30.00% | 20.00% | 30.00% | 70.00% | 50.00% | 0.00% | 60.00% | 33.33%（30/90） | 当时的latest；epoch276/step299000/cursor368 |
| [E300](/data/wangzihao/checkpoints/manifeel/full_sensor_stage0_batch64_epochs300_400_500_20261019/checkpoints/epoch300.ckpt) | 10 | 30.00% | 10.00% | 20.00% | 10.00% | 40.00% | 50.00% | 50.00% | 0.00% | 50.00% | 28.89%（26/90） | 原训练/验证划分末期候选 |
| [E400](/data/wangzihao/checkpoints/manifeel/full_sensor_stage0_batch64_epochs300_400_500_20261019/checkpoints/epoch400.ckpt) | 10 | 10.00% | 10.00% | 30.00% | 10.00% | 40.00% | 60.00% | 60.00% | 0.00% | 70.00% | 32.22%（29/90） | E300/400/500三者的env10初筛最高 |
| [E500](/data/wangzihao/checkpoints/manifeel/full_sensor_stage0_batch64_epochs300_400_500_20261019/checkpoints/epoch500.ckpt) | 10 | 10.00% | 10.00% | 30.00% | 20.00% | 20.00% | 80.00% | 50.00% | 0.00% | 60.00% | 31.11%（28/90） | 后续进入env30配对比较 |
| &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; |
| [E300](/data/wangzihao/checkpoints/manifeel/full_sensor_stage0_batch64_epochs300_400_500_20261019/checkpoints/epoch300.ckpt) | 30 | 16.67% | 16.67% | 26.67% | 23.33% | 46.67% | 60.00% | 46.67% | 3.33% | 33.33% | 30.37%（82/270） | 与E500配对的对照 |
| [**E500 EMA（选定Teacher）**](/data/wangzihao/checkpoints/manifeel/full_sensor_stage0_batch64_epochs300_400_500_20261019/checkpoints/epoch500.ckpt) | 30 | 20.00% | 16.67% | 23.33% | 20.00% | 40.00% | 70.00% | 60.00% | 3.33% | 46.67% | 33.33%（90/270） | **Stage2 Utility标签来源；90/270成功** |
| [E600](/data/wangzihao/checkpoints/manifeel/full_sensor_stage0_batch64_epoch600_20261020/checkpoints/epoch600.ckpt) | 30 | 20.00% | 10.00% | 23.33% | 23.33% | 53.33% | 63.33% | 53.33% | 3.33% | 53.33% | 33.70%（91/270） | 复用已保存E500对照；91/270成功 |

**最终选择：E500 EMA**。在env30配对评测中，E500为33.33%，高于E300的30.37%；E600为33.70%，比E500仅多1个成功episode（+0.37个百分点），且USB、Bulb、Reorientation的点估计下降，因此继续保留E500作为Utility标签Teacher。这是当时的实际选择，并非已证明E500统计显著优于其他候选。

口径说明：旧env10初筛的共享随机数会被环境初始化重设；env30配对评测使用独立策略RNG（42）并检查初始物理状态/传感器逐位一致，二者不合并。E600直接对照既存E500结果，没有重复运行E500。E400及以后纳入原验证集续训并保留原normalizer，因而跨epoch比较也包含训练数据设置变化。

原始结果：[E18/E276 env10 report](/data/wangzihao/outputs/manifeel/eval/full_sensor_stage0_batch64_n10_steps500_seed100000_20261018/report.md)；[E300/E400/E500 env10 report](/data/wangzihao/outputs/manifeel/eval/full_sensor_stage0_batch64_epochs300_400_500_n10_steps500_seed100000_20261019/report.md)；[E300/E500 env30 report](/data/wangzihao/outputs/manifeel/eval/full_sensor_epoch300_vs500_paired_n30_steps500_20261019/report.md)；[E500/E600 env30 report](/data/wangzihao/outputs/manifeel/eval/full_sensor_epoch600_vs500_paired_n30_steps500_20261020/report.md)。

## S1 补充与 L1/L2 语言条件实验（env10）

本次远端现有10个checkpoint，90项任务/900条rollout：S1 E20/E50/E100，L1 E50/E100/E200/E300，L2 E50/E100/E200。S1结果填入上方S0–S4表；原清单缺少S1 E200和L2 E300；S1 E200已于10月31日补充评测，L2 E300仍保留空值。

本次统一env10、九任务、EMA及训练normalizer、完整传感器、T=2、最多500步、100步DDPM；环境种子100000，独立策略RNG种子42。每项初始物理状态与传感器输入对照历史env10参考；各分支使用各自训练配置对应的冻结语言embedding归档。SR使用官方`test/mean_score`，Avg SR仅在九任务完成后计算任务等权均值。

L1：先融合六路传感器为z，再拼接语言经MLP输出策略条件。L2：语言经MLP产生gamma/beta，对z做FiLM调制。两者从头训练、batch64、不含Stage2 Utility或Attention；与Stage2的比较包含训练设置和架构变化。

| 模型 | Epoch | 已完成任务 | peg_insertion | usb_insertion | power_plug_insertion | gear_assembly | nut_bolt_assembly | bulb_installation | peg_reorientation | object_search | ball_sorting | Avg SR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | 50 | 9/9 | 20.00% (n=10) | 30.00% (n=10) | 20.00% (n=10) | 10.00% (n=10) | 50.00% (n=10) | 40.00% (n=10) | 60.00% (n=10) | 100.00% (n=10) | 70.00% (n=10) | 44.44% |
| L2 | 50 | 9/9 | 50.00% (n=10) | 60.00% (n=10) | 30.00% (n=10) | 40.00% (n=10) | 30.00% (n=10) | 40.00% (n=10) | 60.00% (n=10) | 0.00% (n=10) | 70.00% (n=10) | 42.22% |
| &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; |
| L1 | 100 | 9/9 | 40.00% (n=10) | 30.00% (n=10) | 0.00% (n=10) | 0.00% (n=10) | 40.00% (n=10) | 20.00% (n=10) | 60.00% (n=10) | 90.00% (n=10) | 80.00% (n=10) | 40.00% |
| L2 | 100 | 9/9 | 30.00% (n=10) | 10.00% (n=10) | 40.00% (n=10) | 50.00% (n=10) | 20.00% (n=10) | 40.00% (n=10) | 30.00% (n=10) | 0.00% (n=10) | 90.00% (n=10) | 34.44% |
| &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; |
| L1 | 200 | 9/9 | 40.00% (n=10) | 40.00% (n=10) | 10.00% (n=10) | 10.00% (n=10) | 40.00% (n=10) | 40.00% (n=10) | 50.00% (n=10) | 90.00% (n=10) | 100.00% (n=10) | 46.67% |
| L2 | 200 | 9/9 | 30.00% (n=10) | 10.00% (n=10) | 60.00% (n=10) | 40.00% (n=10) | 40.00% (n=10) | 40.00% (n=10) | 40.00% (n=10) | 0.00% (n=10) | 80.00% (n=10) | 37.78% |
| &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; |
| L1 | 300 | 9/9 | 20.00% (n=10) | 20.00% (n=10) | 20.00% (n=10) | 10.00% (n=10) | 50.00% (n=10) | 20.00% (n=10) | 50.00% (n=10) | 90.00% (n=10) | 100.00% (n=10) | 42.22% |
| L2 | 300 | 未上传 | — | — | — | — | — | — | — | — | — | — |
| &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; |
| L1 | 400 | 9/9 | 20.00% (n=10) | 30.00% (n=10) | 20.00% (n=10) | 10.00% (n=10) | 40.00% (n=10) | 20.00% (n=10) | 60.00% (n=10) | 90.00% (n=10) | 60.00% (n=10) | 38.89% |
| &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; | &nbsp; |
| L1 | 500 | 9/9 | 20.00% (n=10) | 20.00% (n=10) | 20.00% (n=10) | 10.00% (n=10) | 40.00% (n=10) | 30.00% (n=10) | 70.00% (n=10) | 90.00% (n=10) | 70.00% (n=10) | 41.11% |

本轮持久化目录：`/data/wangzihao/outputs/manifeel/eval/s1_language_l1_l2_env10_steps500_20261030`。`status.json`记录队列进度，`download/`和`logs/`保存独立日志；仅补充新结果，原S0、S2/S3/S4和Stage0 Teacher选择结果保留。

## L1 E50 / E200 复评（env50）

本轮仅重测L1 E50与E200，每任务50个环境：2 checkpoints × 9 tasks × 50 = 900条rollout。沿用保存的EMA/normalizer、完整传感器、T=2、action8、horizon16、100步DDPM、最多500步；单评测种子（环境100000、独立策略RNG42）。

两个checkpoint在动作执行前均检查初始物理状态与传感器输入，匹配既存同种子的env50参考。SR使用官方`test/mean_score`；Avg SR是九任务等权平均，仅在九任务全部完成后计算。原env10结果保留在前表，以下单独记录env50，不与env10合并。

本轮更新时间：2026-10-30T14:22:32.110866+00:00。

| Checkpoint | 环境数/任务 | 已完成任务 | peg_insertion | usb_insertion | power_plug_insertion | gear_assembly | nut_bolt_assembly | bulb_installation | peg_reorientation | object_search | ball_sorting | Avg SR（env50） | 历史 Avg SR（env10） |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L1 E50 | 50 | 9/9 | 38.00% | 34.00% | 34.00% | 22.00% | 16.00% | 20.00% | 58.00% | 100.00% | 88.00% | 45.56% | 44.44% |
| L1 E200 | 50 | 9/9 | 30.00% | 22.00% | 14.00% | 14.00% | 38.00% | 36.00% | 60.00% | 90.00% | 78.00% | 42.44% | 46.67% |

本轮持久化目录：`/data/wangzihao/outputs/manifeel/eval/l1_e50_e200_env50_steps500_seed100000_20261030`。实时状态见`status.json`；逐任务日志、原始轨迹和CSV/JSON均独立保存。

## 10月31日补充评测（env10）

S1 E200及L1 E400/E500直连下载，禁用代理，不做checkpoint哈希验证。共3 checkpoints × 9 tasks × 10 env = 270条rollout；结果分别填入上方S1与L1表。沿用已验证的冻结推理源码、EMA/normalizer、T=2、完整传感器、100步DDPM及最多500步；环境种子100000、独立策略RNG42，初始状态和传感器对照历史env10参考。SR为官方`test/mean_score`，九任务完整后才计算等权Avg SR。

更新时间：2026-10-31T04:00:07.323196+00:00；已完成27/27任务。

本轮持久化目录：`/data/wangzihao/outputs/manifeel/eval/s1_e200_l1_e400_e500_env10_steps500_20261031`；`status.json`、`summary.json`、`task_results.csv`及原始轨迹独立保存。

## 当前 Stage1 Teacher 选择（2026-10-31）

用户确认选择 **语言条件 L1 E50 EMA** 作为后续 Stage1 teacher policy。
Checkpoint：[L1 E50](../../../code/AdaViP/checkpoints/language_conditioning_t2_batch64_seed42_20261028/l1/checkpoints/epoch50.ckpt)。

| L1 checkpoint | Avg SR（env10） | Avg SR（env50） | 当前决定 |
| --- | --- | --- | --- |
| **E50 EMA** | 44.44%（40/90） | **45.56%（205/450）** | **选为Stage1 teacher** |
| E100 EMA | 40.00%（36/90） | 未测 | 保留历史结果 |
| E200 EMA | 46.67%（42/90） | 42.44%（191/450） | 保留历史结果 |
| E300 EMA | 42.22%（38/90） | 未测 | 保留历史结果 |
| E400 EMA | 38.89%（35/90） | 未测 | 保留历史结果 |
| E500 EMA | 41.11%（37/90） | 未测 | 保留历史结果 |

L1 E50与E200的env50直接比较中，E50多14次成功（+3.11个百分点）；
E400/E500的env10结果也没有显示延长训练的稳定收益。
因此选择较早的E50合理，但当前单评测种子不足以宣称统计显著优势；
E400/E500仅有env10，不能把它们与E50的env50当作同等精度的比较。
未来可优先考察E10/20/30/40/50的细粒度检查点，这是下一轮实验设想；当前不启动重训或修改训练时长。
现有500-epoch学习率调度下的E50表现，也不能直接保证改成50-epoch总预算后效果相同。

S1是Stage2编码器消融：从历史E500 teacher继承编码器和normalizer，五路ResNet全程冻结且保持eval模式，
其余编码器部分从C阶段（E7起）训练；Utility、FiLM、cross-attention和动作策略仍保留。
S0在C阶段解冻包括ResNet在内的共享编码器。S1并非冻结整个编码器。
同epoch宏平均（env10）：S0/S1在E20为45.56%/38.89%，E50为43.33%/38.89%，
E100为41.11%/46.67%，E200为45.56%/43.33%；当前没有一致赢家，后续再考虑重训。

以上为当前Stage1 teacher选择。前面的历史Stage0 E500仍是已完成Stage2实验实际使用的初始化/Utility标签来源；
本次记录不会把既有模型或标签追溯性改为L1 E50，也没有启动新训练或重做标签。

<!-- BEGIN L1_DROPOUT10_ENV10_20261101 -->
## L1 dropout10 batch32 E20–E100（env10，2026-11-01）

5 checkpoints × 9 tasks × 10 env = 450条rollout。与上方历史L1 batch64/500epoch实验分开记录；本轮是batch32、100epoch预算、dropout10分支。Dropout仅用于训练，推理调用eval模式。checkpoint按ModelScope原始目录保存，所有下载禁用代理。

协议：九任务，每任务10个环境；保存的EMA与normalizer；完整传感器；T=2、horizon16、action8、100步DDPM；最多500步；环境种子100000、独立策略RNG42；无视频。初始物理状态与传感器逐位对照历史env10参考。SR使用官方`test/mean_score`；Avg SR仅在九任务完成后计算等权均值。单评测种子，不报告种子SD。

更新时间：2026-11-01T09:02:58.191879+00:00。

| 模型 | Epoch | 已完成任务 | peg_insertion | usb_insertion | power_plug_insertion | gear_assembly | nut_bolt_assembly | bulb_installation | peg_reorientation | object_search | ball_sorting | Avg SR |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| l1_dropout10 | 20 | 9/9 | 0.00% (n=10) | 0.00% (n=10) | 20.00% (n=10) | 10.00% (n=10) | 30.00% (n=10) | 10.00% (n=10) | 30.00% (n=10) | 0.00% (n=10) | 40.00% (n=10) | 15.56%（14/90） |
| l1_dropout10 | 40 | 9/9 | 10.00% (n=10) | 0.00% (n=10) | 0.00% (n=10) | 10.00% (n=10) | 0.00% (n=10) | 30.00% (n=10) | 50.00% (n=10) | 0.00% (n=10) | 30.00% (n=10) | 14.44%（13/90） |
| l1_dropout10 | 60 | 9/9 | 20.00% (n=10) | 10.00% (n=10) | 30.00% (n=10) | 10.00% (n=10) | 10.00% (n=10) | 20.00% (n=10) | 40.00% (n=10) | 0.00% (n=10) | 20.00% (n=10) | 17.78%（16/90） |
| l1_dropout10 | 80 | 9/9 | 0.00% (n=10) | 20.00% (n=10) | 10.00% (n=10) | 20.00% (n=10) | 30.00% (n=10) | 20.00% (n=10) | 50.00% (n=10) | 0.00% (n=10) | 20.00% (n=10) | 18.89%（17/90） |
| l1_dropout10 | 100 | 9/9 | 0.00% (n=10) | 10.00% (n=10) | 10.00% (n=10) | 10.00% (n=10) | 20.00% (n=10) | 10.00% (n=10) | 50.00% (n=10) | 0.00% (n=10) | 20.00% (n=10) | 14.44%（13/90） |

本轮持久化目录：`/data/wangzihao/outputs/manifeel/eval/l1_dropout10_future_k4_batch32_env10_steps500_20261101`；`plan.json`、`status.json`、`summary.json`、`task_results.csv`、逐任务日志及原始轨迹均独立保存。
<!-- END L1_DROPOUT10_ENV10_20261101 -->
