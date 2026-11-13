# 2026-10-17 至 2026-10-27 实验结果汇总

按当前命名，原日志中的全传感器 Stage0 在本文称为 Stage1；历史目录和文件名保持不变。
`stage1_v2` 是另一组历史实验的原始目录名，不与上述改名合并。
本文汇总已保存的 rollout 结果，不启动新评估。

所有表格均报告官方 `test/mean_score` 的九任务等权平均，以百分数表示。
n10/n30/n50 表示每任务的环境数，不表示独立随机种子数。
评估使用 EMA、完整传感器输入、最多 500 仿真步。

## Stage1（原 Stage0）：全传感器多任务 DP

三路相机、双侧 TacRGB、本体状态和语言；训练 batch64。

| Checkpoint | n10 初筛 | n30 配对评估 |
| --- | ---: | ---: |
| E18 | 27.78% | — |
| E276 快照 | 33.33% | — |
| E300 | 28.89% | 30.37% |
| E400 | 32.22% | — |
| E500 | 31.11% | 33.33% |
| E600 | — | 33.70% |

E276 是完成 276 轮后的中途快照，并非完整 E277。
旧 n10 使用共享 RNG，后续 n30 使用独立策略 RNG 和初始状态逐位配对；两组不能合并。
E300 使用原训练/验证划分，E400/500/600 为纳入原验证集的全数据续训，保留原 normalizer。

| 任务 | E300 n30 | E500 n30 | E600 n30 |
| --- | ---: | ---: | ---: |
| Peg Insertion | 16.67% | 20.00% | 20.00% |
| USB Insertion | 16.67% | 16.67% | 10.00% |
| Power Plug Insertion | 26.67% | 23.33% | 23.33% |
| Gear Assembly | 23.33% | 20.00% | 23.33% |
| Nut/Bolt Assembly | 46.67% | 40.00% | 53.33% |
| Bulb Installation | 60.00% | 70.00% | 63.33% |
| Peg Reorientation | 46.67% | 60.00% | 53.33% |
| Object Search | 3.33% | 3.33% | 3.33% |
| Ball Sorting | 33.33% | 46.67% | 53.33% |
| 九任务均值 | 30.37% | 33.33% | 33.70% |

E500 相对 E300 增加 2.96 个百分点，配对 bootstrap 95% CI 为 [-1.85,+7.78]。
E600 相对 E500 只净增一个成功 episode，增加 0.37 个百分点，CI 为 [-4.81,+5.56]。
均未建立整体优越性的明确证据；保留 E500 EMA 为 Utility 标签 Teacher。

## 独立历史实验 stage1_v2（10 月 24 日）

n10 九任务均值：E5 5.56%、E10 6.67%、E20 15.56%、latest（完成 E26）10.00%。
该模型并非上述 E500 标签 Teacher，embedding 归档也不同。

## Stage2 Transformer / MLP（10 月 26–27 日）

两种版本均有 Utility 和 FiLM，训练 batch32、T=2；最终融合方式不同。
因此两者比较不是 Utility 消融。

| Epoch | Transformer n10 | MLP n10 | Transformer n50 × 3 评估种子 | MLP n50 × 3 评估种子 |
| --- | ---: | ---: | ---: | ---: |
| 20 | 45.56% | 41.11% | — | — |
| 50 | 43.33% | 42.22% | 44.00% ± 2.50 | 42.44% ± 3.09 |
| 100 | 41.11% | 36.67% | — | — |
| 200 | 45.56% | 43.33% | 44.22% ± 0.80 | 45.85% ± 1.34 |
| 300 | 37.78% | 37.78% | — | — |

± 是三个评估种子之间的样本标准差，单位为百分点；不覆盖训练种子波动。
n10 共 900 rollouts；n50 × 3 共 5400 rollouts，原始结果审计和 81 组初始状态/观测配对通过。
E50/E200 在初筛后选取，不能称作完全独立的确认性实验。

| 任务 | Transformer E50 | MLP E50 | Transformer E200 | MLP E200 |
| --- | ---: | ---: | ---: | ---: |
| Peg Insertion | 51.33% | 41.33% | 37.33% | 25.33% |
| USB Insertion | 29.33% | 25.33% | 26.00% | 18.00% |
| Power Plug Insertion | 52.67% | 44.00% | 48.67% | 34.67% |
| Gear Assembly | 42.00% | 40.00% | 30.00% | 28.67% |
| Nut/Bolt Assembly | 38.00% | 36.67% | 40.67% | 41.33% |
| Bulb Installation | 35.33% | 44.00% | 68.67% | 67.33% |
| Peg Reorientation | 52.00% | 50.67% | 54.67% | 50.00% |
| Object Search | 6.00% | 16.00% | 11.33% | 62.67% |
| Ball Sorting | 89.33% | 84.00% | 80.67% | 84.67% |
| 九任务均值 | 44.00% | 42.44% | 44.22% | 45.85% |

同 epoch 的 MLP-minus-Transformer 差值：E50 -1.56pp，条件配对 CI [-4.30,+1.19]；
E200 +1.63pp，CI [-1.33,+4.59]。尚不能判断融合方式谁更好。
MLP E50→E200 的均值提升主要来自 Search，其余八任务均值 45.75%→43.75%。
Search 的 MLP E200 官方成功数为 94/150，最终步为 19/150；最终步仅作稳定性诊断。

## Transformer 新增早期／后期评估（10 月 27 日）

27/27 任务已完成，共 1350 rollouts，无报告失败；n50、单个评估种子。
以下 E50/E200 取自上一轮相同 seed0 作参照，不重新推理旧模型。

| Epoch | n50 seed0 九任务均值 |
| --- | ---: |
| 1（新增） | 6.44% |
| 10（新增） | 26.00% |
| 50（已有） | 41.11% |
| 200（已有） | 43.56% |
| 574（新增） | 41.11% |

E1 仅训练 Utility，动作 DP 尚未更新；E574 为完成 574 轮的 latest。
E574 的 Bulb 为 86%、Sorting 为 82%，Peg/USB 各 18%、Search 2%。
没有观察到其整体均值超过 E50/E200；单个评估种子不能估计种子间标准差。

## 结果来源与比较边界

原始根目录：`/data/wangzihao/outputs/manifeel/`。

- `eval/full_sensor_stage0_batch64_n10_steps500_seed100000_20261018/report.md`
- `eval/full_sensor_stage0_batch64_epochs300_400_500_n10_steps500_seed100000_20261019/report.md`
- `eval/full_sensor_epoch300_vs500_paired_n30_steps500_20261019/report.md`
- `eval/full_sensor_epoch600_vs500_paired_n30_steps500_20261020/report.md`
- `stage1_v2_teacher_batch32_rollout10_20261024/results.md`
- `eval/stage2_t2_10ckpt_n10_steps500_20261026/results.md`
- `eval/stage2_t2_e50_e200_n50_3seeds_steps500_20261027/results.md`
- `eval/stage2_transformer_early_late_n50_3seeds_steps500_20261027/results.md`

最后一个目录沿用旧名，实际最终协议只有一个评估种子。
Stage1 与 Stage2 的环境数、种子覆盖、训练 batch/预算、初始化和架构不同，
跨阶段点估计差距不能归因于 Utility；需要匹配训练对照和匹配评估。
