# ACT HyperNet 评估结果

- 状态：`completed`；更新：2026-10-15T05:14:17.084222+00:00
- Checkpoints：`checkpoints/1013ACTHyperNet/`；本轮目标：每任务 100 个有效 episode。
- 总进度：600/600；已完成样本成功：279/600。
- 启动：2026-10-15T02:19:14.634184+00:00；结束：2026-10-15T05:14:17.084206+00:00。
- 起始 seed：1010000；每个有效 episode 使用不同 seed；旧的 10 次筛选结果不合并到本轮统计。
- 已完成任务复用自：`eval_result/hypernet-100-20261014-111029/summary.json`；只运行尚未完成的任务，旧任务的原始运行时间见来源报告。
- GPU：[4]；排除：`insert_hole`、`insert_tube`。
- 本轮仅运行指定次数，不另行自动扩展。
- 调试记录：True；原始观测采样间隔：25 个动作。
- 初始化和运行异常不计为策略失败；未完成的任务不视为 0% 成功率。

| 任务 | 状态 | 成功 / 已完成 | 成功率（已完成样本） | GPU |
| --- | --- | --- | --- | --- |
| lift_can | completed | 24/100 | 24.00% | 4 |
| lift_bottle | completed | 76/100 | 76.00% | 6 |
| insert_HDMI | completed | 18/100 | 18.00% | 3 |
| pull_out_key | completed | 37/100 | 37.00% | 4 |
| put_bottle_in_shelf | completed | 24/100 | 24.00% | 4 |
| grasp_classify | completed | 100/100 | 100.00% | 4 |

## 日志与结果目录

- lift_can 本轮：`eval_result/ACT/lift_can/deploy/2026-10-15_02:19:36`（含日志、metadata、视频和 debug/ 逐步记录）。
- lift_can 本轮仿真日志：`eval_result/hypernet-six-100-20261015-021914/lift_can/lift_can-simulator.log`。
- lift_bottle 本轮：`eval_result/ACT/lift_bottle/deploy/2026-10-14_11:14:54`（含日志、metadata、视频和 debug/ 逐步记录）。
- lift_bottle 本轮仿真日志：`eval_result/hypernet-100-20261014-111029/lift_bottle/lift_bottle-simulator.log`。
- insert_HDMI 本轮：`eval_result/ACT/insert_HDMI/deploy/2026-10-14_11:10:52`（含日志、metadata、视频和 debug/ 逐步记录）。
- insert_HDMI 本轮仿真日志：`eval_result/hypernet-100-20261014-111029/insert_HDMI/insert_HDMI-simulator.log`。
- pull_out_key 本轮：`eval_result/ACT/pull_out_key/deploy/2026-10-14_15:40:12`（含日志、metadata、视频和 debug/ 逐步记录）。
- pull_out_key 本轮仿真日志：`eval_result/hypernet-100-20261014-111029/pull_out_key/pull_out_key-simulator.log`。
- put_bottle_in_shelf 本轮：`eval_result/ACT/put_bottle_in_shelf/deploy/2026-10-14_11:12:52`（含日志、metadata、视频和 debug/ 逐步记录）。
- put_bottle_in_shelf 本轮仿真日志：`eval_result/hypernet-100-20261014-111029/put_bottle_in_shelf/put_bottle_in_shelf-simulator.log`。
- grasp_classify 本轮：`eval_result/ACT/grasp_classify/deploy/2026-10-14_17:22:30`（含日志、metadata、视频和 debug/ 逐步记录）。
- grasp_classify 本轮仿真日志：`eval_result/hypernet-100-20261014-111029/grasp_classify/grasp_classify-simulator.log`。
- grasp_classify 本轮异常种子：`[{"seed": 1010000, "error": "Timeout: reset exceed time limit of 120.0 s, cost 137.20347522106022 s."}, {"seed": 1010001, "error": "Timeout: reset exceed time limit of 120.0 s, cost 134.08085960429162 s."}, {"seed": 1010002, "error": "Timeout: reset exceed time limit of 120.0 s, cost 133.87427231110632 s."}]`。

完整明细：`eval_result/hypernet-six-100-20261015-021914/summary.json`；运行期间此文件每 30 秒更新，结束后保留最终状态。

## 10 次与 100 次对比，以及前后半程

核验时间：2026-10-15。六个任务均已完成 100 个有效 episode。
前 50 / 后 50 按每个任务的有效 episode 执行顺序划分，异常 reset 不计入分母。
10 次和 100 次是两批独立 seed：前者从 `1000000` 开始，后者从 `1010000` 开始，不能把旧 10 次当成本轮最前面的 10 次。
`grasp_classify` 的三次 reset 超时被替换，其有效 seed 为 `1010003–1010102`；其他五项为 `1010000–1010099`。

| 任务 | 之前 10 次 | 本轮前 50 次 | 本轮后 50 次 | 本轮 100 次 | 100 次相对旧 10 次 |
| --- | --- | --- | --- | --- | --- |
| `lift_can` | 2/10（20%） | 17/50（34%） | 7/50（14%） | 24/100（24%） | +4 个百分点 |
| `lift_bottle` | 8/10（80%） | 35/50（70%） | 41/50（82%） | 76/100（76%） | −4 个百分点 |
| `insert_HDMI` | 2/10（20%） | 13/50（26%） | 5/50（10%） | 18/100（18%） | −2 个百分点 |
| `pull_out_key` | 5/10（50%） | 17/50（34%） | 20/50（40%） | 37/100（37%） | −13 个百分点 |
| `put_bottle_in_shelf` | 3/10（30%） | 13/50（26%） | 11/50（22%） | 24/100（24%） | −6 个百分点 |
| `grasp_classify` | 10/10（100%） | 50/50（100%） | 50/50（100%） | 100/100（100%） | 0 个百分点 |
| 六任务等权汇总 | 30/60（50%） | 145/300（48.33%） | 134/300（44.67%） | 279/600（46.5%） | −3.5 个百分点 |

### 每 10 个有效 episode 的成功数

这些是本轮 100 次的十个连续区间，各列分母均为 10，不是旧的独立 10 次筛选。

| 任务 | 1–10 | 11–20 | 21–30 | 31–40 | 41–50 | 51–60 | 61–70 | 71–80 | 81–90 | 91–100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `lift_can` | 3 | 4 | 3 | 3 | 4 | 1 | 1 | 0 | 3 | 2 |
| `lift_bottle` | 7 | 8 | 8 | 6 | 6 | 9 | 8 | 9 | 7 | 8 |
| `insert_HDMI` | 4 | 2 | 2 | 4 | 1 | 2 | 0 | 1 | 1 | 1 |
| `pull_out_key` | 2 | 4 | 2 | 5 | 4 | 4 | 5 | 5 | 4 | 2 |
| `put_bottle_in_shelf` | 2 | 1 | 3 | 3 | 4 | 3 | 4 | 1 | 2 | 1 |
| `grasp_classify` | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 | 10 |

### 目前可以确认与不能确认的结论

- 前后差异主要集中在 `lift_can`（34% → 14%）和 `insert_HDMI`（26% → 10%），不是所有任务都越跑越低；`lift_bottle` 和 `pull_out_key` 后半程反而更高。
- 六任务合并从前半程 48.33% 降到后半程 44.67%，相差约 3.67 个百分点；相对旧 10 次筛选的整体下降为 3.5 个百分点。任务间差异远大于这个整体差值。
- 每任务旧样本只有 10 次，增减一次成功即改变 10 个百分点；其中 `pull_out_key` 从 50% 降到 37% 最明显。扩大样本且更换 seed 后，旧的小样本比例不保证保持。
- 六任务逐一比较，10 次和 100 次的 checkpoint、normalizer、resolved config SHA256 均相同；记录的场景查询、触觉绑定、物理 dt、decimation、时间聚合、chunk size、输入相机和触觉配置均无差异。
- `lift_can` 前后各 50 次的罐子尺寸构成完全相同：尺寸 4 各 18 次、尺寸 5 各 18 次、尺寸 6 各 14 次。对应成功数从 `5/18、6/18、6/14` 降到 `2/18、3/18、2/14`，所以不能仅用后半程大/小罐比例不同来解释下降；抓取扰动等其他场景因素尚未排除。
- `lift_can` 后半程步数上限失败从 28 增至 41，early stop 从 5 降至 2；HDMI 两半的失败全部达到步数上限（37 次与 45 次）。这两项下降不是把初始化超时误算成 policy 失败导致的。
- 代码每个有效 episode 都执行 `policy.reset()`，重置 ACT 时间步与时间聚合缓存；目前没有证明策略在评估过程中退化，也没有排除模拟器/触觉 reset 的累积状态问题。检查范围不等于证明所有运行条件完全一致。
- 如需区分 seed 难度和运行顺序影响，下一步应选这两项的后半程失败 seed，在新进程里复测，并与相同 seed 的反序/分批运行对照；单凭前后比例不能确定根因。本次核验未启动新的仿真评估。
