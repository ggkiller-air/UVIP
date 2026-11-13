# 其余五个任务：修复环境后 HyperNet 10 次评估

## 结果

- 日期：2026-10-14；运行时间：10:18:52–11:00:12 UTC，约 41 分 20 秒。
- 本轮五个任务全部完成，每任务 **10 个有效 episode**，共 **28/50 成功**。这是小样本筛选，不是 100 次 benchmark。
- 没有重新评估 `lift_can`；继续排除 `insert_hole`、`insert_tube`；没有自动启动任何 100 次评估。
- Checkpoints：`checkpoints/1013ACTHyperNet/<task>/`；每任务使用自己的权重和 normalizer。
- 物理 GPU 3、4、6 分批并行，每个仿真器限制八个 CPU 核心和八个 simulator worker threads，数值库线程数为一。
- 本轮无启动失败、初始化替换或 rollout 异常。所有任务退出码为 0，GPU 3、4、6 已释放，cgroup OOM/OOM kill 计数均为 0。

| 任务 | 成功 / 完成 | 成功率 | GPU | 失败终止原因 |
| --- | --- | --- | --- | --- |
| `lift_bottle` | 8/10 | 80% | 3 | 两次达到 500 动作上限 |
| `insert_HDMI` | 2/10 | 20% | 4 | 八次达到 600 动作上限 |
| `pull_out_key` | 5/10 | 50% | 6 | 五次任务 early stop |
| `put_bottle_in_shelf` | 3/10 | 30% | 6 | 六次达到 300 动作上限，一次 early stop |
| `grasp_classify` | 10/10 | 100% | 3 | 无失败 |

此前同样在修复环境下测得 `lift_can` **2/10（20%）**，见 `docs/LiftCanHyperNetEval10_20261014.md`。这个结果不属于本轮五任务统计。
不要把修复前的全零结果混入本次统计。本次五个任务均已出现策略成功，但十次样本不足以证明稳定泛化能力。

## 环境和不同初始场景

- 五个任务都启用了 PhysX scene queries，左右触觉垫各有 **83 个绑定点**；不是此前零绑定的错误 headless 环境。
- 每任务使用 `1000000–1000009` 十个不同 seed，顺序 reset 同一个仿真环境；不是十种不同任务或十个同时并行的物理场景。
- 各任务的十份初始关节向量都不同；初始物体姿态、任务随机参数等保存于每 seed 的 `summary.json` 和原始观测中。
- 本轮五个 policy 都使用 head camera（模型配置 `cam_high`），不使用 wrist camera 作为模型输入；原始观测保留模拟器提供的相机流，便于 debug。
- 不修改图像预处理、时间聚合、每动作仿真步长、checkpoint 或任务成功条件，只开启额外记录。

## 成功种子

| 任务 | 成功 seed |
| --- | --- |
| `lift_bottle` | 1000000、1000001、1000003、1000004、1000005、1000006、1000008、1000009 |
| `insert_HDMI` | 1000002、1000007 |
| `pull_out_key` | 1000002、1000003、1000004、1000005、1000009 |
| `put_bottle_in_shelf` | 1000000、1000001、1000004 |
| `grasp_classify` | 1000000–1000009 全部 |

## 调试记录和核验

共保存 **11,997 个 policy 动作、601 份原始观测快照、50 个完整视频**，约 2.1 GiB。
所有 episode 的逐动作 JSONL、有限性、完整预测 chunks、种子和标准 metadata 一致性均通过核验。
完整预测 chunk 按原时间聚合和 normalizer 可复算记录的 policy 返回动作，最大绝对误差约 `2.22e-15`。
所有初始/最终观测及每 25 动作的周期观测与记录关节匹配；50 个视频均经 ffmpeg 全量解码核验。

各任务标准结果目录：

- `lift_bottle`：`eval_result/ACT/lift_bottle/deploy/2026-10-14_10:19:15/`
- `insert_HDMI`：`eval_result/ACT/insert_HDMI/deploy/2026-10-14_10:21:16/`
- `pull_out_key`：`eval_result/ACT/pull_out_key/deploy/2026-10-14_10:23:16/`
- `put_bottle_in_shelf`：`eval_result/ACT/put_bottle_in_shelf/deploy/2026-10-14_10:35:36/`
- `grasp_classify`：`eval_result/ACT/grasp_classify/deploy/2026-10-14_10:37:26/`

每个目录包含 `metadata.json`、`log.log`、`video/`，以及：

- `debug/results.md`、`debug/summary.json`：逐 seed 结果、绑定点、checkpoint SHA256 和执行配置。
- `debug/seed-<seed>/steps.jsonl`：逐动作关节状态、执行目标、跟踪误差、触觉深度、物体和末端姿态。
- `debug/seed-<seed>/trajectory.npz`：每次查询完整的 50 步预测 chunk、查询时刻、policy 返回动作、实测关节和 normalizer。
- `debug/seed-<seed>/*.pt`：初始、每 25 动作、最终原始 RGB/触觉/关节/物体观测。

启动、preflight、GPU 分配、仿真日志和核验记录：
`.runtime/logs/other-five-fixed-10-20261014-101852/`。
该目录的 `results.md` 和 `summary.json` 为自动生成的五任务汇总；各任务子目录含 `recording-validation.json`。
`recording-validation.json` 汇总全部五任务核验；`validate_recording.py` 可离线重复核验现有记录，不重新运行仿真。
最新运行路径记录于 `.runtime/logs/other-five-fixed-10-latest.txt`。
