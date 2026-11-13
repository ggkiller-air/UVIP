# HyperNet 零成功率排查（2026-10-14）

## 结论

已确认一个影响六个任务的无头仿真配置错误：**PhysX 场景查询未开启，导致左右触觉垫没有绑定到夹爪**。
此前六任务各 `0/10` 是原环境实际记录，但不能作为正常物理/触觉条件下的模型性能结论；并非仅凭这些结果就能认定 checkpoint 全部训练失败。

## 证据与因果链

1. Isaac Lab `SimulationCfg.enable_scene_query_support` 默认 `False`；`SimulationContext` 只在 GUI 模式自动改成 `True`。
2. TacEx `UipcIsaacAttachments.compute_attachment_data()` 使用 PhysX `sweep_sphere_closest()` 查找触觉垫需要绑定的顶点。
3. 原无头配置下，`lift_can` 实测左右各 **0 个 attachment points**。相关记录：`.runtime/diagnostics/hypernet-20261014/lift_can-no-query-attachments/probe.json`。
4. 六个任务此前的 simulator 日志均包含 `Mean of empty slice` / `SVD did not converge`。触觉姿态标定使用了空点集，但当时没有拒绝继续评估。
5. 只开启场景查询、保持相同机器人/资产/任务/种子后，左右各 **83 个 attachment points**，且启动时不再出现空点集 SVD/NaN 警告。记录：`.runtime/diagnostics/hypernet-20261014/lift_can-query-enabled-retry/probe.json`。
6. 这意味着原触觉垫并未随夹爪正确运动；画面中出现触觉彩图或 marker，不代表机械绑定正常。

这不是 RTX 3090 缺少 RTX 核心的问题，也不是通过扩大 GPU 显存就能修复的问题。

## 已修改

- `envs/_base_task.py`：在构造 `SimulationCfg` 时显式设置 `enable_scene_query_support=True`，使采集和无头评估均满足绑定要求。
- `envs/sensors/tactile.py`：标定前检查 attachment 数量；少于三个点立即报错，禁止再次带着空点集继续 rollout。

Python 编译、补丁空白检查通过；独立执行绑定数量保护逻辑，确认 0/1/2 点均被拒绝，三点正常路径保留。

## 已排除与尚未排除

- **模型实现不匹配：已排除主要实现差异。** 六任务 `source.tar.gz` 中的 ACT 推理、训练数据集、HyperNet、Transformer、动作网络、协议和相机映射均与当前代码逐字节一致。各任务 normalizer 为自己的文件，数组均为有限值。审计：`.runtime/diagnostics/hypernet-20261014/source-stats-audit.json`。
- **机械臂不执行动作：不支持此判断。** 原 `lift_can` 单例中动作执行后关节位置与目标的平均偏差约 `10^-5` 至 `10^-4` rad；视频和轨迹都有运动。
- **整个 UIPC 没推进或物体被永久固定：已排除。** 物体显式抬高再释放后，世界帧推进，`is_fixed=0`、`is_constrained=0`，约 30 个物理步落回原支撑高度。记录：`.runtime/diagnostics/hypernet-20261014/lift_can-physics/probe.json`。
- **图像预处理差异：存在，但不是已验证的单独根因。** 训练先 JPEG 存取，再用 OpenCV 线性缩放；部署直接用 torchvision resize。`imencode` / `imdecode` 配对不会自动把训练图像交换成另一种通道顺序。在原错误环境中，同时对齐图像处理与动作步长的单例仍失败，不能据此判断修复物理后该差异的影响。
- **动作时间尺度差异：需要后续对照。** 本地 `demo.yml` 每两个物理步采样一次；当前部署每个动作推进一个物理步。原错误环境中的双步对照仍失败。缺少训练原始数据的 step/timestamp，不能宣称训练真实频率已经确定，也未改变默认动作步长。
- **checkpoint 学习质量：尚不能定论。** 本包是 50 demos / 4000 optimizer steps 的 last 权重，不含 best、训练曲线或原训练数据，不能仅据零成功率下结论说“训练不足”。

## 诊断运行的口径

所有本次单例对照均为诊断，不合并到此前 10 次筛选或未来 100 次评估。
排除任务继续保持 `insert_hole`、`insert_tube`。
本次只使用当时无其他计算进程的物理 GPU 6；排查开始时 GPU 3、4 已被他人使用，未在其上启动额外任务，也未终止他人进程。

早期 `.runtime/diagnostics/hypernet-20261014/lift_can-probe/` 中标为 `expert` 的轨迹是在 `eval` 模式执行脚本，不等价于标准专家 `eval_test`：两者夹爪参数语义不同。
该轨迹以及它的 teacher-forcing 误差**不作为有效专家性能或模型学习质量证据**。
后续 `lift_can-fixed` 对照在执行专家主体前明确切换为 `eval_test`，模型主体仍为 `eval`。

### 修复后专家验证

物理 GPU 6、`lift_can`、seed `1000000`、无头模式：左右触觉垫均有 83 个绑定点。
标准 `eval_test` 专家轨迹完成后 `plan_success=True`、`check_success=True`、`early_stop=False`（共 619 个物理步，含初始化）。
专家闭合夹爪后稳定在约 `0.02093 m`，触觉最小深度约 `27.5–27.9 mm`，并且物体随操作移动；而空绑定时原诊断出现物体不随夹爪运动。
证据：`.runtime/diagnostics/hypernet-20261014/lift_can-fixed/probe.json`、`.runtime/diagnostics/hypernet-20261014/expert-fixed-montage.jpg`。
这是环境/专家链路单例验证，不是六任务策略成功率，也未启动 100 次评估。

### 修复后 HyperNet 单例

同一 `lift_can` 种子、原 checkpoint、原部署图像处理与动作步长：**0/1**。
模型执行 300 个动作后达到步数上限；`plan_success=True`，没有 rollout 异常，也没有 early stop。
因此不能说修复场景查询就已经恢复模型成功率。

逐步记录中 117/300 帧左右触觉深度均小于 30 mm，说明确实发生过接触；最后左右均回到 34 mm（无接触）。
夹爪目标范围为 `0.01855–0.02451 m`，动作持续执行但未完成稳定操控。
这些记录支持继续检查抓持/动作闭环，而不是继续把失败归因于 GPU 或“完全没有执行动作”。
汇总：`.runtime/diagnostics/hypernet-20261014/diagnostic-summary.json`。

在成功专家的真实观测上离线比较原输入与训练 JPEG/OpenCV 输入，动作预测均为有限值；屏蔽视觉/触觉会改变输出，未发现某个模态被完全忽略。
初始帧第一条预测夹爪目标分别约为 `23.66 mm` 与 `24.26 mm`，而下一专家采样帧为 `38.00 mm`；这提示存在动作预测/阶段对齐偏差，但不单凭一个帧断定训练失败。
离线记录：`.runtime/diagnostics/hypernet-20261014/lift_can-fixed/offline-analysis.json`。

下一步应在修复后的环境做动作频率与图像处理的独立对照，并核对训练原始数据的 step/timestamp、验证集误差和 best 权重；本次没有擅自改动默认动作频率、图像处理或替换 checkpoint，也没有启动六任务批量重评。
此前筛选的 `results.md` 与 `summary.json` 已追加环境异常标记，保留原始计数，不把本次单例混入正式统计。

### 修复后追加 10 次策略评估

2026-10-14，随后按用户要求对 `lift_can` 独立评估十个不同种子 `1000000–1000009`：**2/10 成功（20%）**，其余八次均达到动作步数上限，没有 early stop 或 rollout 异常。
因此修复后的模型并非完全不能完成该任务；前面的单例 `0/1` 仍是历史诊断结果，不应外推成零成功率。
本轮保留逐步动作/观测、完整预测 chunks、原始 RGB/触觉快照和全部视频，具体结果见 `docs/LiftCanHyperNetEval10_20261014.md`。
没有重评其他五个任务，也没有启动 100 次评估。

完整启动日志、观测快照、动作轨迹、失败视频抽帧均保存于 `.runtime/diagnostics/hypernet-20261014/`。
诊断期间有启动在 native 初始化阶段遇到 `std::system_error: Invalid argument`；这些启动不计入 episode。后续限制数值库线程、提高当前子进程文件描述符限制，并确认旧诊断进程已真正退出后成功启动。尚未确定该独立启动错误的根因。
