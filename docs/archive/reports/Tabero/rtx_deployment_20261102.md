本机 RTX 3090 部署、传感器功能验证和 firm/gentle 各一条完整闭环已执行完成，两条均由原 runner 自然判定成功。功能验证通过；日志仍存在下文列出的 headless GLInterop 启动 Error，未声称全日志零 Error。

本次采用两张独立 3090，通过 `127.0.0.1:18018` 通信，没有使用 H200、用户电脑推理或转发，没有训练、缩小模型、禁用触觉或相机，也没有切换 abs7d。现有 GPU 任务的初始 UUID/PID 集合在完成后仍存在，检查结果见 [最终机器验证](../../../../benchmarks/Tabero/deployment/reports/final_validation.json)。

| 运行项 | 配置 |
|---|---|
| 系统 / 驱动 | Ubuntu 22.04.3 LTS；NVIDIA 550.120 |
| Python | 两个独立 venv，均为 3.11.15 |
| 仿真 | Isaac Sim 5.0.0.0；Isaac Lab v2.2.0，包版本 0.44.9，包含下述兼容回移 |
| 仿真 torch / CUDA | 2.7.0+cu126 / 12.6；torch_scatter 2.1.2+pt27cu126 |
| 模型 | JAX/jaxlib/CUDA plugin/PJRT 0.5.3；Flax 0.10.2；Orbax 0.11.13 |
| 模型 CUDA 库 | CUDA runtime 12.6.77；NVCC 12.6.85；cuDNN 9.5.1.17 |
| 模型 torch | 2.7.1+cpu，仅满足模块导入；实际策略推理为 JAX CUDA |
| 仿真环境 | `/data/wangzihao/tabero_rtx/envs/sim` |
| 模型环境 | `/mnt/ssd0/tabero_rtx_runtime/model_env` |
| 数据 / 权重 | `/data/wangzihao/tabero_rtx/data`；Teacher 链接到 `/mnt/ssd0/tabero_rtx_runtime/models/teacher` |

完整依赖保存在 [仿真环境](../../../../benchmarks/Tabero/deployment/reports/sim_environment.json)、[模型环境](../../../../benchmarks/Tabero/deployment/reports/model_environment.json)、[sim freeze](../../../../benchmarks/Tabero/deployment/reports/sim_freeze.txt)、[model freeze](../../../../benchmarks/Tabero/deployment/reports/model_freeze.txt)。没有修改现有 ManiFeel、UniVTAC、OpenViTac 环境。

| 来源 | 固定版本 |
|---|---|
| Tabero | `f57f147c4abd0c223186878ff595e4a0089c0fbe` |
| Tabero-VTLA | `1ed9cf44c05bc63fa3b3dbc0ca83ce9dbc8b7b2e` |
| Isaac Lab v2.2.0 | `46dff135f44683f031edf346e544fcfd8456b2bb` |
| 官方 v2.3.0 辅助代码回移来源 | `3c6e67bb5c7ada942a6d1884ab69338f57596f77` |
| Teacher step49999 | `NathanWu7/pi0_lora_tacfield_tabero`，HF revision `1ce3438ce5f290da65aff286935ecf97e9ea4046` |
| 场景 / 初始状态 | `NathanWu7/Isaaclab_Libero`，revision `fe6263d3ff1f600f123522e298d6d755bc827d33` |
| 机器人 / 标定 | `china-sae-robotics/Tactile_Manipulation_Dataset`，解析 revision `9929b1a9e16b51d2d9b93c6733bc8efe91c83c05` |

共核对 219 个运行时文件、6,716,234,862 bytes：LFS 文件验证官方 SHA256，其余文件验证 HF Git blob SHA1，并保存全部文件 SHA256。见 [源文件校验清单](../../../../benchmarks/Tabero/deployment/reports/final_source_checksums.json)。仅下载 params、原始 normalizer、场景/初始状态和标定资产，没有下载训练数据或 train_state。`assets/NathanWu7/tabero_object_25` 链接原始 `tabero` normalizer，没有重算归一化统计。最终有效下载使用 `HF_ENDPOINT=https://hf-mirror.com`，清空下载进程的 `HTTP_PROXY/HTTPS_PROXY/ALL_PROXY`，Xet 固定 16 并发；1.23GB 单文件完成时间 33.27 秒。

实际协议为 **minicase_k09 参数 profile**：`contact_gripper` 绑定 `gelsight_mini_case_.*`，`squeeze_ff_k_load_z=0.9`，contact threshold=1.0；抓取判定传感器同步绑定实际发生接触的 minicase。仍然使用原始 13D ForcePositionAction 和完整 Teacher。运行栈为 Sim5.0/Lab2.2 加记录的兼容补丁，因此既不把结果报成论文 Table 3 的 paper/finger/k0.6 协议，也不声称与上游 Sim5.1/Lab2.3 的 minicase 全量实验完全相同。

选择该 profile 有实测依据：相同抓取中 finger 传感器始终为 0，minicase 世界系力峰值约 43.4N，gelpad 峰值约 0.56N，释放后均回落。诊断数组与视频保存在 [绑定诊断](../../../../benchmarks/Tabero/deployment/artifacts/sensor_force_binding/observations.npz)。正式验证采用确认后的 minicase profile。

| GPU 用途 | 物理卡 / UUID | 有效单环境阶段 NVML 峰值 | 峰值时余量 |
|---|---|---:|---:|
| JAX 模型 | 3 / `GPU-314c3eb5-4863-710c-d137-168ad9c462d0` | 8493 MiB（8.29 GiB） | 16083 MiB |
| Isaac / RTX | 4 / `GPU-84418552-40f6-fc3e-3048-4dcd949729a0` | 5542 MiB（5.41 GiB） | 19034 MiB |

两卡均为 RTX 3090 / 24576 MiB。以上是 1 秒一次 NVML 整卡采样的观测峰值，包含 JAX、Kit、渲染和物理占用，不是 PyTorch allocator 数值。firm、gentle 各自峰值均相同。Kit GPU 表确认物理卡4为 Active，`/renderer/activeGpu=4`、multiGPU=false；physics 为隐藏后 `cuda:0`，额外通过 CUDA UUID API 核对到物理卡4。见 [GPU 原始逐秒采样](../../../../benchmarks/Tabero/deployment/logs/gpu_samples.jsonl)、[分阶段峰值](../../../../benchmarks/Tabero/deployment/reports/gpu_peaks.json)、[renderer 设置](../../../../benchmarks/Tabero/deployment/reports/rtx_probe.json)、[传感器实际 prim 和 UUID](../../../../benchmarks/Tabero/deployment/artifacts/sensor_minicase_single/configuration.json)。本次未测试同卡24GB共存。

策略服务容器 PID 为 `2684335`，NVML 报告的宿主机 PID 为 `856118`；firm 仿真 NVML PID 为 `1227399`，gentle 为 `1282736`，均在 GPU4。PID 命名空间不同，原始 nvidia-smi 进程名因此显示 `[Not Found]`。两次仿真已经退出，GPU4回到2MiB；策略服务保持监听 `127.0.0.1:18018`。见 [PID 映射](../../../../benchmarks/Tabero/deployment/reports/final_validation.json) 和 [服务日志](../../../../benchmarks/Tabero/deployment/logs/policy_server.log)。

无策略验证完成 100 步 neutral13D，再完成 240 步 approach/descend/grasp/release。assembled HDF5 的动作实际为8D，仅读取其初始状态，没有把8D动作送入13D环境。左右原始力峰值33.87N / 36.68N，neutral与释放末20步均为0；接触时 marker 最大位移19.59px / 20.81px，neutral为0。两路相机观测224×224（原生渲染512×512，按客户端协议缩放），触觉RGB320×240；四段视频均完整解码340帧、非全黑，两路相机帧号持续增加，所有保存的浮点观测有限。实际 env.step 约6.30 steps/s，含图片/视频保存约3.28 steps/s。见 [传感器验证](../../../../benchmarks/Tabero/deployment/artifacts/sensor_minicase_single/validation.json)、[观测/marker/左右力数组](../../../../benchmarks/Tabero/deployment/artifacts/sensor_minicase_single/observations.npz)、[力与marker曲线](../../../../benchmarks/Tabero/deployment/artifacts/sensor_minicase_single/force_marker_curves.png)、[完整日志](../../../../benchmarks/Tabero/deployment/logs/sensor_minicase_single.log)。四段传感器视频和前100帧PNG在同一目录。

| rollout，libero_object task0 / demo0 | 自然结果 | steps / chunks | episode walltime | 含初始化总耗时 | env.step速度 | runner平均测量握力 |
|---|---|---:|---:|---:|---:|---:|
| firmly | success | 146 / 15 | 29.72s | 147.32s | 6.28 steps/s | 48.65N |
| gently | success | 140 / 14 | 27.44s | 65.20s | 6.39 steps/s | 6.19N |

原 runner 的 libero_object 上限保持30chunks、每次执行10步；两条均提前由成功条件自然结束，没有手动停止。成功与完整运行分别检查，trace状态均complete、进程退出码均0。两条视频分别完整解码146和140帧，与逐步trace一一对应；所有执行动作均为有限13D，原始左右力均有限。上述握力为 runner 的全程平滑测量指标 `abs(fL_z)+abs(fR_z)`；另有原始全程均值48.5966N / 6.1802N，以及 reward/grasp 有效段原始均值79.9460N / 11.8771N，不能混用这些统计口径。仅两条样例，不推断全subset成功率或论文统计结果。

| 可审阅产物 | firm | gentle |
|---|---|---|
| 视频 | [146帧](../../../../benchmarks/Tabero/deployment/artifacts/firm/videos/libero_object_task0/episode_000_success.mp4) | [140帧](../../../../benchmarks/Tabero/deployment/artifacts/gentle/videos/libero_object_task0/episode_000_success.mp4) |
| 力曲线 | [PNG](../../../../benchmarks/Tabero/deployment/artifacts/firm/force_curves.png) | [PNG](../../../../benchmarks/Tabero/deployment/artifacts/gentle/force_curves.png) |
| 原始力和13D动作 | [CSV](../../../../benchmarks/Tabero/deployment/artifacts/firm/force_action_trace.csv) | [CSV](../../../../benchmarks/Tabero/deployment/artifacts/gentle/force_action_trace.csv) |
| 数组 | [NPZ](../../../../benchmarks/Tabero/deployment/artifacts/firm/rollout_arrays.npz) | [NPZ](../../../../benchmarks/Tabero/deployment/artifacts/gentle/rollout_arrays.npz) |
| 完整step trace | [JSONL](../../../../benchmarks/Tabero/deployment/artifacts/firm/step_traces_openpi_tactile_20261102_144546/libero_object_task0.jsonl) | [JSONL](../../../../benchmarks/Tabero/deployment/artifacts/gentle/step_traces_openpi_tactile_20261102_144949/libero_object_task0.jsonl) |
| 完整运行日志 | [firm.log](../../../../benchmarks/Tabero/deployment/logs/firm.log) | [gentle.log](../../../../benchmarks/Tabero/deployment/logs/gentle.log) |
| 校验及速度/延迟 | [validation.json](../../../../benchmarks/Tabero/deployment/artifacts/firm/validation.json) | [validation.json](../../../../benchmarks/Tabero/deployment/artifacts/gentle/validation.json) |

策略共保存32次完整请求/响应：3次真实观测预检、15次firm、14次gentle。输入state7、RGB/wrist224×224、marker历史9×198×2、力历史8×6，全部有限；每次响应均为有限50×13。没有输入训练actions，客户端代码通过当前传感器样本更新有界历史deque，下一chunk推理发生在执行该chunk前，没有提供未来force/marker。原始记录在 [policy_records](../../../../benchmarks/Tabero/deployment/artifacts/server/policy_records)，统计在 [请求/响应验证](../../../../benchmarks/Tabero/deployment/reports/policy_records_validation.json)。首次真实请求含JAX编译29.32s；正式运行平均请求延迟firm0.204s、gentle0.200s，中位数均约0.185s。首次基础Kit/着色器初始化总时长153.05s；没有把该时长当作稳定steps/s，也没有单独声称纯shader编译器CPU耗时。

本地改动均保留可审阅文件：

- [Tabero补丁](../../../../benchmarks/Tabero/deployment/reports/tabero_local.patch)：minicase接触/抓取绑定，缺失的EEF基座位姿与夹爪观测兼容函数，限定LIBERO避免导入不使用的UR10e/factory，FFmpeg可执行路径，完整13D/raw force/计时trace，以及仅在完整episode与文件flush后启用的进程退出修复。
- [Isaac Lab API回移](../../../../benchmarks/Tabero/deployment/reports/isaaclab_api_backport.patch)：官方v2.3 AbsBinaryJointPositionAction及Cfg，解决父配置构造兼容；正式执行仍是13D ForcePositionAction。另有 [place MDP新增文件补丁](../../../../benchmarks/Tabero/deployment/reports/isaaclab_compat.patch)、[原始来源/hash](../../../../benchmarks/Tabero/deployment/reports/isaaclab_compat_sources.json)、[Abs类来源/hash](../../../../benchmarks/Tabero/deployment/reports/isaaclab_abs_action_backport.json)。
- [VTLA补丁](../../../../benchmarks/Tabero/deployment/reports/vtla_local.patch)：监听限制到127.0.0.1，策略记录目录可配置；没有修改模型结构或模型数学计算。
- 独立运行目录内修复空的NVIDIA Vulkan ICD/图形库与缺失libGLU，复制匹配550.120的用户态库，未升级宿主机驱动；torch_scatter匹配pt27/cu126，保留原normalizer。模型PyArrow固定20.0.0以匹配原NumPy1.26，修复运行时导入；完整依赖freeze已保存。

排查期间确实发生过失败，未丢弃失败日志：初次Kit注册表依赖冲突见 [rtx_probe.log](../../../../benchmarks/Tabero/deployment/logs/rtx_probe.log)；缺失libGLU的关键错误为 `Failed to open ... libneuray.so: libGLU.so.1: cannot open shared object file`，见 [修复前renderer日志](../../../../benchmarks/Tabero/deployment/logs/rtx_probe_local_cache.log)。兼容导入错误和最初finger零力的记录也保留。相机Replicator关闭曾挂起，旧测试进程重叠使GPU4诊断阶段达到15329MiB；这些自有进程已清理，该数值明确不作为单环境通过值。修复后重新从GPU4空闲状态独立完成340步smoke，firm/gentle也分别从空闲状态启动并在完成后退出；有效峰值仅使用这些阶段。

剩余日志问题：最终smoke、firm、gentle启动时各有一条 `[Error] [carb.glinterop.plugin] GLInteropContext::init: carb::windowing is not available`，伴随无显示环境的GLFW提示。没有过滤或掩盖该信息；本机实测的Vulkan RGB、触觉和完整rollout不受阻断，但“全日志无Error”这一更严格条件仍不满足。[上游也有同类headless报告](https://github.com/isaac-sim/IsaacLab/issues/1641)，本次未找到并验证能消除该条消息的配置。最终有效运行未出现OOM、CUDA非法访问、RTX渲染崩溃或观测NaN/Inf，不把该显示接口初始化消息改写成已修复。

复跑入口是 [run_rollout.sh](../../../../benchmarks/Tabero/deployment/scripts/run_rollout.sh)：`bash /root/Project/UVIP/benchmarks/Tabero/deployment/scripts/run_rollout.sh firmly firm_new` 或 `gently gentle_new`，使用新的输出目录以保留已有产物。当前策略进程已运行，不应重复启动同端口；需要重启时使用 [start_policy.sh](../../../../benchmarks/Tabero/deployment/scripts/start_policy.sh)，会为新策略记录创建独立目录。
