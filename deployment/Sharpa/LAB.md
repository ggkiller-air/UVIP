# 实验室交接

实验室可以直接让 Codex 从 [README.md](README.md) 开始。第一步是让两个策略对本地保存的观测输出动作。这里没有绑定具体设备，先查实验室已有的采集、控制程序和时间戳定义。

## 官方实现可从哪里读起

[源码清单](reference/sources.json) 固定了两个上游仓库的提交和选入文件的 SHA-256。文件原样保留，修改 Sharpa 逻辑时在本目录的适配层操作。参考目录是部署相关选段，不是完整上游工作区。原始命令依赖各自的环境、设备、目录和权重格式，不能直接套用。

| 入口 | 适配重点 |
|---|---|
| [OpenPI 推理服务](reference/openpi/scripts/serve_policy.py)、[WebSocket 服务](reference/openpi/src/openpi/serving/websocket_policy_server.py)、[客户端](reference/openpi/packages/openpi-client/src/openpi_client/websocket_client_policy.py)、[远端推理说明](reference/openpi/docs/remote_inference.md) | 若相机和推理不在同一环境，参考这里拆分通信。对接本地 `Policy.predict`。 |
| [OpenPI 的 sample_actions](reference/openpi/src/openpi/models_pytorch/pi0_pytorch.py)、[ALOHA 示例](reference/openpi/examples/aloha_real/main.py) | [pi05.py](pi05.py) 使用本次训练的双流结构和词表，按 OpenPI 的 10 步 Euler 流匹配方式采样，一次预计算视觉和文本 K/V。 |
| [T-Rex 服务端](reference/T-Rex/scripts/test.py)、[参考启动参数](reference/T-Rex/scripts/test.sh)、[官方机器人客户端](reference/T-Rex/hardware_code/eval/eval_trex_async.py)、[协议](reference/T-Rex/hardware_code/eval/README.md) | 保留视觉慢更新和触觉快更新。官方脚本含作者绝对路径、双臂默认值和硬件控制逻辑，仅作参考。 |
| [T-Rex 采样器](reference/T-Rex/qwen_vla/modeling_vla.py) | [trex.py](trex.py) 直接调用官方 `forward_flow_action_partial` 和 `tactile_flow_continue`。10 步中视觉动作专家先走 6 步，触觉专家完成剩余 4 步。 |

上游版本为 [T-Rex ba4047c](https://github.com/ZhuoyangLiu2005/T-Rex/tree/ba4047ce3e9f3d2013d60de600e136897e90ccb8) 和 [OpenPI 215abfb](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)。相应目录保留上游许可和相关条款。

## 不要丢掉的训练约定

- 相机使用 RGB。π0.5 先缩放到宽 224、高 126，上下各补 49 像素。T-Rex 缩放到宽 384、高 288。抓瓶子先 ego 后右腕，插销只有 ego。在 T-Rex 的提示词中，指令位于 ego 和可选腕图之间。
- π0.5 按硬件通道 0 到 4 展平 F6，接在 29 维实测关节角之后，分别归一化并离散化成提示词。32 维动作头只取前 29 维。
- T-Rex 无机器人状态输入，当前 F6 先在硬件顺序下按任务统计归一化，随后 F6、原始历史和形变均换序为 4 到 0。VQ-VAE 使用原始历史和内置 FP32 统计。不要二次翻转或在外面归一化。冻结编码器是模型的一部分。
- 动作空间是右臂和右手 29 个绝对关节角。官方 Vega-1 示例按末端位姿增量做 IK 的控制逻辑不适用于这批权重。每次检查本机 SDK 关节名、方向、单位和零位，不能仅凭向量长度配对。
- 同步观测使用推理时刻已到达的帧。F6 历史须来自同一连续序列，按 30 Hz 的训练时间网格取最近 16 帧。历史不足或传感器中断时先重建历史。训练使用的未来图像仅是辅助标签。

## 接入顺序

1. 在目标机确认 Ubuntu、驱动、显卡显存和 SDK。先运行文件校验、单元测试和两个 `--smoke`，保存环境版本。
2. 通过现有采集端录制同步观测，离线检查相机预览、手指通道和关节顺序。用只读回放核对模型输出和机器人实测状态。测量端到端延迟，不能从训练的 30 Hz 推断推理吞吐。
3. 先用 `policy.predict(obs)` 完整计算一个动作块。T-Rex 如需异步更新，可在新块开始时调用 `snapshot = policy.slow(obs)`，之后对同一个快照用 `actions = policy.fast(snapshot, recent_touch)`。每次传入完整的 `history` 和 `deform`。输出仍是该块起点对应的 16 步完整预测，控制端需按时间选取尚未执行的部分，不能每次从第零步重新播放。切换任务、设备复位、数据过期或丢帧时丢弃快照。
4. 实验室完成硬件适配前保持输出端禁用。由设备端检查限位、速度、相邻指令跳变、过期数据、超时停机和急停。初次验证由现场人员监督，使用实验室批准的控制模式。
