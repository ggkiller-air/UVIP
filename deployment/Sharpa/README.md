# Sharpa · 右臂和灵巧手离线推理

这是 [ModelScope 的 ggkiller/UVIP](https://www.modelscope.cn/models/ggkiller/UVIP/files) 中 `Sharpa/` 下四组带触觉、无 UViP 教师权重的推理入口。复制整个 UVIP 仓库，或只复制本目录，均不依赖训练服务器路径。模型权重和 Python 环境单独准备。

[推理入口](infer.py) 只接收数组和返回动作，默认不连接机器人，也没有发送关节指令的接口。先在离线记录上核对观测和动作，再由实验室完成控制端集成。给实验室 Codex 的交接见 [LAB.md](LAB.md)。

## 1. 取代码和一份权重

首次在具备私有仓库读取权限的实验室电脑上执行。已有仓库时，在仓库根目录执行 `git pull --ff-only`，然后进入相同目录。

```bash
git clone --depth 1 https://github.com/ggkiller-air/UVIP.git
cd UVIP/deployment/Sharpa
python3 check.py
```

从硬盘或 ModelScope 保持原目录结构复制。每个方法需要其公共文件和选中轮次的完整文件夹。无需下载全部轮次或原始预训练权重。

| 任务目录 | 相机顺序 | π0.5 验证最低 | T-Rex 触觉验证最低 |
|---|---|---|---|
| pick_and_place_bottle | ego、wrist | pi05/epoch-0005 | trex/epoch-0010 |
| peg_insertion | ego | pi05/epoch-0005 | trex/epoch-0010 |

- `pi05/` 保留 `config.json`、`paligemma_tokenizer.model`。
- `trex/` 保留 `config.json`、`deployment.json`、`training_args.json`、`processor/` 全部文件和 `frozen.safetensors`。
- 每个 `epoch-XXXX/` 保留四个 safetensors 分片、`model.safetensors.index.json` 和 `checkpoint.json`。π0.5 每 5 轮保存至 50，T-Rex 每 10 轮保存至 100。
- 路径末尾的任务名、方法名和轮次用于匹配 [40 份部署权重清单](weights.json)。每个文件均校验大小和 SHA-256，缺失、截断、Git LFS 指针或混用配置会导致加载失败。

```bash
# 修改为硬盘实际路径
export SHARPA_ROOT=/mnt/ssd/Sharpa
export BOTTLE="$SHARPA_ROOT/pick_and_place_bottle/pi05/epoch-0005"
export PEG="$SHARPA_ROOT/peg_insertion/trex/epoch-0010"
python3 check.py "$BOTTLE"
python3 check.py "$PEG"
```

## 2. 准备环境

`check.py` 仅使用标准库。下列推理环境以服务器的 Linux x86_64、Python 3.11、PyTorch 2.7.1 + CUDA 12.6 为基准。先核对实验室显卡和驱动，确认支持所选 PyTorch wheel 和 BF16。只做 CPU 核验时可使用对应 CPU wheel。安装依赖需要网络或预先准备的 wheel 目录，仓库未包含解释器、驱动和机器人 SDK。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m unittest -v test_offline
```

有匹配平台、Python 版本和 CUDA 的完整 wheel 目录时，可以在新虚拟环境中用 `python -m pip install --no-index --find-links /mnt/ssd/wheels -r requirements.txt` 离线安装。只需安装本目录的依赖。官方参考目录使用不同的环境和原始数据格式。

## 3. 不接机器人检查

```bash
python infer.py "$BOTTLE" --smoke --device cuda
python infer.py "$PEG" --smoke --device cuda
# 换成自己记录的同步观测
python infer.py "$PEG" --observation sample.npz --device cuda
```

无 GPU 时可指定 `--device cpu`。每个进程加载一份策略。命令行用固定随机种子，输出有限值检查和形状。合成输入仅测试权重、模型和采样路径。T-Rex 还在同一视觉缓存上重复一次相同触觉推理，检查缓存复用。模型加载及推理全程使用本地文件。

### 单条观测

`.npz` 键名与 Python 字典相同。输入已按时间对齐的**原始物理量**，五指按硬件通道 0 到 4。不要在调用端重复换序或归一化。

| 键 | 数组 | 用途 |
|---|---|---|
| ego | uint8 [360,640,3] RGB | 两个任务 |
| wrist | uint8 [360,640,3] RGB | 仅抓瓶子，右腕 |
| state | float32 [29] | 仅 π0.5，当前实测关节角，rad |
| f6 | float32 [5,6] | 仅 π0.5，当前帧 |
| history | float32 [16,5,6] | 仅 T-Rex，按时间从旧到新，最后一帧是当前 F6 |
| deform | uint8 [5,240,240] | 仅 T-Rex，当前五指单通道形变图 |

```python
import os
import numpy as np
from infer import Policy

policy = Policy(os.environ["PEG"], "cuda")
with np.load("sample.npz", allow_pickle=False) as obs:
    actions = policy.predict(obs)
print(policy.cfg["joint_names"])
print(actions.shape)  # (16, 29)
```

返回 16 步右臂 7 维和右手 22 维的**绝对关节目标角**，单位 rad，训练数据为 30 Hz。输出已反归一化，未做控制端限幅。实际关节名和顺序以 `policy.cfg["joint_names"]` 为准。获得有限输出不代表闭环速度、精度或真机控制已验证。
