# UVIP

统一维护 ManiFeel、UniVTAC、Tabero 的方法代码、集成与实验文档。私有仓库：[ggkiller-air/UVIP](https://github.com/ggkiller-air/UVIP)，分支 `main`。

**文档入口：[docs/README.md](docs/README.md)**。

| 日常入口 | 内容 |
| --- | --- |
| [结果](docs/results.md) | 主结果、训练消融与证据边界 |
| [协议](docs/protocols.md) | 训练与评测的复现约定 |
| [架构](docs/architecture.md) | 已实现结构与待验证方案 |
| [工作区](docs/operations/workspace.md) | 当前目录、环境与训练恢复 |

```text
UVIP/
├── code/AdaViP/                   # 共享方法与 ManiFeel 集成
├── benchmarks/ManiFeel/           # 内部导航
├── benchmarks/UniVTAC/repo/       # UniVTAC 源码
├── benchmarks/Tabero/deployment/  # Tabero、VTLA 与部署脚本
├── integrations/OpenViTac/        # 相关集成
├── integrations/Uni-VLaT/         # GR00T native/taconly 与 UVIP 集成
├── docs/                         # 主文档、技术参考、历史归档
├── dependencies/                 # 上游版本、补丁与来源
└── scripts/                      # 检查、环境入口与路径修复
```

H200 的 `/public/home/wangzihao/projects` 下仅保留此目录。旧工作树与 Git 历史已收进本机 `.local/`；Uni-VLaT 源码和本地修改现由 `integrations/Uni-VLaT/` 随根仓库统一维护，原独立 Git 历史保留在本机归档中。

日常在此仓库修改、提交和推送；训练从相应源码目录生成不可变快照。包名 `adavip` 不变，以兼容原配置和 checkpoint。

```bash
cd /public/home/wangzihao/projects/UVIP
bash scripts/h200_python.sh manifeel -m scripts.manifeel.train_stage2_l1_s0 --help
python scripts/check_workspace.py
git status
```

环境、third_party、数据、权重和生成产物均复用本机已有安装，不提交；clone 不包含完整仿真环境。各策略依赖与版本见[依赖说明](dependencies/README.md)。工作区检查不替代 GPU 仿真验收，H200 缺项和恢复作业见[工作区说明](docs/operations/workspace.md)。
