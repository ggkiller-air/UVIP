# UVIP

统一维护 **ManiFeel、UniVTAC、Tabero** 的方法代码、benchmark 集成与实验文档。仓库：**[ggkiller-air/UVIP](https://github.com/ggkiller-air/UVIP)**（私有）。

| 日常入口 | 内容 |
| --- | --- |
| [结果](docs/results.md) | 主结果、训练消融与证据边界 |
| [实验协议](docs/protocols.md) | 评测规模、seed、计分与复现约定 |
| [架构与后续工作](docs/architecture.md) | 已确认事实与待验证训练方案 |
| [H200 同步 prompt](docs/H200_SYNC_PROMPT.txt) | 可直接转发的迁移与合并任务 |

完整导航见 [docs/README.md](docs/README.md)，历史详表与日志从[归档](docs/archive/README.md)追溯。

```text
UVIP/
├── code/AdaViP/                   # 共享方法与 ManiFeel 集成
├── benchmarks/
│   ├── ManiFeel/                  # 集成与上游依赖的内部入口
│   ├── UniVTAC/repo/              # UniVTAC 源码
│   └── Tabero/deployment/         # Tabero、VTLA 与部署脚本
├── integrations/OpenViTac/        # 相关集成，不是本轮第四个 benchmark
├── docs/                         # 精简主文档、技术参考、历史归档
├── dependencies/                 # 固定上游版本与本机兼容补丁
├── scripts/                      # 工作区检查与路径修复
└── checkpoints/                  # 已有本机权重，不提交
```

主要源码和报告已实际搬入。少量仓库内部软链接用于 benchmark 导航和旧文档路径兼容。`adavip` 包名保持不变，以兼容模型、配置和 checkpoint。

## 日常维护

```bash
cd /path/to/Project/UVIP
git status
git add <本次修改的文件>
git commit -m "Describe the change"
git push origin main
```

从同一个根仓库维护源码与文档。原仓库历史在本机 `.git-history/` 中保留；上游来源见 [source_repositories.json](dependencies/source_repositories.json)。训练/评测继续从对应原仓库根执行，例如 `code/AdaViP` 或 `benchmarks/UniVTAC/repo`，使用各自原启动脚本。

## 环境与同步

评测机迁移复用现有环境，没有重装；已修复 editable 安装、启动器、激活脚本、依赖链接和 Vulkan ICD 路径。H200 已合并本地训练增量；旧任务与资产路径仍保留，日常源码从此仓库维护。现有环境入口为 `bash scripts/h200_python.sh <manifeel|univtac|tabero|openvitac|ftp1|tabero-vtla> ...`，完整验证及限制见 [H200 同步记录](docs/operations/h200_sync_20261113.md)。

`third_party`、虚拟环境、数据、权重和生成结果不在 GitHub 中。仅 clone 本仓库不会得到完整仿真运行环境；已有机器优先复用原资产。依赖保持 benchmark 各自版本，见[依赖说明](dependencies/README.md)。

路径修复工具 `scripts/rebind_environment.py` 默认仅预览，指定 `--apply` 后保留备份并修改；参数示例与本机验证结果见[迁移记录](docs/operations/workspace_migration.md)。`python scripts/check_workspace.py` 检查源码入口和本地依赖目录，不替代 GPU 仿真验证。

历史报告保留原快照时间；其中 `/data/...` 链接指向评测服务器本地证据，不随 GitHub 上传。独立旧项目 `Schema_Flex` 不属于本仓库，也没有参与本次迁移。
