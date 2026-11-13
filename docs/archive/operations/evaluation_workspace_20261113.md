> 历史操作快照；当前实际布局以[工作区说明](../../operations/workspace.md)为准。

# 2026-11-13 工作区实体迁移

本页记录评测机；H200 的不同环境与保留路径见 [H200 同步记录](h200_source_merge_20261113.md)。

评测机 `/root/Project` 仅保留 `UVIP` 和原样的 `Schema_Flex`。这是实体迁移，不再依赖外层旧路径软链接。

| 原 Project 下位置 | 新 UVIP 下位置 |
| --- | --- |
| AdaViP | code/AdaViP |
| UniVTAC | benchmarks/UniVTAC/repo |
| tabero_rtx_deploy | benchmarks/Tabero/deployment |
| OpenViTac | integrations/OpenViTac |
| checkpoints | checkpoints |
| 根目录 Markdown 与 image.png | docs/archive/reports/ |

迁移保留所有原文件、已有未提交源码改动、环境、权重及运行产物。源码路径引用和文档链接按新布局更新，模型实现不因目录整理而重写。原仓库 `.git` 归档为 `.git-history`，AdaViP 原 submodule 元数据指向对应历史目录；依赖自己的 Git 历史继续有效。

本机修复 152 条软链接、130 个环境路径元数据文件，原始元数据备份在 `.local/environment_backup/`。完整本机操作清单在 `.local/migration_changes.json`；这些包含机器信息的迁移备份不上传。

ManiFeel 正在运行的消融队列使用 `/data/wangzihao/outputs/manifeel_ablation_20261112/source`。其中 179 个受校验源码文件保持原 SHA256，仅外部依赖链接更新位置。未重启或终止实验任务。

H200 应先核对自己是否存在尚未提交的更新。此仓库是评测机当前源码快照，不能据此假定已包含 H200 的全部新训练改动。保留这些改动并合并后再切换日常维护入口。已有任务仍依赖旧目录时，先保留旧工作树，等任务结束或确认快照依赖安全后再移除。

本机路径检查与 Python 导入检查不等同于在所有 benchmark 上重新跑完 GPU 仿真。仿真版本、数据来源、checkpoint 与正式实验协议仍遵循原项目记录。

路径修复工具已验证预览不写文件、执行备份与替换、重复执行无额外改动；入口 Python 与 shell 语法检查通过。

另修复了 10 个本机 runtime 启动/辅助脚本与 Vulkan ICD 配置，备份在 `.local/path-repair/`。


## 验证结果

- 主要源码目录为实体目录，旧根路径已移除；六个源码入口和十个依赖/资产目录检查通过。
- 现有 ManiFeel、UniVTAC、OpenViTac、Tabero 仿真及模型环境的包定位/启动路径检查通过；没有重新安装环境。
- AdaViP 测试：439 passed、3 skipped、3 failed。三项失败均因本机缺少训练数据目录 `pih_quan_June06` 或 `sorting_quan_Aug8`，没有为了目录整理下载训练集或改变测试语义。
- 路径修复工具的预览、备份、替换和幂等性检查通过。Python/shell 入口语法检查通过。
- 运行中消融的179个源码SHA256保持不变，未终止或重启实验。未另行运行完整GPU仿真验收。

## 文档整理后的布局

四个日常入口是 `docs/results.md`、`docs/protocols.md`、`docs/architecture.md` 和 `docs/H200_SYNC_PROMPT.txt`。原详细报告在 `docs/archive/reports/`，开发日志在 `docs/archive/logs/`，技术资料在 `docs/reference/`。原代码库的 `docs` 路径通过内部软链接兼容，历史证据保留。
