# 依赖与源码来源

`lock.json` 记录本机依赖仓库的 URL、固定 commit，以及需要保留的兼容补丁。`source_repositories.json` 记录统一仓库首次导入时的原始源码版本；统一仓库还包含当时的本机未提交改动。

各 benchmark 的依赖保持独立，避免混用 Isaac Gym、不同版本 Isaac Sim / Isaac Lab 及 TacEx。`third_party`、虚拟环境、仿真资产、数据、模型权重与运行产物不提交到这个仓库。已有机器迁移时优先复用原目录。

恢复缺失依赖时，按 `lock.json` 的每条记录操作：

- 没有 `source_subdirectory`：克隆 `url` 至 `path`，checkout 固定 `commit`。
- 有 `source_subdirectory`：在独立临时目录 checkout 对应上游 commit，将该子目录复制到 `path`。TacEx 和 assets 原本由 UniVTAC/OpenViTac 原仓库追踪。
- 有 `patch`：在 `patch_apply_root`（如指定）或依赖目录执行 `git apply --check`，再应用补丁。先检查是否已经包含这些改动，避免重复应用。

许可证和上游代码归属保留在各源目录中。Isaac Gym 授权包、CLIP/Sparsh 安装、预训练权重和任务数据仍按各项目原安装说明准备；此清单不将专有资产重新发布。保留原有环境时无需为目录整理执行依赖安装。

H200 同步来源见 [h200_sources.json](h200_sources.json)。`lock.json` 仍保留评测机所需版本；H200 未安装的 cuRobo/两套 IsaacLab 不以其他版本填充。已有训练依赖与各环境保持独立，具体可用性见 [H200 同步记录](../docs/operations/h200_sync_20261113.md)。
