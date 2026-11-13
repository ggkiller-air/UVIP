# H200 同步原始任务（2026-11-13，已执行）

历史任务文本；当前目录与恢复状态见[工作区说明](../../operations/workspace.md)。

请把 H200 上的 UVIP 工作整理到统一仓库，以后从该仓库维护：
https://github.com/ggkiller-air/UVIP （私有仓库，main 分支）

先读取 README.md、docs/operations/workspace_migration.md 和 dependencies/lock.json，并记录拉取的 commit。

目录约定：
UVIP/code/AdaViP/
UVIP/benchmarks/ManiFeel/
UVIP/benchmarks/UniVTAC/repo/
UVIP/benchmarks/Tabero/deployment/
UVIP/integrations/OpenViTac/
UVIP/docs/

执行要求：
1. 先检查正在运行/排队的训练，以及未提交或未推送的源码。评测机的 main 不一定包含 H200 最新训练改动；先保留并合并差异，不能直接覆盖，也不要 reset/clean 现有工作树。
2. 复用已有环境、third_party、数据和 checkpoint；不要为了整理目录重装环境或重新下载资产。各 benchmark 的依赖继续独立。
3. 如果现有任务依赖旧路径，先保留旧工作树及运行路径；等任务结束或确认快照依赖安全后再完成实体迁移。不要中断任务。
4. 实验文档统一从 docs/README.md 进入；结果、协议和架构分别更新主文档，详细证据归档。源码按上述结构整理。检查启动脚本、editable 安装、软链接、Vulkan/仿真配置及 Slurm 脚本的路径，使用 H200 实际路径，不照抄评测机绝对路径。仓库 scripts/rebind_environment.py 可先预览路径重绑定，--apply 会保留备份。
5. 执行 scripts/check_workspace.py，再在现有环境验证包导入、训练入口和对应预检。缺少仅评测机使用的依赖时明确报告，不要为凑齐检查而安装。
6. 验证后，将 H200 独有的训练代码改动合并提交并推送到统一仓库。环境、数据、权重、生成日志与 Git 历史备份不要上传。

完成后报告：实际合并的差异、提交号、最终目录、环境/入口验证结果，以及仍保留的旧路径和原因。
