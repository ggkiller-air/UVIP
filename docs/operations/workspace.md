# 工作区与运行入口

H200 当前根目录：`/public/home/wangzihao/projects/UVIP`。`projects` 下只有这一个目录，不再保留外层旧项目或兼容软链接。源码统一仓库为 `ggkiller-air/UVIP`，分支 `main`。

## 目录

| 内容 | 位置 |
| --- | --- |
| 共享方法与 ManiFeel | `code/AdaViP/`；`benchmarks/ManiFeel/` 为导航 |
| UniVTAC | `benchmarks/UniVTAC/repo/` |
| Tabero / Tabero-VTLA | `benchmarks/Tabero/deployment/` |
| OpenViTac | `integrations/OpenViTac/` |
| Uni-VLaT / GR00T 集成 | `integrations/Uni-VLaT/`，源码与本地修改随根仓库统一提交；原独立 Git 历史归档至 `.local/legacy-worktrees/Uni-VLaT.git/` |
| 日常文档 | [文档首页](../README.md) |
| 原工作树与历史 | `.local/legacy-worktrees/`，只供恢复和追溯 |
| 原根目录文稿、loss CSV/PNG | `.local/root-files/`；已归档的文稿见 [历史报告](../archive/README.md) |
| 环境、数据、权重与实验产物 | 复用原 `/public/home/wangzihao`、`/data/wangzihao` 路径，不重装、不上传 |

ManiFeel 的三个第三方仓库，及 UniVTAC/OpenViTac 的 third_party、assets 已实体放入统一布局；旧工作树内部仅保留指向这些目录的兼容链接。冻结训练 snapshot 的依赖链接也已重绑，源码及版本保持不变。旧 AdaViP main/residual worktree 的 Git 元数据已修复。

## 现有环境入口

```bash
cd /public/home/wangzihao/projects/UVIP
bash scripts/h200_python.sh manifeel -m scripts.manifeel.train_stage2_l1_s0 --help
bash scripts/h200_python.sh manifeel -m scripts.manifeel.train_stage2_equal_updates --help
bash scripts/h200_python.sh univtac -m policy.multitask_dp.train --help
bash scripts/h200_python.sh tabero -m adavip.tabero.uvip_train --help
bash scripts/h200_python.sh openvitac -m scripts.openvitac.train --help
bash scripts/h200_python.sh ftp1 -m adavip.advanced.ftp1_run --help
bash scripts/h200_python.sh tabero-vtla -m adavip.advanced.tabero_run --help
```

这些是既有训练环境的入口，各策略保留自己的原生依赖路径。`univtac` 对应原 Slurm 脚本的 DP 环境，不是旧同名 Conda 环境，也不表示已具备完整仿真栈。五个 ManiFeel editable 元数据文件已备份并改到统一依赖目录。Uni-VLaT 自己的 `training/gr00t/examples/uvip/env.sh` 默认根路径也已更新。

新训练仍先生成、校验不可变源码快照。现有作业继续使用原 snapshot 和原 checkpoint 契约，不用开发中的 main 替换其模型代码。

## 本次迁移与训练恢复（2026-11-13）

用户授权训练中断重排后，先让四组训练保存完整 checkpoint 并自行 requeue，再暂停调度；发布器通过原信号处理流程退出并 requeue。保存点：

| 组别 | 原作业 ID | 保存的实际更新数 |
| --- | --- | ---: |
| B32 | 484745 | 562865 |
| B64 | 486761 | 337539 |
| B128 | 486763 | 332521 |
| B256 | 486770 | 146243 |

四份检查点额外硬链接留存在 `/data/wangzihao/archives/manifeel_uvip/uvip_directory_consolidation_20261113/`。作业 ID、资源、账号、训练参数、输出路径保留，WorkDir 改为 UVIP；迁移验证后解除 hold。恢复检查时，B32 已从 562865 推进到 564140，B128 从 332521 推进到 332700，确认继续优化；B64 已获配启动，B256 正因 MaxGRESPerAccount 等待配额，发布器 484746/486762/486764/486771 已恢复。调度状态随时间变化，查询 `squeue -u wangzihao`，不要把排队状态误写成训练完成。

迁移前 Uni-VLaT 的 492399–492405 已退出/取消，本次没有重新提交它们；只保留独立源码及未提交修改。

## 已验证与限制

- 迁移后 10,356 个原源码文件校验一致；随后只更新了 Uni-VLaT 本机 env.sh 根路径，并保留原件。
- B32 `source_v2` 的 454 项、等更新 `source_v5` 的 306 项源码 manifest 全部通过；第三方 revision 与迁移前一致，外部依赖链接有效。
- ManiFeel 导入及 equal-updates 入口、UniVTAC DP 入口通过；上一阶段完整验证为 AdaViP **489 passed / 6 skipped**，UniVTAC Stage2 CPU 预检通过。移动目录未改变模型实现。
- `check_workspace.py` 仍为源码 **6/6**、依赖 **7/10**，退出码 1：H200 缺少 UniVTAC cuRobo、UniVTAC IsaacLab、Tabero IsaacLab。没有为目录检查安装依赖。
- 仿真依赖缺项、GPU camera/Vulkan 运行限制及外部 rollout helper 配置见[初次源码合并记录](../archive/operations/h200_source_merge_20261113.md)。本轮没有执行完整仿真验收。
- 17 份散落项目文档已归档或移入技术参考；新入口与迁移链接检查通过，未增加失效目标。原 Tabero 报告引用的 44 条本机证据链接在 H200 缺失，保持其原评测机证据位置。
- 备份、路径变更流水、检查点收据与作业状态记录位于 `.local/consolidation/`，首次源码备份在 `.local/h200-sync/`；均不上传。

## 维护规则

从根仓库提交源码和主文档。结果更新 `docs/results.md`，协议更新 `docs/protocols.md`，架构更新 `docs/architecture.md`；细节按 [归档分类](../archive/README.md)存放。源码目录只保留项目 README、工作规则、许可证及安装所需 requirements/constraints，不把历史报告当作并列入口。

2026-11-14 起，Uni-VLaT 也纳入统一仓库：保留采集、各训练后端和许可证，以及本机 GR00T native/taconly Teacher、归档 Teacher 标签生成和 UVIP Student 实现。当前训练配置说明见 `integrations/Uni-VLaT/docs/UVIP.txt`。原源码来源记录于 `dependencies/source_repositories.json`；独立 Git 元数据仅归档在本机，不作为子模块提交，也不向原上游推送。已有训练 snapshot 和产物路径不变。

评测机原实体迁移与 H200 初次合并属于历史操作快照，见[操作归档](../archive/operations/README.md)。本页说明当前 H200 布局；旧记录中的旧绝对路径只作当时证据。
