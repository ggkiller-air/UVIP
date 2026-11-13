> 历史操作快照；当前实际布局以[工作区说明](../../operations/workspace.md)为准。

# H200 同步与验收（2026-11-13）

统一维护根目录：`/public/home/wangzihao/projects/UVIP`，远端 `https://github.com/ggkiller-air/UVIP`，分支 `main`。先读 README、评测机迁移记录和依赖锁，fetch 后确认基线为 **32f9d28c966078ef5a4cb4b50d4cd322cd72b385**。本次为保留运行路径的源码合并，不是将评测机环境复制到 H200。

## 实际合并

| 来源 | 已检查的 HEAD | 处理 |
| --- | --- | --- |
| AdaViP-main | 367317d7d9260a16ddd71e6d44838c3fe0bc2ae8 | B–F 消融、timestep 修复；4 个修改文件及 2 个未跟踪文件均保留 |
| AdaViP-c-teacher-residual | 7feb1cb453e92c637e7597886039d8a7f447f2b3 | 导入 Teacher 残差、streaming cache、DDP 等更新训练、缓存审计、发布脚本与测试 |
| UniVTAC | 2335d59c00571fff032cc7ea0a19703ec147061a | timestep 修复回归测试和 checkpoint 发布日志 |
| Tabero | 27d8d7e70ddf16b1e50c5db80adf74912a304a53 | 无 H200 新源码差异，保留统一仓库的评测集成 |
| OpenViTac | 274183380dc2304e849224c80e60976a887899be | 无 H200 新源码差异，保留统一仓库的评测集成 |

以 `dependencies/source_repositories.json` 的导入基线作三方合并，共检查 41 个增量文件。`full_sensor_evaluation.py` 自动合并，保留评测机额外 encoder strategy 兼容逻辑，并增加 ablation 契约加载。UniVTAC `unet.py` 的唯一文本冲突是 `.to(sample.device)` 与 `.to(device=sample.device)` 的等价设备修复；保留评测机已有实现与注释。

残差分支已包含 main 的全部未提交 streaming 修改：两个交叠源码文件三方合并后与残差分支完全相同；新增 cache 测试保留 main 的完整内容并扩展三种损坏检查。没有用统一仓库覆盖旧工作树。来源清单见 [h200_sources.json](../../../dependencies/h200_sources.json)。

旧 AdaViP 仓库还有一个不在远端引用中的 `e31b637`（real-world RDP 工作流）；它不属于这次三 benchmark 增量，保存在原分支及完整本机 Git bundle 中，没有丢弃或混入 main。

实验日志归入 `docs/archive/logs/{AdaViP,UniVTAC}`；两份 H200 根目录历史文档归入 `docs/archive/reports`。结果、协议、已实现残差与待实施 R0/R1 对照分别更新三个主文档，旧成功率快照未改写。

## 最终目录与现有资产

```text
/public/home/wangzihao/projects/UVIP/
  code/AdaViP/                   # 合并后的实体源码
  benchmarks/ManiFeel/           # 内部导航至 AdaViP 与原生 ManiFeel
  benchmarks/UniVTAC/repo/       # 实体源码
  benchmarks/Tabero/deployment/  # Tabero、Tabero-VTLA 与部署源码
  integrations/OpenViTac/        # 实体源码
  docs/                         # 统一入口 docs/README.md
  checkpoints -> /data/wangzihao/checkpoints
```

未复制、重装或下载环境/数据/权重。`.gitignore` 同时排除目录和作为资产入口的软链接：

- ManiFeel 三个 third_party 链接到 `../AdaViP-main/third_party`；三条 Git revision 与锁文件完全匹配。授权 IsaacGym 链接到 `/public/home/wangzihao/project-archive/2026-11-02/legacy/AdaViP/third_party/IsaacGym_Preview_TacSL_Package`。
- UniVTAC、OpenViTac 的 third_party/assets 链接到各自旧项目。UniVTAC 在 d6ea66f→2335d59 之间的这两个子目录没有变化；没有向正在复用的 TacEx 注入评测机补丁。
- FTP-1、Tabero 原生训练依赖分别链接到 `/data/wangzihao/experiments/advanced_uvip/20261103_1747/source/native/{ftp1,tabero}`，保持各自 Python 路径与既有版本；不是把两套 openpi 包混装。
- 数据、输出和实验 snapshot 继续留在 `/data/wangzihao/{datasets,outputs,experiments,archives,checkpoints}`。

## 新源码入口与路径处理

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

ManiFeel、UniVTAC DP、Tabero DP 继续使用原 Slurm 脚本指定的 `~/.local/miniforge3/envs/manifeel`；OpenViTac 使用 `~/.venvs/openvitac`；FTP-1/VTLA 继续使用 `~/.venvs/uvip-ftp1` 和既有 `uvip-advanced-extra`。`univtac` 是 DP 训练入口，不代表完整仿真环境。初查旧 `/data/wangzihao/conda_envs/UniVTAC` 缺 diffusers，随后按原 launcher 选择现有 DP 环境，没有安装软件。

新 wrapper 将统一源码放在当前进程的 PYTHONPATH 前部。ManiFeel common 同时提供现有 IsaacGym Python 路径。Slurm/辅助脚本中旧 AdaViP-main 源码入口改到统一目录；需要 immutable source 的脚本仍要求原来的显式 snapshot 变量，不用开发树替换运行中快照。

`rebind_environment.py` 预览找到 5 个旧 ManiFeel editable 元数据文件。共享环境仍被现有任务使用，因此没有执行 `--apply`；新入口已实测从统一目录导入。修复了工具将 AdaViP-main 错当 AdaViP 子路径的问题，并阻止外部资产链接重绑为自身循环；预览、备份、应用和重复执行的临时夹具测试通过。

Tabero 部署脚本改为由脚本位置推导源码根；不再写死评测机 GPU UUID，保留 Slurm/调用方的 CUDA_VISIBLE_DEVICES。仿真与模型环境用 `TABERO_SIM_ENV` / `TABERO_MODEL_ENV` 明确配置，缺失即报错。`TABERO_RUNTIME`、`TABERO_RENDERER_GPU` 可配置；系统 `/etc/vulkan/icd.d/nvidia_icd.json` 指向 `libGLX_nvidia.so.0`，未改驱动配置。Tabero 外部 L1 rollout 源码需 `TABERO_L1_SOURCE`；UniVTAC 原生 FTP-1 rollout helper 需 `FTP1_EVAL_SOURCE`，不再假设 H200 存在 `/root/Project_archive`。

## 验收与限制

- AdaViP 全套现有测试：**489 passed，6 skipped**（249.41s）；包括新增 streaming、Teacher residual、等更新采样/恢复与 timestep 回归。
- ManiFeel 模块导入、L1 与 equal-updates 入口 `--help`、`check_environment.sh` 通过。IsaacGym Python 树可定位；安装压缩包缺失但无需重装。
- UniVTAC DP 训练入口通过；`check_l1_uvip.py` CPU 预检通过，包括标签评分、A/B/C 路由及 raw/EMA/Adam/scheduler 精确恢复；timestep 回归 **3 passed，3 skipped**（CUDA 用例跳过）。
- Tabero DP、OpenViTac 模块导入与训练入口通过；FTP-1、Tabero-VTLA 分别使用各自原生依赖，训练入口 `--help` 均通过（JAX_PLATFORMS=cpu，仅入口验证）。
- 路径重绑定回归测试通过；92 个修改后的 Python/shell 文件语法通过；`git diff --check` 通过。
- `check_workspace.py`：**源码 6/6，依赖目录 7/10，退出码 1**。缺少 UniVTAC cuRobo、UniVTAC IsaacLab、Tabero IsaacLab；没有为凑齐目录检查安装依赖。Tabero RTX 仿真/服务环境，以及上述外部 rollout helper 不在 H200 这套工作区内。
- 本次验证运行在 server01 CPU allocation；CUDA 不可用，未另提 GPU 任务，未运行 GPU 训练 smoke、IsaacGym camera/Vulkan 渲染或完整 simulator rollout。历史 H200 GPU smoke 仅作为原日志证据保留。
- 39 个受跟踪软链接中，工作区导航有效；9 个旧 smolvla 文档链接在原导入中已缺目标，属于上游文档缺项，未改动对应策略源码。

详细机器日志仅在 `.local/h200-sync/`，包括测试、导入、路径预览、合并清单、原工作树校验及调度快照；不上传生成日志或环境备份。

## 保留路径及解除条件

`AdaViP-main`、`AdaViP-c-teacher-residual`、`UniVTAC`、`Tabero`、`OpenViTac` 旧工作树及其 Git 元数据全部保留。它们提供现有任务/历史快照的路径或依赖，旧 main 还有原样未提交更改；不执行 reset/clean。日常源码修改从 UVIP 维护，旧树仅为兼容与恢复保留。

备份包括五份可验证的 Git bundle（AdaViP 主树 bundle 同时覆盖 residual worktree 的共享历史）、六份源码归档、未提交补丁及文件 SHA256。复核 **10,356 个旧源码文件无变化**。B32 `source_v2` 的 454 项和等更新 `source_v5` 的 306 项原 `source.sha256` 校验全部通过。

迁移初始：训练 484745/486761/486763/486770 在跑，发布器 484746/486762/486764/486771 在跑；Uni-VLaT 492399–492405 在排队。后续只读观察到 Uni-VLaT smoke 492399 自然获配运行，部分发布器处于自身 requeue 后的 pending；本次未调用取消、重启或修改作业操作。

`Uni-VLaT` 不在指定三 benchmark 整理范围，其未提交源码和 a73246022ad4d7b87dcdbc38345e94dd262305c6 已备份，旧目录、队列依赖及冻结源全部保留。历史 loss CSV/PNG 同样保留本机原路径。

只有在原任务及自动重排队/发布链结束，且旧工作树、snapshot 外链、editable 安装与第三方依赖不再引用旧位置后，才能另行完成旧目录的实体迁移。当前不删除这些路径。
