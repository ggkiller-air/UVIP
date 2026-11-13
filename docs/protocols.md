# 实验协议

当前三个 benchmark 是 **ManiFeel、UniVTAC、Tabero**。OpenViTac 保留为相关集成与历史参考，不属于本轮第三个 benchmark。

## 通用约定

保留 checkpoint、源码版本、normalizer、输入/动作协议、训练 seed、环境 seed、策略随机性及选型数据来源。有效失败不丢弃、不通过换 seed 修补。基础设施中断只恢复未完成部分，保留原尝试。不同 epoch、env 数量和协议的历史结果分别标注。

本机承担评测；H200 承担大规模训练。目录整理与 Git 同步不构成启动新实验或改变现有训练设置。

## ManiFeel

- 日常默认 env10，除非具体任务已明确其它规模。本轮主实验和重新训练消融使用既定 env100，不能因为目录整理改回 env10。
- 九任务报告使用官方 `test/mean_score`；本轮 500 控制步内与成功判据交叉核对，不使用旧 runner 可能低估的最终窗口 `test/success_rate`。
- 当前训练消融：EMA、完整输入、H16 / To2 / Ta8 / DDPM100；环境与独立策略 seed 均 100001，每任务 100 条，500 控制步，不录像。
- 每组与同任务 Stage1 核对初始物理状态及传感器；每个新消融结构先通过严格加载、初态和计分检查，再展开其他任务。
- 比较统一 E400，并以预先固定的共同 E200 作另一时点参考。B/E 跳过 utility-only 第一 epoch，但沿原 protocol clock 计步；训练预算差别须注明。
- D/E/F 缺项、C E500 未上传等状态按实际记录，不用 latest 或其它 checkpoint 代替。

详细训练定义、下载校验与队列契约见[消融归档](archive/reports/ablation.md)。旧 Power Plug baseline 的 batch8 等历史约定继续遵循[共享代码工作规则](../code/AdaViP/AGENTS.md)，不由本页改写。

## UniVTAC

默认每任务 **100 个连续环境 seed，每 seed 一条 episode**，范围 1000000–1000099。它不是同一个 seed 重置 100 次，也不是 100 次完整评测重复。比较模型使用匹配 seed 列表，保留原生成功、早停和动作限制。

FTP-1 / FTP-1+UVIP 保持官方源码 `89fa681`、Isaac Sim 4.5 / Lab 2.1.1、`contact.yml`、RGB 与逐任务相机、mix 动作、H32、10 步去噪、前20步时间聚合 K=0.01。每任务单 worker 连续100条；lift_bottle 上限500控制步，其余五任务300步，不额外覆盖 diffusion seed。

这些 FTP 设置不替代 DP 等其他策略各自的原生推理参数。同 seed 编号不保证跨 GPU 物理状态或策略噪声逐位相同。主表包含选型 seed 的范围必须注明。完整约定见[UniVTAC 协议](reference/AdaViP/univtac_evaluation_protocol.md)。

## Tabero

主实验按每任务、每条件 env50 报告，Firm/Gentle 分开统计，保留原生动作、成功及早停语义。成功率、AG/MG、失抓/掉落证据联合解读。

本机早期 RTX 部署验收与论文完整实验是不同协议；两条单环境成功不能推断全 benchmark 成绩。仿真版本、传感器绑定、力/开度语义和原始 normalizer 以[部署记录](../benchmarks/Tabero/deployment/REPORT.md)及具体实验 provenance 为准。

## 运行入口与依赖

从 `code/AdaViP`、`benchmarks/UniVTAC/repo` 或 `benchmarks/Tabero/deployment` 使用各自原启动脚本。环境与 third_party 保持独立；版本及补丁见[依赖清单](../dependencies/README.md)。H200 迁移步骤见[同步 prompt](H200_SYNC_PROMPT.txt)。
