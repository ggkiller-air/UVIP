# Stage2 env10 protocol audit

本次仅审查：读取全部19个checkpoint的CPU元数据，核对stage1实际命令、runner、结果、官方说明和既有运行诊断。未启动GPU评估、未改动运行中的任务。元数据读取不等同于严格模型恢复或真实闭环验收。

## 结论

- ManiFeel DP可保留stage1评估协议；冻结旧runner，仅接入当前Stage2L1Policy加载分支。
- Tabero DP历史stage1采用本地混合协议：Sim5.0/Lab2.2 + minicase + k0.9。它不是论文原协议，也不是作者Sim5.1/Lab2.3复现协议。用户要求与stage1一致，因此选型应保留这个设置并明确标注；不能将其结果当作官方VTLA复现结果。
- Tabero-VTLA应使用已完成Teacher env10复评的独立Sim5.1/Lab2.3 minicase_k09环境。新pkl为UVIP/LoRA增量，必须先恢复原始Field+FS step49999再叠加增量；不含EMA，不能套用DP的EMA约定。
- 若后续要求Tabero DP也严格遵循官方minicase_k09环境，必须在该环境重测stage1 E150和stage2，建立同协议对照，不能只迁移stage2并直接比较历史stage1成绩。

## 计划冻结的选型设置（尚未执行）

| 项目 | ManiFeel DP | Tabero DP | Tabero-VTLA |
|---|---|---|---|
| checkpoint数 | 8 | 5 | 6 |
| 任务 | 既有九任务 | 0,1,2,3,5,6,7,8,9 | 同左 |
| 条件 | 完整输入 | Firm/Gentle分开 | Firm/Gentle分开 |
| 每任务每条件 | 10条 | 10条 | 10条 |
| rollout总数 | 720 | 900 | 1080 |
| 权重 | EMA | EMA | 原始Teacher + 保存的delta，无EMA |
| 动作H / 执行步数 | 16 / 8 | 16 / 8 | 50 / 10 |
| 最大控制步数 | 500 | 300 | 300 |
| 采样 | DDPM100步 | DDPM100步 | 保留原始Pi0采样设置 |
| 成功统计 | 官方test/mean_score | 原生success连续8步，终止优先失败 | 同一原生规则 |
| 输入 | 三路RGB、双TacRGB、state、语言；两帧历史 | 双RGB/state两帧，marker参考帧+8历史，原CLIP语言 | 官方双RGB、marker9帧、force8帧、原语言tokenizer |
| 环境 | stage1冻结IsaacGym runner | stage1本地Sim5.0/Lab2.2 | 独立Sim5.1/Lab2.3 |

总计2700条；env10表示每任务每条件10条，不叠加第二个seed成为20条。建议ManiFeel沿用原选型environment_seed=100000、policy_seed=42；Tabero DP沿用原seed42组、HDF5初态0–9及原RNG设置（旧入口policy_seed未另设）；VTLA沿用native seed11、prompt_seed0、HDF5前10初态。所有候选checkpoint使用相同任务/初态/提示词设置；Firm/Gentle分别统计。历史双seed、env50、env100成绩保留原标签。

## Tabero官方协议核对

官方说明：https://github.com/NathanWu7/Tabero/blob/main/docs/REPRODUCTION.md （审查时读取在线原文）。

| 协议 | Isaac Sim / Lab | contact_gripper | k_load_z |
|---|---|---|---|
| 论文Table3 | 5.0 / 2.2 | panda_.*finger | 0.6 |
| 作者minicase_k09复现 | 5.1 / 2.3 | gelsight_mini_case_.* | 0.9（接触阈值1.0） |
| 本地DP stage1 | 5.0 / 2.2 | gelsight_mini_case_.* | 0.9 |

官方minicase_k09每条件450条；本次90条，不能混称同样样本量。SR与握力/损伤并非同一指标；原始预测握力、前馈后目标、实测握力应分开记录。

证据：
- `/root/Project/UVIP/benchmarks/Tabero/deployment/scripts/run_l1_eval.sh`实际调用冻结的`/root/Project_archive/AdaViP_rollout_20261103/scripts/tabero/eval_l1.py`及旧sim环境。
- `/root/Project/UVIP/benchmarks/Tabero/deployment/reports/sim_freeze.txt`记录isaacsim5.0；本地IsaacLab git tag为v2.2.0。
- `/data/wangzihao/outputs/paper_dp_rollout_20261104/queue.py`及其Tabero逐批`result.json`记录H16/To2/Ta8、DDPM100、300步、success_hold8、初态分批和策略seed。
- `/data/wangzihao/outputs/tabero_teacher_official_env10_20261105/protocol.json`及`startup_validation.json`记录实际Sim5.1、Lab v2.3.0源码、minicase双接触体、k0.9、threshold1.0、有限输入/动作和非零接触力。Lab包的内部版本0.47.2与仓库tag2.3.0不是同一个版本字段。
- DP与官方runner都优先处理terminated/truncated，再累计连续成功8步，未发现此处放宽判据。DP为10并行环境；官方VTLA为原生逐episode客户端，保留各自运行方式。

## checkpoint与入口问题

1. 8个ManiFeel checkpoint全部是L1/S0 stage2，H16/To2/Ta8、100去噪步，带EMA及48个normalizer条目。旧冻结loader没有L1 stage2分支；当前`adavip/manifeel/full_sensor_evaluation.py`已有该分支。与冻结版本对比，评估主脚本、device_runner和action_adapter一致；加载器增加L1类型选择。正式启动前需严格恢复验证。
2. ManiFeel文件E20/50/.../600内部epoch为21/51/.../601，是下一epoch游标；对应global_step=完成epoch×2040，训练保存逻辑先递增游标再按completed命名，不是错传权重。
3. 5个Tabero DP checkpoint全部H16/To2/Ta8、DDPM100，带EMA及12个normalizer条目。旧eval_l1.py硬编码TaberoL1Policy，不能直接接新权重；应仅替换为`adavip.tabero.uvip.load_student(...,weights='ema')`，保留观察、语言、初态、动作变换和成功统计。
4. 6个VTLA checkpoint步数与文件名一致，均有48个delta叶子；配置`ema_decay=None`。原serve_policy.py按完整原始checkpoint加载，不能把这些pkl当完整模型目录。必须构建UVIP模型、严格校验增量键/形状、恢复原始normalizer和官方输入/输出变换后再接原生客户端。原始Teacher params本地存在。
5. ManiFeel stage2训练embedding SHA256为`c9d5239a48052e6d9c1c39066e84a019fa4dfcd5c102de95ef718ecdd944c1b7`；历史stage1评估文件为`546f919e3282f2443843cc41df5be5afcb854f9426a9944958464461d77f397b`。已找到两份文件并实际比较：任务顺序一致，embedding最大绝对差1.1920928955078125e-7。为满足同stage1协议，建议固定历史stage1文件并记录差异；不宣称与训练embedding逐位相同。

## 审查范围与下一步

本轮静态协议审查完成，不能表述为19个模型已通过闭环验收。正式评估前仍需：完成Tabero两类stage2入口、逐模型严格恢复（含normalizer）、记录实际生效环境配置，并用首个真实env10批次确认输入/动作/指标；通过后展开剩余队列。进程/初始化异常重试原初态，正常策略失败保留，不挑重试成功。选型以每任务成功数为依据，预先固定并列取较早epoch/step，大规模验证与选型成绩分表。

机器可读证据：`/data/wangzihao/outputs/uvip_stage2_protocol_audit_20261106/`下的`dp_checkpoint_metadata.json`、`vtla_checkpoint_metadata.json`、`embedding_audit.json`。
