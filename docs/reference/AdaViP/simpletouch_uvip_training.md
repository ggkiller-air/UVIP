# SimpleTouch + UVIP 六任务 Stage2

2026-11-17 用户授权六任务一起适配、各自生成 label 后训练；predictor 只 warmup 一个 epoch。
本页固定训练预算与 checkpoint 语义。接入代码的 CPU 检查不代表完整 GPU 验收通过。

## 预算

六任务各自使用官方 20k Teacher，独立 label、RMS、normalizer、学生和优化器。
Stage2 从 Teacher 继续，先 predictor-only 完整遍历一次任务数据，再做 **20,000 次动作更新**。
有效 batch64；micro-batch2、累积32次为初始配置，实际显存/吞吐以 GPU 预检和日志为准。
warmup 最后一批不丢弃；动作阶段跨 epoch 拼满 batch64。两种更新分别计数。

| 任务 | 原生有效帧 | predictor warmup 更新 | Stage2 动作更新 |
| --- | ---: | ---: | ---: |
| insert_hole | 8578 | 135 | 20000 |
| insert_tube | 9427 | 148 | 20000 |
| lift_bottle | 15334 | 240 | 20000 |
| lift_can | 9172 | 144 | 20000 |
| pull_out_key | 10164 | 159 | 20000 |
| put_bottle_in_shelf | 14665 | 230 | 20000 |

共 67,340 帧；官方 SimpleTouch 保留每个 episode 的尾帧，比旧 FTP 缓存多300帧。
此20k是新增动作更新预算，不包含 Teacher 原有20k；也不表示已经验证20k最优。
同预算微调 baseline、context-only 消融是后续独立实验，不包含在这六份学生训练内。

## 接入与训练

- 完整保留官方 RGB、任务相机、quantile normalizer、H50×32目标、尾部 repeat supervision。
  六任务本地数据重算的 state/action mean、std、q01、q99 与发布 normalizer 已数值核对。
- 当前 T3 保留双指共394个1024维 tokens；utility 分支池化，FiLM 主路径不压缩空间 tokens。
- Pi0.5 的 P 是 prompt 中的离散状态。用真实 SentencePiece 字符跨度分别屏蔽 P/L，
  不把它当成 FTP 的连续 state expert。未使用的相机保持 native mask；V2 utility 可为零。
- utility 采用固定 Teacher 的原生 action flow MSE，含32维 padding，9条件共享8组noise/time，
  标签是 `masked - full`，按任务 RMS 归一化。不使用未来触觉损失定义 utility。
- 保留原 Teacher；Stage2训练 UVIP 和 action expert rank16 LoRA。T3、VLM、原生 tactile
  expert及其他继承权重冻结。保留原生0.01权重的未来触觉 flow loss；它通过可训练调制路径
  影响学生，不新增未来目标到动作查询的可见连接。
- warmup 仅训练 utility predictor；context detach、action→utility detach 与 FTP 路线一致。
  warmup LR1e-4；动作阶段 UVIP/predictor峰值1e-4、action LoRA5e-5，500动作步LR warmup，
  cosine到峰值的0.1。utility loss权重0.05，global clip1，EMA decay0.99。
- 为让固定 label 与输入对应，Stage2关闭随机图像增强；保留原生确定性resize/pad/T3预处理。
  这是明确的 UVIP 训练约定，不声称等同于官方全量SFT recipe。
- 单GPU训练器直接加载原生模型和数据文件，不启动RLinf/Ray调度器；仅绕过模型工厂注册的
  package initializer，并使用标准 logger。模型、数据、checkpoint校验的数值代码仍来自
  固定上游版本。未来cache由同一版本的官方工具生成。

## Checkpoint

- `warmup_epoch_001.pt`：predictor 完成一个epoch后永久保存。
- `action_step_0001000.pt` 至 `action_step_0020000.pt`：每1000动作步永久保存，全部保留。
- `latest.pt`：每100个global optimizer updates原子更新；warmup结束、最后一步、停止信号
  也保存。重排/超时从完整状态恢复，不从头训练。
- 每份保存全部可训练参数的 raw/EMA、AdamW、两种step、LR状态、确定性数据游标、全部RNG、
  config、utility RMS、label identity、Teacher/normalizer/tokenizer hash。
- 冻结Teacher单独保存一次。周期文件是完整可训练状态，不是独立全模型；推理必须加载
  精确Teacher后再严格恢复raw或EMA。`adavip.simpletouch.checkpoint.load_student`提供此入口。
- warmup及5k/10k/15k/20k另复制到活动run以外的 `/data/wangzihao/archives/simpletouch_uvip/`。
  优先统一评测5k、10k、15k、20k；不按训练loss命名“best success”。

## 启动与证据

上游：<https://github.com/PIER-Lab/SimpleTouch>，固定commit
`5f670844a5d24cbf09081ae204872914c139e88d`。
Teacher：<https://huggingface.co/cyang203912/SimpleTouch>，固定revision
`cc81ca3776e062ab0d3310ba971f56ddf454cbe0`。

启动顺序：下载并校验六份Teacher/T3 → 冻结代码CPU检查 → overload六任务GPU预检 →
afterok依赖的正式六任务array。每个正式任务依次labels、官方未来T3 cache、warmup、Stage2。
正式任务使用yangyc/user_wangzihao，gpu,gpux，单任务一张H200；预检失败不释放正式训练。
GPU预检必须验证native loss、完整10步采样的identity、warmup策略不变、真实未来触觉loss、
梯度和checkpoint恢复。实际job ID与状态以run目录的jobs/coordinator文件为准。
