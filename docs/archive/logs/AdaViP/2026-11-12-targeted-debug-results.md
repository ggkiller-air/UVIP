# 定点诊断进度与接触丢失机制

第一批队列在2026-11-11 15:39–16:09 UTC使用空闲GPU2运行：FTP三项与Tabero四项10-env捕获完成；两项离线重放在历史动作重建校验处失败，原状态与日志全部保留。不是9项全部成功。GPU2本轮检查约4MiB/0%利用率，其余卡占用约20–24GiB；使用该卡开展后续推理。

## 最明确的新证据

复查原始50-env主实验的所有task8/task5轨迹，定义接触为双指原始局部力范数均>1N，连续5步建立、连续5步丢失；只使用原episode active帧。

- task8旧结果23条Teacher成功/Student失败，Student的首次持续接触丢失全部发生在8步动作块边界，同时预测squeeze下降、控制器d_cmd增大（23/23）；对应Teacher为1/23。Student预测squeeze下降34.72–54.20N，单指位置目标向张开方向跳变22.76–26.23mm。这是目标位置跳变，不是实际指关节瞬间移动这么多。
- task5旧结果13条丢失成功中10条出现同样组合。该特征也见于部分Teacher失败，不能称UViP专属缺陷；正常末端释放也会失去接触，因此联合事件本身不是充分失败判据。
- 新捕获task8有5条Teacher成功/Student失败：索引0/3/5/7/8。全部先抬起后掉落：四条物体升高约268–281mm，一条约62mm。对应Teacher完成放置。物理曲线、指关节与力信号显示丢失处有短暂实际张开；此前“可能根本没夹住”的解释不能描述这5条轨迹。
- 在冻结丢失前一帧状态、保持新d_pred不变的控制器代数反事实中，仅把旧预测力换成新预测力，单指目标张开增加21.36–26.97mm；直接d_pred变化仅−0.59至+0.37mm。原生控制律kp=.0008、deadzone=.25、k=.9逐帧重建通过；没有修改控制器、没有进行“保力就能成功”的闭环实验。

据此优先检查“动作块切换时预测力突降→力反馈开度修正→接触丢失／物体掉落”，而非简单将过大平均力、utility或整个框架定为根因。最终子步快照不能证明同一控制步内部事件的先后，尚需保留这一限制。

## 重放校验和复评边界

同HDF5初态不等于逐像素/逐动作重现。四组初始物理状态、state、marker、language与旧结果完全相等；RGB两相机不同，像素RMS约1.71–1.82（0–255尺度）。task8由旧batch00的7/10→3/10变为9/10→4/10；task5由9/10→6/10变为8/10→10/10。不能把新10-env诊断加进主表，不能宣称task5的旧失败逐条复现。

捕获设置为matmul TF32=False、cuDNN TF32=True、benchmark=True。原生Isaac seed工具默认开启cuDNN benchmark并关闭deterministic。固定输入/RNG，同一新进程的重复逐位相同，但与历史进程不同；在一个固定样本上检查算法设置显示数值路径敏感，未证明它是唯一误差来源。原严格动作重建仍标为失败，未放宽阈值掩盖。

新增`replay_controlled_t8/t5`使用TF32关闭、cuDNN benchmark关闭、deterministic开启及固定CUBLAS_WORKSPACE_CONFIG。对相同观测/噪声比较各干预，要求同进程native与full重复逐位一致；历史重建误差另报。新协议不替代旧历史重建检查。

task8已完成的受控重放（原始0/64/80/96步，两个噪声，active样本）显示：在Student轨迹观测上，utility置零使预测双指法向力绝对值之和平均增加约1.80N，FiLM关闭使位置命令RMS变化约5.27mm，改firm prompt使预测双指法向力和增加约8.05N。这些仅为当前训练后模型的同状态敏感度；说明utility与语言路径确实有作用，不支持“完全没利用”或“去掉utility必然降力”。不能用跨状态均值直接解释具体失误瞬间。

FTP三个任务原Teacher重建均逐位一致，full重复通过；utility、FiLM、LoRA均可影响有效动作。仅每任务一条初始观测，lift_can原生RGB下full相对Teacher臂动作RMS约3.77e-5rad、夹爪约0.067mm；尚不足以解释闭环−7pp。输入协议敏感度也不是性能改善证据。

数据与图：`/data/wangzihao/outputs/uvip_targeted_debug_20261111/numerical_audit_20261112/`，包括`recapture_consistency.json`、`numerical_variants.json`、`physics_episode_summary.json`、`original_contact_events.json`、`frozen_controller_counterfactual.json`、`task8_lost_dynamics.png/pdf`。脚本同目录可复算。队列实时结果见上一级QUEUE_REPORT.md。

下一项固定检查：仅对已保存的Student第72/80/104/112/120步观测恢复当时RNG，比较Teacher/full/utility零/FiLM关闭/firm语言及full重复，定位真实掉落附近的力变化。仍不训练、不改模型或控制器参数、不新增大规模rollout。

执行补充：两项`replay_controlled_t8/t5`均已完成，同进程native及full重复检查通过；原`replay_t8/t5`仍保留failed。task5在Student轨迹观测上，utility零使双指法向力和平均增加约0.48N，FiLM关闭增加约4.12N，firm语言增加约27.57N；FiLM关闭在两个任务上的力变化方向不同，不能将其概括成统一放大握力。上述均为固定状态探索性均值，非闭环改善。已追加唯一一项`replay_loss_t8`检查失误附近状态，沿用原始捕获RNG；实时状态见队列报告。
