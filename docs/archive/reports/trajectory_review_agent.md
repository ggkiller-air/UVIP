# ManiFeel 成功／失败轨迹审计与架构建议

2026-11-12。只读已有 rollout，未启动 GPU、训练、H200 或修改运行队列。范围：USB、ball sorting、bulb、nut 四任务 × Full E400／Stage1 E50／B无utility／C无FiLM，各100初态，共1600条、800,000帧。

## 1. 最重要的结论

- Stage1→Full 的九任务净提升43/900并非全面改善：nut +25、bulb +34、ball +14，共+73；peg −11、USB −6、power −8、gear −4、reorientation −4、search +3，合计−30。核心收益集中于少数任务，不能只解释平均值。
- 重新训练消融不能支持“同样的核心机制改善所有任务”。USB中Full的12条成功与B的4条、C的10条均无共同成功初态。Full相对B/C的+8/+2是不同轨迹成功集合的净差，不是稳定修复同一类错误。
- nut/bulb主要收益来自后程完成与失败轨迹严重偏离的减少；但B/C也获得相当收益，不能直接归功于utility或FiLM。
- ball sorting 的官方成功判据存在严重语义限制：是**偏置关键点的竖直差**，既不是正确分类落位，也不能直接解释为球中心抬起10cm。该项原生分数有效保留，但物理叙事需要附加观测。

## 2. ball sorting：原生成功与物理任务不能混说

实际消融运行的 `source/third_party/manifeel-isaacgymenvs` 解析到 `/root/Project/UVIP/code/AdaViP/third_party/manifeel-isaacgymenvs`；Full/Stage1也使用此依赖。当前源码行为与保存success逐帧精确吻合。

- [关键点生成](../../../code/AdaViP/third_party/manifeel-isaacgymenvs/isaacgymenvs/tasks/tacsl/tacsl_task_ball_sorting.py:131)：`linspace(0,1,num_keypoints)-0.5`。实际config `num_keypoints=1`，得到局部偏置 **[0,0,−0.5]m**，该函数没有乘config中的keypoint_scale。
- [世界坐标转换](../../../code/AdaViP/third_party/manifeel-isaacgymenvs/isaacgymenvs/tasks/tacsl/tacsl_task_ball_sorting.py:167)：gear_medium和base分别用自身姿态旋转局部偏置再加平移；`insertion_frac=1`使base额外插入偏置为0。
- [实际判据](../../../code/AdaViP/third_party/manifeel-isaacgymenvs/isaacgymenvs/tasks/tacsl/tacsl_task_ball_sorting.py:867)：`mean(abs(keypoint_base.z-keypoint_gear.z)) > 0.1`。
- [_check_success调用](../../../code/AdaViP/third_party/manifeel-isaacgymenvs/isaacgymenvs/tasks/tacsl/tacsl_task_ball_sorting.py:924)：直接返回该判据，没有左右分类目标、平面位置或释放/稳定持有条件。

以Full初态为例：base中心z=.01m，而base关键点z=−.49m；球关键点z=−.489m。Full全部50,000帧success由此公式**逐位重建**，成功帧全部位于正方向差值>.1，非负方向掉落越界。B/C/Stage1也通过逐帧核对。

但是这个正差值仍可由球姿态旋转其0.5m偏置产生。只知道偏置点的位置，无法唯一反推出球中心平移与旋转各自贡献。**不能称作“球被抬起了10cm”，也不能据此判定是在作弊或所有成功都无物理意义。**

当前逐帧文件只有`task_keypoints_gear/base`、`task_base_pos`、fingertip位置和动作；**没有gear_medium_pos/quaternion、没有逐帧root_state/body_state**。initial_state有root_state/body_state，只能还原初态，不能补全后续动力学。

最小附加捕获：沿用env100、同初态与策略seed100001、原checkpoint和原计分，仅增加每控制步的`gear_medium_pos`、`gear_medium_quat`、`base_pos`、`base_quat`（建议同时`gear_small/large_pos`及实际gripper DOF）；已有keypoint足以与新增位姿重算偏置公式，分解真正的中心高度与旋转贡献。[实际root变量绑定](../../../code/AdaViP/third_party/manifeel-isaacgymenvs/isaacgymenvs/tasks/tacsl/tacsl_env_ball.py:624)。可直接记录root_state覆盖所有actor，连同actor ID映射。不需要新模型或训练；不改成功判据、不把新run与历史逐条结局强行等同。优先Full与Stage1各一次env100；是否再加B/C由这个审计决定。

## 3. USB：整体没有解决精细到位问题

原生成功：四个plug/socket关键点的平均距离 < **7.9916mm**，已严格重建全部帧。此处“阈值余量”指实际平均关键点距离减去该阈值，不是虚构接触阶段。

| 模型 | 成功/100 | 失败轨迹最佳阈值余量中位mm | 失败最终余量中位mm |
| --- | --- | --- | --- |
| Stage1 | 18 | 11.40 | 15.17 |
| Full | 12 | 12.12 | 17.43 |
| B | 4 | 12.08 | 15.29 |
| C | 10 | 12.49 | 14.65 |

失败通常没有到达原生成功边界附近，不能归为“最后一点点没插到底”。Full失败终点plug/socket中心距离中位19.40mm，关键点姿态残差14.10mm；B/C中心距约19.45/19.57mm、姿态残差10.94/9.96mm。姿态残差是中心化关键点差的RMS（距离单位），不是角度。没有独立contact记录，不能认定卡住/打滑/碰撞。

Full-B为12条Full独有、4条B独有、0共同成功；Full-C为12/10/0；Full-Stage1为10/16/2。Full的优势仅相对更差的B，不是相对Stage1。直接称utility修复USB对齐缺乏证据。

## 4. nut/bulb：收益集中后程，但不是FiLM独占

| 任务 | Stage1 | Full | B | C | Full首次成功步中位 |
| --- | --- | --- | --- | --- | --- |
| nut | 21 | 46 | 51 | 43 | 423.5 |
| bulb | 21 | 55 | 50 | 61 | 430 |

四模型的所有nut/bulb成功均在250步之后。完整累计成功曲线见[图](/data/wangzihao/outputs/uvip_architecture_review_20261112/trajectory/cumulative_native_success.png)。没有用挑选的视频个案替代总体。

与Stage1配对：

- nut：36条Full独有成功、11条Stage1独有成功。36条Full成功但Stage1失败的初态中，Stage1终点对象—socket中心距中位462.21mm、对象—指尖中位461.98mm；几何事实表明末端时对象已远离任务目标和工具。**符合保持抓持/操作过程失稳的候选解释，但没有接触力或逐时抓持标签，不能定为已经证明的滑脱机制。** Full、B、C成功数都远高于Stage1。
- bulb：42条Full独有、8条Stage1独有；这些Stage1失败轨迹终点对象—socket距中位140.59mm、对象—指尖122.83mm。B/C也显著好于Stage1，C甚至比Full多6条成功。
- Full/B的nut差值为12条Full独有对17条B独有；Full/C的bulb为13对19。不存在“utility和FiLM都普遍救回长程任务”的一致模式。

动作块边界的原始xyz命令差通常比块内大，但它并不与性能单调对应：nut失败轨迹中Full边界差均值.239、Stage1 .176，Full却更好；B .247、C .261。这里是原始命令差、不是实际物理jerk。**不建议据此直接加全局强平滑或把块边界变化都惩罚掉**，合法接触/重抓/释放也需要动作变化。

## 5. 两个最值得试的方向（假设，不是已验证修复）

1. **Teacher保留的utility-query残差，先不加FiLM。** Stage1在peg/USB/power/gear等任务仍强于Full，而C说明FiLM并非当前平均收益必需。完整继承Teacher actor、encoder、normalizer，以严格零输出初始化的小query/condition残差接入utility，保证起点动作函数逐位相同；需等预算的“仅继续训练Teacher”和“同残差但无utility”对照。关键验收：保住原先插入任务，同时仍获得nut/bulb收益。该建议针对能力丢失与结构冗余，不假定新融合收益全部来自utility。
2. **有限的抓持阶段历史／重抓状态上下文，作为query输入候选。** nut/bulb所有成功集中后程，失误轨迹常最终远离工具，短观察窗口可能不充分表征操作循环。先从已有示范验证能否区分“继续操作、重抓、释放”的可观测状态，再用小型历史编码与等容量当前状态编码对照；不要使用评测特权物体位姿作部署输入，不要直接添加强时间平滑。证据只支持检查这个假设，尚不能确定是部分可观测性或记忆不足导致失败。

## 6. 产物与限制

- [审计脚本](/data/wangzihao/outputs/uvip_architecture_review_20261112/trajectory/audit.py)：1600条几何、成功时间、动作差；80万帧原生success精确重建。
- [汇总与配对分组](/data/wangzihao/outputs/uvip_architecture_review_20261112/trajectory/summary.json)、[逐episode CSV](/data/wangzihao/outputs/uvip_architecture_review_20261112/trajectory/episodes.csv)。
- [位姿分解脚本](/data/wangzihao/outputs/uvip_architecture_review_20261112/trajectory/physical_detail.py)、[逐episode位姿结果](/data/wangzihao/outputs/uvip_architecture_review_20261112/trajectory/physical_detail.json)。
- 统计均为一个训练seed、一个固定env100批次；失败/成功子集由模型结果选择，组间比较不是无偏因果效应。成功轨迹截到第一次成功，失败用全部500步；终点不能直接作为统一时刻因果比较。初态配对不意味着执行后物理状态相同。没有力或目标物体专属接触数据，几何偏离不能自动命名成滑落。
