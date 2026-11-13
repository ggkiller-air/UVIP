评估复核：2026-11-02

结论：本机部署和两条闭环功能验证可信；headless 窗口报错暂未观察到影响。当前两条样例不足以支持论文复现、全任务成功率或精确力跟踪结论。

`GLInteropContext::init: carb::windowing is not available` 出现在 GLFW/default display 初始化失败之后。日志随后确认 Graphics API 为 Vulkan。最终传感器测试的两路相机帧号持续增加，四路视频各完整解码340帧、非全黑；firm/gentle视频完整解码146/140帧，动作与力没有NaN/Inf。由这些本机证据判断，本次主要是窗口/OpenGL接口不可用，没有观察到离屏渲染被阻断；不是对所有渲染功能均无影响的保证。

[NVIDIA Isaac Sim 5.1 Known Issues](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/overview/known_issues.html) 将同类 headless GLFW/windowing 启动错误列为可忽略。该文档对应5.1，本机为5.0，且没有逐字列出当前GLInterop消息，因此仅作旁证，最终判断依据本机图像和闭环数据。

成功判据审计：本地git diff确认 `mdp/terminations.py` 和 `benchmarks/datasets/libero/config/libero_object.json` 未改动。runner直接调用原成功条件，连续8步为真才记success，局部补丁未放宽该判据。task0原配置的位置阈值为XY 0.2m、高度差阈值0.2m，并启用篮筐/物体接触阈值0.05N；实现中若对应接触传感器不存在会跳过力检查。这种原始成功定义不是严格的几何包含、松爪后长期稳定或低损伤验收。本次末帧目视罐体在篮筐中。只能确认符合现有runner的任务成功，未做额外停留稳定性测量。

更重要的评估限制：

1. 仅libero_object/task0/demo0，firm和gentle各1条；没有跨初始状态、多随机种子、全subset统计。JSON中的100%仅表示各1/1，不能推断泛化成功率。
2. 采用minicase接触绑定、k=0.9、Sim5.0/Lab2.2加记录的兼容补丁。不能直接与paper/finger/k=0.6、Sim5.1/Lab2.3结果混报；更换接触刚体也会改变策略力反馈、控制器反馈与grasp有效段筛选。
3. 任务成功与力跟踪精度是两个指标。下面均使用reward/grasp有效段的原始测量，不能与报告中的全程平滑均值48.65N/6.19N混用：

| 有效段指标 | firm | gentle |
|---|---:|---:|
| 步数 | 86 | 71 |
| 模型预测夹持力均值 | 89.51N | 12.95N |
| 前馈后的控制目标均值 | 170.07N | 24.61N |
| 原始实测夹持力均值 | 79.95N | 11.88N |
| 相对有效控制目标的MAE | 90.12N | 12.73N |
| 夹爪闭合指令触及下限的比例 | 85/86，98.84% | 0/71，0% |

原控制器k=0.9在接触后将目标提升到约1.9倍。firm闭合指令长期饱和且无法达到有效目标，这是做力控制定量评估前应优先排查的问题；并不等于罐体未成功搬运，也不能直接归因于模型或3090。gentle有效段未出现闭合下限饱和，实测接近原模型预测，但仍未跟上前馈后的目标。应区分模型预测误差、前馈设计及控制器/碰撞资产的限制。

后续优先级建议：先固定可比较的传感器/仿真协议并诊断力前馈与饱和，再扩展多个初始状态和任务；GLInterop提示当前优先级较低。改参数的结果应另建实验，不覆盖当前部署验收记录。当前评估不需要H200；更换推理GPU不会自动解决控制器饱和或判据可比性。

证据：[部署报告](rtx_deployment_20261102.md)、[firm原始指标](../../../../benchmarks/Tabero/deployment/artifacts/firm/success_rates_openpi_tactile_20261102_144546.json)、[gentle原始指标](../../../../benchmarks/Tabero/deployment/artifacts/gentle/success_rates_openpi_tactile_20261102_144949.json)、[本地补丁](../../../../benchmarks/Tabero/deployment/reports/tabero_local.patch)。本次仅复核已有运行与源代码，没有更改运行配置或重跑实验。
