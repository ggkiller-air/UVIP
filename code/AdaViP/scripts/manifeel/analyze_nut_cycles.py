#!/usr/bin/env python3
"""Exploratory nut-operation cycle check prompted by a plotted tactile-utility trace.

All 30 full-policy episodes are retained; associations are computed within each
episode. Fixed future lags 0/8/16 control steps are all reported, never optimized.
Gripper data are commands, not measured finger openings or contact forces.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import spearmanr
import yaml


LAGS = (0, 8, 16)
SIGNALS = ("gripper_target_mm", "command_z_rotation_rad", "plug_yaw_change_deg", "plug_rotation_angle_deg", "gap_progress_mm")


def summarize(values):
    values = np.asarray([x for x in values if x is not None], dtype=float)
    if not len(values):
        return dict(episodes=0, mean=None, median=None, q25=None, q75=None, positive=0, negative=0)
    return dict(episodes=len(values), mean=float(values.mean()), median=float(np.median(values)),
                q25=float(np.quantile(values, .25)), q75=float(np.quantile(values, .75)),
                positive=int((values > 0).sum()), negative=int((values < 0).sum()))


def quaternion_yaw(quaternions):
    """World-Z Euler yaw diagnostic; report pitch singularity exposure separately."""
    q = quaternions / np.maximum(np.linalg.norm(quaternions, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = np.moveaxis(q, -1, 0)
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y*y + z*z))
    pitch = np.arcsin(np.clip(2 * (w*y - z*x), -1, 1))
    return yaw, np.abs(np.cos(pitch)) < .1


def quaternion_rotation_angle(a, b):
    """Sign-invariant shortest orientation difference in degrees."""
    a = a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-12)
    return np.rad2deg(2 * np.arccos(np.clip(np.abs((a * b).sum(-1)), 0, 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/data/wangzihao/outputs/manifeel_l1_analysis_20261109"))
    parser.add_argument("--output", type=Path, default=Path("/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/nut_cycles"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in json.loads((args.source / "jobs.json").read_text())
            if not j["calibration"] and j["mode"] == "full" and j["task"] == "nut_bolt_assembly"]
    episodes, example = [], None
    for job in jobs:
        assert job["state"] == "completed"
        directory = Path(job["output"])
        cfg = yaml.safe_load((directory / "simulator_config.yaml").read_text())
        cfg = cfg.get("task", cfg)
        assert cfg["env"]["task_type"] == "insertion"
        assert cfg["rl"]["max_episode_length"] == 100000
        assert cfg["rl"]["rot_action_scale"] == [.05, .05, .05]
        assert cfg["env"].get("clipActions") is None
        with np.load(directory / "rollouts.npz") as archive:
            ro = {key: archive[key] for key in archive.files}
        with np.load(directory / "initial_state.npz") as archive:
            initial = {key: archive[key] for key in archive.files}
        with np.load(directory / "analysis_trace.npz") as archive:
            utility = archive["utility_raw"].copy()
        for env, first in enumerate(ro["first_success_step"]):
            stop = int(first) if first > 0 else 500
            steps = np.arange(len(utility)) * 8
            steps = steps[steps < stop]
            u = utility[:len(steps), env, 8]  # Tactile-group normalized predicted utility.
            q = np.concatenate((initial["plug_quat"][env:env+1], ro["task_plug_quat"][env]), axis=0)
            yaw, singular = quaternion_yaw(q)
            distances = np.linalg.norm(ro["task_keypoints_plug"][env] - ro["task_keypoints_socket"][env], axis=-1).mean(-1)
            initial_distance = np.linalg.norm(initial["keypoints_plug"][env] - initial["keypoints_socket"][env], axis=-1).mean()
            gap = np.maximum(np.r_[initial_distance, distances] - .018, 0) * 1000
            row = dict(seed=job["seed"], environment=env, success=bool(first > 0), stop_step=stop,
                       decisions=len(steps), yaw_singularity_samples=int(singular[:stop+1].sum()),
                       utility_std=float(u.std()), utility_min=float(u.min()), utility_max=float(u.max()))
            # Hypothesis-driven descriptive peak detector; fixed settings apply to every episode.
            peaks = find_peaks(u, prominence=max(.5 * float(u.std()), .01), distance=3)[0]
            row["utility_peak_count"] = len(peaks)
            row["utility_peak_steps"] = steps[peaks].tolist()
            row["median_peak_interval_steps"] = float(np.median(np.diff(steps[peaks]))) if len(peaks) >= 3 else None
            row["peak_interval_q25_steps"] = float(np.quantile(np.diff(steps[peaks]), .25)) if len(peaks) >= 3 else None
            row["peak_interval_q75_steps"] = float(np.quantile(np.diff(steps[peaks]), .75)) if len(peaks) >= 3 else None
            plot_data = {}
            for lag in LAGS:
                starts = steps + lag
                valid = starts + 8 <= stop  # Require the full compared chunk before first success.
                start = starts[valid]
                signals = {"gripper_target_mm": np.array([ro["actions"][env, s:s+8, 6].mean() * 1000 for s in start]),
                           "command_z_rotation_rad": np.array([ro["actions"][env, s:s+8, 5].mean() * .05 for s in start]),
                           "plug_yaw_change_deg": np.rad2deg(np.arctan2(np.sin(yaw[start+8]-yaw[start]), np.cos(yaw[start+8]-yaw[start]))),
                           "plug_rotation_angle_deg": quaternion_rotation_angle(q[start], q[start+8]),
                           "gap_progress_mm": gap[start] - gap[start+8]}
                if lag == 0:
                    plot_data = dict(steps=steps[valid], utility=u[valid], gap=gap[steps[valid]], **signals)
                for scope in ("all", "near"):
                    scope_mask = np.ones(len(start), dtype=bool) if scope == "all" else gap[steps[valid]] <= 5
                    values_u = u[valid][scope_mask]
                    row[f"{scope}_lag{lag}_decision_count"] = len(values_u)
                    for signal, values in signals.items():
                        values = values[scope_mask]
                        key = f"{scope}_lag{lag}_{signal}"
                        enough = len(values_u) >= 8 and np.ptp(values_u) > .01 and np.ptp(values) > 1e-8
                        row[f"{key}_spearman"] = float(spearmanr(values_u, values).correlation) if enough else None
                        if enough:
                            lower, upper = np.quantile(values_u, [.25, .75])
                            row[f"{key}_upper_minus_lower_quartile"] = float(values[values_u >= upper].mean() - values[values_u <= lower].mean())
                        else:
                            row[f"{key}_upper_minus_lower_quartile"] = None
            if job["seed"] == 910101 and env == 0:
                example = plot_data
            episodes.append(row)
    assert len(episodes) == 30
    summaries = {}
    for scope in ("all", "near"):
        summaries[scope] = {}
        for lag in LAGS:
            summaries[scope][str(lag)] = {
                signal: {metric: summarize([r[f"{scope}_lag{lag}_{signal}_{metric}"] for r in episodes])
                         for metric in ("spearman", "upper_minus_lower_quartile")}
                for signal in SIGNALS}
    output = dict(hypothesis_origin="Exploratory hypothesis prompted by full nut seed910101/env0 tactile-utility plot; same30 retained episodes, not independent confirmation",
                  protocol="Within-episode correlations; positive lag means utility at time t versus upcoming8-step command/motion chunk beginning t+lag; require whole chunk before first success; all fixed lags0/8/16 reported",
                  peak_detector="scipy.find_peaks prominence=max(0.5*within-episode utility SD,0.01), distance3decisions=24steps; period described only episodes with>=3peaks; no optimized frequency/lag",
                  source=str(args.source), episodes=30, peak_interval_steps=summarize([r["median_peak_interval_steps"] for r in episodes]),
                  peak_counts=summarize([r["utility_peak_count"] for r in episodes]),
                  yaw_singularity_samples=sum(r["yaw_singularity_samples"] for r in episodes),
                  associations=summaries,
                  semantics={"gripper": "7th command directly sets each finger's target joint position in metres; actual DOF widths not retained",
                             "rotation_command": "World-frame axis-angle increment; action3:6 scaled0.05rad, reported mean Z component per controlstep",
                             "plug_rotation": "Observed net plug quaternion change over8steps, shortest sign-invariant angle; yaw is supplemental world-Z Euler diagnostic, not accumulated angular path",
                             "native_primitive": "No programmed periodic screw primitive in task_type=insertion; primitive only terminal placement/screwing modes at episode100000"},
                  limitations=["Association does not establish causal direction, successful regrasp, contact or useful rotation", "Same trajectories that suggested hypothesis, one model seed", "All30 episodes included; phase-subset eligible counts disclosed", "No frame-level significance or best-lag selection", "Temporal autocorrelation and common state dependence remain", "High-vs-low utility is per-episode quartile comparison, not an intervention"])
    (args.output / "summary.json").write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    (args.output / "episodes.json").write_text(json.dumps(episodes, indent=2, allow_nan=False) + "\n")
    stream = io.StringIO(); writer = csv.DictWriter(stream, fieldnames=list(episodes[0])); writer.writeheader(); writer.writerows(episodes)
    (args.output / "episodes.csv").write_text(stream.getvalue())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(5, 1, figsize=(11, 12), sharex=True, constrained_layout=True)
    plot_fields = (("utility", "Tactile utility\n(training RMS units)"), ("gripper_target_mm", "Finger target\n(mm; command)"),
                   ("command_z_rotation_rad", "Z rotation command\n(rad/control step)"),
                   ("plug_yaw_change_deg", "Plug yaw change\n(deg / 8 steps)"), ("gap", "Remaining gap\n(mm)"))
    for axis, (key, label) in zip(axes, plot_fields):
        axis.plot(example["steps"], example[key]); axis.set_ylabel(label); axis.grid(alpha=.2)
    axes[-1].set_xlabel("Control step; each command/motion summary spans the upcoming8steps")
    figure.suptitle("Hypothesis-generating example: nut seed910101/env0 (fixed)\nCommand associations are not measured gripper opening/contact or causal task contribution")
    figure.savefig(args.output / "nut_cycle_example.png", dpi=160); figure.savefig(args.output / "nut_cycle_example.pdf"); plt.close(figure)
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    for axis, signal in zip(axes, SIGNALS[:3]):
        for index, lag in enumerate(LAGS):
            values = [r[f"all_lag{lag}_{signal}_spearman"] for r in episodes if r[f"all_lag{lag}_{signal}_spearman"] is not None]
            axis.scatter(np.full(len(values), index), values, alpha=.55, s=20)
            axis.plot([index-.2,index+.2], [np.median(values)]*2, color="black")
        axis.axhline(0,color="gray",linestyle="--"); axis.set_ylim(-1,1); axis.set_xticks(range(3)); axis.set_xticklabels(LAGS)
        axis.set_xlabel("Fixed future lag (controlsteps)");axis.set_ylabel("Within-episode Spearman rho");axis.set_title(signal)
    figure.suptitle("Each dot is one full-policy episode; all fixed lags reported, no frame-level significance")
    figure.savefig(args.output / "episode_lag_associations.png",dpi=160);figure.savefig(args.output / "episode_lag_associations.pdf");plt.close(figure)
    lines = ["# 螺母任务的utility与操作周期：探索性检查", "", "假设来自已画出的seed910101/env0轨迹：触觉utility似乎存在重复峰值。本检查使用全部30条既有full轨迹，属于假设生成数据的进一步描述，尚非独立验证。", "", "## 指令与物理量的区别", "", "核对原生代码：第7维action直接设置每根手指的目标关节位置；旋转action乘0.05形成世界坐标axis-angle增量。当前task_type=insertion，不执行placement/screwing终止primitive，因此不是环境脚本按50步自动旋转。记录中没有真实手指关节开度或接触力，不能将指令直接称为实际开合/重抓。", "", "## 固定lag关联", "", "utility(t)与从t+lag开始的8步指令均值/真实plug旋转变化计算逐episode Spearman，再对episode汇总。lag固定为0/8/16，不择优；截去成功后及不完整chunk。", "", "| 信号 | lag | 有效episode | rho中位数 | 四分位区间 | 正 / 负相关episode |", "| --- | --- | --- | --- | --- | --- |"]
    for signal in SIGNALS:
        for lag in LAGS:
            value=summaries['all'][str(lag)][signal]['spearman']
            lines.append(f"| {signal} | {lag} | {value['episodes']}/30 | {value['median']:+.3f} | [{value['q25']:+.3f}, {value['q75']:+.3f}] | {value['positive']} / {value['negative']} |")
    peak=output['peak_interval_steps']
    lines += ["", f"固定检测器下，{peak['episodes']}/30条轨迹有至少3个utility局部峰；逐episode峰间隔中位数再跨episode取中位数为{peak['median']:.1f}控制步，四分位区间[{peak['q25']:.1f}, {peak['q75']:.1f}]。峰检测参数统一使用，并非拟合出一个最优周期。", "", "[固定代表轨迹的指令/旋转/几何对齐图](nut_cycle_example.png) · [每条轨迹全部固定lag相关图](episode_lag_associations.png)", "", "## 操作周期候选", "", "lag0时，高触觉utility通常伴随较大的手指目标开度和正方向Z旋转命令；但实际plug的8步净旋转角更小，几何gap的同期下降也更少。固定代表轨迹中，正向命令段物体yaw变化接近零，反向命令段物体yaw变化较大。这支持进一步检查utility是否编码了开合/回转操作周期，而不是简单解释为‘utility越高，当下任务进展越大’。", "", "near-goal子集（当前remaining gap≤5mm）同样计算，全部lag与有效episode数在summary.json。该子集排除了部分接近过程，但仍含时间自相关和状态混杂。", "", "| near-goal子集，lag0 | 有效episode | rho中位数 |", "| --- | --- | --- |"]
    for signal in SIGNALS:
        value=summaries['near']['0'][signal]['spearman']
        lines.append(f"| {signal} | {value['episodes']}/30 | {value['median']:+.3f} |")
    lines += ["", "## 结论边界", "", "这些关联支持研究‘操作周期中的感知调制’这一候选问题；不能据此证明utility触发了重抓、识别到接触、减少滑动或提高了旋拧效率。需要同状态反事实重放以及对应实际DOF/接触观测来进一步区分。异号和弱关联同样保留。", "", "旋转角是8步两端四元数的最短净姿态差，不是角运动路径总量。Yaw为世界Z轴Euler诊断，本批次未出现检测到的pitch奇异区间；其正负号不单独表示任务进展。", "", "[完整定义与统计](summary.json) · [逐episode表](episodes.csv)"]
    (args.output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'output':str(args.output),'episodes':len(episodes),'peak_intervals':output['peak_interval_steps']}))


if __name__ == '__main__':
    main()
