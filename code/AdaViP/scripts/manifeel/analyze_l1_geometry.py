#!/usr/bin/env python3
"""Audit native task geometry and align retained L1 analysis traces on CPU.

All internal summaries are first computed within an episode. Decision s=8*j
uses initial geometry for s=0 and post-step geometry at index s-1 otherwise.
These are descriptive state associations, not same-state counterfactual effects.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import yaml
from scipy.stats import spearmanr


TASKS = ("nut_bolt_assembly", "peg_reorientation", "peg_insertion")
MODES = ("full", "utility_mean", "film_mean", "film_off", "film_scale025",
         "film_scale050", "utility_film_mean", "utility_query_mean")
SENSORS = ("front", "side", "wrist", "left tactile", "right tactile", "state", "language")


def scalar(value):
    """Convert finite scalar data to JSON, using null for unavailable statistics."""
    return float(value) if np.isfinite(value) else None


def interval(values):
    """Summarize independent episode descriptors without treating frames as units."""
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if not len(values):
        return {"episodes": 0, "mean": None, "median": None, "q25": None, "q75": None}
    return {"episodes": len(values), "mean": float(values.mean()), "median": float(np.median(values)),
            "q25": float(np.quantile(values, .25)), "q75": float(np.quantile(values, .75))}


def geometry(keypoints_plug, keypoints_socket, lower, upper):
    """Reproduce native average Euclidean keypoint-distance success criteria."""
    difference = keypoints_plug - keypoints_socket
    distance = np.linalg.norm(difference, axis=-1).mean(axis=-1)
    success = distance < upper
    if lower is not None:
        success &= distance > lower
    gap = np.maximum(distance - upper, 0)
    if lower is not None:
        gap = np.maximum(gap, lower - distance)
    return distance, gap, success


def phase_rows(signals, gap_mm, progress_mm):
    """Per-episode phase means; near/far and progress/stall definitions are fixed."""
    phases = {"near": gap_mm <= 5, "far": gap_mm > 5,
              "progressing": progress_mm >= .5, "stalled": np.abs(progress_mm) < .5,
              "regressing": progress_mm <= -.5}
    result = {"counts": {name: int(mask.sum()) for name, mask in phases.items()}}
    for signal, values in signals.items():
        for name, mask in phases.items():
            result[f"{signal}_{name}"] = float(values[mask].mean()) if mask.sum() >= 3 else None
        for left, right in (("near", "far"), ("progressing", "stalled")):
            a, b = result[f"{signal}_{left}"], result[f"{signal}_{right}"]
            result[f"{signal}_{left}_minus_{right}"] = a - b if a is not None and b is not None else None
        result[f"{signal}_spearman_next_chunk_progress"] = (
            scalar(spearmanr(values, progress_mm).correlation)
            if len(values) >= 8 and np.ptp(values) > 1e-8 and np.ptp(progress_mm) > 1e-8 else None)
    return result


def load_job(job):
    """Load and audit one complete run; no simulator or GPU dependencies."""
    directory = Path(job["output"])
    with np.load(directory / "rollouts.npz") as data:
        rollout = {key: data[key] for key in data.files}
    with np.load(directory / "initial_state.npz") as data:
        initial = {key: data[key] for key in data.files}
    cfg = yaml.safe_load((directory / "simulator_config.yaml").read_text())
    rl = cfg.get("rl", cfg.get("task", {}).get("rl", {}))
    env = cfg.get("env", cfg.get("task", {}).get("env", {}))
    assert env["task_type"] == "insertion", (job["task"], env["task_type"])
    lower = rl.get("close_error_thresh_lower")
    upper = rl.get("close_error_thresh_upper", rl.get("close_error_thresh"))
    distance, gap, success = geometry(rollout["task_keypoints_plug"], rollout["task_keypoints_socket"], lower, upper)
    assert np.array_equal(success, rollout["success"]), (job["id"], "geometry/success mismatch")
    assert np.array_equal(success.any(1), rollout["ever_success"])
    start_distance, start_gap, _ = geometry(initial["keypoints_plug"], initial["keypoints_socket"], lower, upper)
    trace = None
    if job["mode"] == "full":
        with np.load(directory / "analysis_trace.npz") as data:
            trace = {key: data[key] for key in data.files}
    return dict(directory=directory, rollout=rollout, distance=distance, gap=gap,
                start_distance=start_distance, start_gap=start_gap,
                lower=lower, upper=upper, trace=trace)


def summarize_job(job, data):
    """Return episode-level geometry and within-episode internal associations."""
    rows, aligned = [], []
    rollout, gap, trace = data["rollout"], data["gap"], data["trace"]
    for env, first in enumerate(rollout["first_success_step"]):
        stop = int(first) if first > 0 else gap.shape[1]
        episode_gap = gap[env, :stop] * 1000
        start_gap = data["start_gap"][env] * 1000
        near_steps = np.flatnonzero(episode_gap <= 5)
        recent = episode_gap[max(0, stop - 100):]
        row = dict(task=job["task"], mode=job["mode"], seed=job["seed"], environment=env,
                   success=bool(first > 0), first_success_step=int(first), start_gap_mm=float(start_gap),
                   minimum_gap_mm=float(episode_gap.min()), terminal_presuccess_gap_mm=float(episode_gap[-1]),
                   reached_near_2_5mm=bool(episode_gap.min() <= 2.5), reached_near_5mm=bool(episode_gap.min() <= 5),
                   reached_near_10mm=bool(episode_gap.min() <= 10), first_near_5mm_step=int(near_steps[0] + 1) if len(near_steps) else -1,
                   last100_net_gap_improvement_mm=float(recent[0] - recent[-1]),
                   last100_gap_range_mm=float(np.ptp(recent)))
        if trace is not None:
            steps = np.arange(trace["utility_raw"].shape[0]) * 8
            valid = steps < stop
            steps = steps[valid]
            # Retained post-step index t-1 is the state at control step t.
            current_gap = np.where(steps == 0, start_gap, gap[env, np.maximum(steps - 1, 0)] * 1000)
            end_steps = np.minimum(steps + 8, stop)
            end_gap = gap[env, end_steps - 1] * 1000
            next_progress = current_gap - end_gap
            utility = trace["utility_raw"][valid, env]
            relative_film = trace["residual_norm"][valid, env] / np.maximum(trace["token_norm"][valid, env], 1e-8)
            attention = trace["attention"][valid, env].mean(axis=1)
            signals = dict(utility_vision=utility[:, 7], utility_tactile=utility[:, 8],
                           film_vision=relative_film[:, :3].mean(axis=1), film_tactile=relative_film[:, 3:5].mean(axis=1),
                           attention_vision=attention[:, :3].sum(axis=1), attention_tactile=attention[:, 3:5].sum(axis=1),
                           attention_state=attention[:, 5], attention_language=attention[:, 6])
            row.update(phase_rows(signals, current_gap, next_progress))
            row["decision_count_presuccess"] = len(steps)
            aligned.append(dict(task=job["task"], seed=job["seed"], environment=env,
                                steps=steps, gap_mm=current_gap, next_chunk_progress_mm=next_progress,
                                **signals))
        rows.append(row)
    return rows, aligned


def make_plots(output, rows, examples, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    selected_modes = ("full", "utility_mean", "film_mean", "film_off")
    for axis, task in zip(axes, TASKS):
        values = [[r["minimum_gap_mm"] for r in rows if r["task"] == task and r["mode"] == mode] for mode in selected_modes]
        axis.boxplot(values, labels=selected_modes, showfliers=True)
        axis.axhline(5, color="gray", linestyle="--", label="5 mm geometry gate")
        axis.set_title(task)
        axis.set_ylabel("Best remaining keypoint gap (mm)")
        axis.tick_params(axis="x", labelrotation=25)
        axis.legend(fontsize=7)
    figure.suptitle("Geometry outcome per episode, before first success; 30 paired episodes/mode/task")
    figure.savefig(output / "geometry_outcomes.png", dpi=160)
    figure.savefig(output / "geometry_outcomes.pdf")
    plt.close(figure)

    for task in TASKS:
        example = next(e for e in examples if e["task"] == task and e["seed"] == 910101 and e["environment"] == 0)
        figure, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True, constrained_layout=True)
        steps = example["steps"]
        axes[0].plot(steps, example["gap_mm"], label="remaining gap")
        axes[0].axhline(5, color="gray", linestyle="--", label="near-goal gate (not contact)")
        axes[0].set_ylabel("Gap to success (mm)")
        axes[1].plot(steps, example["utility_vision"], label="vision-group utility")
        axes[1].plot(steps, example["utility_tactile"], label="tactile-group utility")
        axes[1].set_ylabel("Utility / training RMS")
        axes[2].plot(steps, example["film_vision"], label="vision mean")
        axes[2].plot(steps, example["film_tactile"], label="tactile mean")
        axes[2].set_ylabel("FiLM residual / token norm")
        for name in ("vision", "tactile", "state", "language"):
            axes[3].plot(steps, example[f"attention_{name}"], label=name)
        axes[3].set_ylabel("Modal attention (head mean)")
        axes[3].set_xlabel("Control step before action; only pre-success decisions")
        for axis in axes:
            axis.legend(fontsize=8)
        figure.suptitle(f"{task}: fixed seed 910101 / env0\nDescriptive alignment; no inference of contact or causal modality contribution")
        figure.savefig(output / f"{task}_aligned_env0.png", dpi=160)
        figure.savefig(output / f"{task}_aligned_env0.pdf")
        plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(14, 4.5), constrained_layout=True)
    signal_names = ("utility_tactile", "film_tactile", "attention_tactile")
    for axis, signal in zip(axes, signal_names):
        for index, task in enumerate(TASKS):
            values = [r[f"{signal}_near_minus_far"] for r in rows if r["task"] == task and r["mode"] == "full"
                      and r[f"{signal}_near_minus_far"] is not None]
            if values:
                axis.scatter(np.full(len(values), index), values, s=20, alpha=.6)
                axis.plot([index-.18, index+.18], [np.mean(values)] * 2, color="black")
        axis.axhline(0, color="gray", linestyle="--")
        axis.set_xticks(range(3)); axis.set_xticklabels(TASKS, rotation=20, ha="right", fontsize=8)
        axis.set_ylabel("Within-episode near minus far")
        axis.set_title(signal)
    figure.suptitle("Each dot is one episode with >=3 decisions in both phases; near = gap <=5 mm")
    figure.savefig(output / "within_episode_phase_changes.png", dpi=160)
    figure.savefig(output / "within_episode_phase_changes.pdf")
    plt.close(figure)


def followup_main(args):
    """Audit capture/gated follow-up jobs and report current geometric outcomes."""
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = json.loads((args.source / "jobs.json").read_text())
    selected_jobs = [job for job in jobs if job.get("kind") in ("capture", "gated")
                     and job["state"] == "completed"]
    rows, gates, thresholds = [], [], {}
    for job in selected_jobs:
        data = load_job(job)
        new_rows, _ = summarize_job(job, data)
        rows.extend(new_rows)
        thresholds[job["task"]] = {"lower_m": data["lower"], "upper_m": data["upper"]}
        geometry_path = data["directory"] / "decision_geometry.npz"
        if geometry_path.exists():
            with np.load(geometry_path) as archive:
                decision_geo = {key: archive[key] for key in archive.files}
            steps = np.arange(len(decision_geo["distance_m"])) * 8
            expected_distance = data["distance"][:, np.maximum(steps - 1, 0)].T.copy()
            expected_distance[0] = data["start_distance"]
            np.testing.assert_allclose(decision_geo["distance_m"], expected_distance, atol=1e-6, rtol=0)
            near = expected_distance <= data["upper"] + .005
            before_success = np.stack([~data["rollout"]["success"][:, :step].any(1) for step in steps])
            np.testing.assert_array_equal(decision_geo["near"], near)
            np.testing.assert_array_equal(decision_geo["ever_success"], ~before_success)
            expected_active = (near if job["mode"].endswith("_near") else ~near) & before_success
            if job["mode"] == "full":
                expected_active[:] = False
            np.testing.assert_array_equal(decision_geo["active"], expected_active)
            gates.append(dict(task=job["task"], mode=job["mode"], seed=job["seed"],
                              audited_decisions=int(near.size), near_presuccess_decisions=int((near & before_success).sum()),
                              active_decisions=int(expected_active.sum()), triggered_episodes=int(expected_active.any(0).sum()),
                              decision_geometry_independently_verified=True))
    summaries = {}
    modes = ("full", "utility_mean_near", "utility_mean_far", "film_mean_near", "film_mean_far")
    for mode in modes:
        chosen = [row for row in rows if row["task"] == "nut_bolt_assembly" and row["mode"] == mode]
        summaries[mode] = dict(episodes=len(chosen), complete=len(chosen) == 30,
            successes=sum(row["success"] for row in chosen), near_episodes=sum(row["reached_near_5mm"] for row in chosen),
            minimum_gap_mm=interval([row["minimum_gap_mm"] for row in chosen]),
            failed_terminal_gap_mm=interval([row["terminal_presuccess_gap_mm"] for row in chosen if not row["success"]]))
        if mode != "full" and chosen:
            baseline = {(row["seed"], row["environment"]): row for row in rows
                        if row["task"] == "nut_bolt_assembly" and row["mode"] == "full"}
            paired = [(baseline[(row["seed"], row["environment"])], row) for row in chosen
                      if (row["seed"], row["environment"]) in baseline]
            summaries[mode]["paired_geometry"] = dict(episodes=len(paired),
                lost_success=sum(a["success"] and not b["success"] for a, b in paired),
                gained_success=sum(not a["success"] and b["success"] for a, b in paired),
                lost_success_still_near=sum(a["success"] and not b["success"] and b["reached_near_5mm"] for a, b in paired),
                lost_near=sum(a["reached_near_5mm"] and not b["reached_near_5mm"] for a, b in paired),
                gained_near=sum(not a["reached_near_5mm"] and b["reached_near_5mm"] for a, b in paired))
    fields = sorted(set().union(*(row.keys() for row in rows))) if rows else []
    if rows:
        stream = io.StringIO(); writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows); (args.output / "episodes.csv").write_text(stream.getvalue())
    report = dict(source=str(args.source), completed_runs=len(selected_jobs), audited_episodes=len(rows),
                  geometry_success_mismatches=0, thresholds=thresholds, gates=gates, nut_bolt_assembly=summaries,
                  limitations="Current-region intervention, not contact or additive stage contributions; capture reruns reuse old seeds; partial results clearly labeled; mean keypoint gap is not literal physical clearance")
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    lines = ["# 分区域干预：任务几何分析", "", f"已复核{len(selected_jobs)}组/{len(rows)}条完整轨迹；成功判据与几何零分歧。在线near/far门控另外按保存的动作前keypoints和成功历史独立重建。", "",
             "| 螺母螺栓模式 | 已完成 | 成功 | 达到gap≤5mm | 最小gap中位数（mm） |", "| --- | --- | --- | --- | --- |"]
    for mode, values in summaries.items():
        median = values["minimum_gap_mm"]["median"]
        text = f"{median:.3f}" if median is not None else "—"
        lines.append(f"| {mode} | {values['episodes']}/30 | {values['successes']} | {values['near_episodes']} | {text} |")
    lines += ["", "near/far是当前keypoint几何区域，可反复切换，并排除已有成功的轨迹。修改早期动作会改变后续状态与门控触发次数；两区域收益不能简单相加。两种均值干预都属于推理扰动，不能替代匹配重训。", "", "[完整数据与独立门控检查](summary.json) · [逐episode数据](episodes.csv)"]
    if all(values["complete"] for values in summaries.values()):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
        for index, field in enumerate(("successes", "near_episodes")):
            axes[index].bar(range(len(modes)), [summaries[mode][field] / 30 * 100 for mode in modes])
            axes[index].set_xticks(range(len(modes))); axes[index].set_xticklabels(modes, rotation=25, ha="right", fontsize=8)
            axes[index].set_ylim(0, 100); axes[index].set_ylabel("Episodes (%)")
            axes[index].set_title("Success" if field == "successes" else "Reached near-goal geometry (gap <=5 mm)")
        figure.suptitle("Nut-bolt: current-region interventions, 30 paired episodes/mode")
        figure.savefig(args.output / "gated_geometry.png", dpi=160)
        figure.savefig(args.output / "gated_geometry.pdf")
        plt.close(figure)
        lines += ["", "[成功与目标几何到达率对照](gated_geometry.png)"]
    (args.output / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"output": str(args.output), "completed_runs": len(selected_jobs), "audited_episodes": len(rows), "geometry_success_mismatches": 0}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/data/wangzihao/outputs/manifeel_l1_analysis_20261109"))
    parser.add_argument("--output", type=Path, default=Path("/data/wangzihao/outputs/manifeel_l1_mechanisms_20261110/geometry"))
    parser.add_argument("--followup", action="store_true", help="Read capture/gated mechanism jobs and report partial or final region interventions")
    args = parser.parse_args()
    if args.followup:
        if args.output.name == "geometry":
            raise ValueError("Use a separate --output geometry_followup to preserve the initial720-episode analysis")
        followup_main(args)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = json.loads((args.source / "jobs.json").read_text())
    rows, examples, thresholds = [], [], {}
    for job in jobs:
        if job["calibration"]:
            continue
        assert job["state"] == "completed"
        data = load_job(job)
        thresholds[job["task"]] = dict(lower_m=data["lower"], upper_m=data["upper"], task_type="insertion")
        job_rows, job_examples = summarize_job(job, data)
        rows.extend(job_rows); examples.extend(job_examples)
    assert len(rows) == 720 and len(examples) == 90
    fields = sorted(set().union(*(r.keys() for r in rows)))
    stream = io.StringIO(); writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    (args.output / "episodes.csv").write_text(stream.getvalue())
    (args.output / "episodes.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    summaries = {}
    signal_names = ("utility_vision", "utility_tactile", "film_vision", "film_tactile", "attention_vision", "attention_tactile", "attention_state", "attention_language")
    for task in TASKS:
        summaries[task] = {"geometry": {}, "within_episode_associations": {}}
        for mode in MODES:
            selected = [r for r in rows if r["task"] == task and r["mode"] == mode]
            summaries[task]["geometry"][mode] = dict(episodes=len(selected), successes=sum(r["success"] for r in selected),
                reached_near_2_5mm=sum(r["reached_near_2_5mm"] for r in selected), reached_near_5mm=sum(r["reached_near_5mm"] for r in selected),
                reached_near_10mm=sum(r["reached_near_10mm"] for r in selected), minimum_gap_mm=interval([r["minimum_gap_mm"] for r in selected]),
                terminal_gap_mm_failed=interval([r["terminal_presuccess_gap_mm"] for r in selected if not r["success"]]),
                failed_last100_gap_change_mm=interval([r["last100_net_gap_improvement_mm"] for r in selected if not r["success"]]))
        selected = [r for r in rows if r["task"] == task and r["mode"] == "full"]
        summaries[task]["decision_gate_exposure"] = dict(
            episodes_with_near=sum(r["counts"]["near"] > 0 for r in selected),
            near_decisions=sum(r["counts"]["near"] for r in selected),
            presuccess_decisions=sum(r["decision_count_presuccess"] for r in selected),
            episodes_both_regions_at_least_three=sum(r["counts"]["near"] >= 3 and r["counts"]["far"] >= 3 for r in selected))
        baseline = {(r["seed"], r["environment"]): r for r in selected}
        for mode in MODES[1:]:
            other = {(r["seed"], r["environment"]): r for r in rows if r["task"] == task and r["mode"] == mode}
            pairs = [(baseline[key], other[key]) for key in baseline]
            summaries[task]["geometry"][mode]["paired_vs_full"] = dict(
                lost_success=sum(a["success"] and not b["success"] for a, b in pairs),
                gained_success=sum(not a["success"] and b["success"] for a, b in pairs),
                lost_success_still_near=sum(a["success"] and not b["success"] and b["reached_near_5mm"] for a, b in pairs),
                lost_near=sum(a["reached_near_5mm"] and not b["reached_near_5mm"] for a, b in pairs),
                gained_near=sum(not a["reached_near_5mm"] and b["reached_near_5mm"] for a, b in pairs))
        for signal in signal_names:
            summaries[task]["within_episode_associations"][signal] = {
                suffix: interval([r[f"{signal}_{suffix}"] for r in selected])
                for suffix in ("near_minus_far", "progressing_minus_stalled", "spearman_next_chunk_progress")}
    report = dict(source=str(args.source), episodes=720, audited_steps=720*500, geometry_success_mismatches=0,
                  thresholds=thresholds, near_goal_gate_mm=5, progress_chunk_steps=8, progress_threshold_mm=.5,
                  alignment="Decision s=8*j: initial at s=0, post-step index s-1 otherwise; next chunk ends at min(s+8, first_success,500)",
                  aggregation="Per-episode statistics then equal episode summaries; no frame-level significance tests",
                  limitations=["No object-target contact forces retained; near-goal is not contact", "Quaternion axis angle not the configured success criterion, including peg_reorientation", "Observational association only; different intervention policies have different subsequent state distributions", "Near/far paired statistics require >=3 decisions in both phases, so represent a restricted subset", "No held-out utility ground-truth labels; analysis is predicted utility only", "One training seed, three fixed evaluation batches"], tasks=summaries)
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    make_plots(args.output, rows, examples, summaries)
    lines = ["# ManiFeel内部信号与任务几何进展", "", "CPU离线分析；覆盖既有720条评测轨迹，无新增rollout或训练。", "",
             "## 几何与计分验收", "", "从保存的四对keypoints重算360,000个控制步的成功判据，与原生success零分歧。三个任务当前task_type均为insertion；peg_reorientation的实际成功判据也是keypoint距离区间，并非单独的四元数角误差。", "",
             "| 任务 | 实际成功条件 |", "| --- | --- |"]
    for task, threshold in thresholds.items():
        condition = f"mean keypoint distance < {threshold['upper_m']*1000:.4f} mm"
        if threshold["lower_m"] is not None:
            condition = f"{threshold['lower_m']*1000:.4f} mm < mean keypoint distance < {threshold['upper_m']*1000:.4f} mm"
        lines.append(f"| {task} | {condition} |")
    lines += ["", "剩余gap为距离成功阈值/区间的非负距离。near-goal定义为gap≤5mm，另保存2.5/10mm敏感性统计；这是任务几何阶段，**不是物体—目标接触**。", "",
              "## 干预后的几何结果", "", "| 任务 | 模式 | 成功 | 曾达到near-goal≤5mm | 最小gap中位数（mm） |", "| --- | --- | --- | --- | --- |"]
    for task in TASKS:
        for mode in ("full", "utility_mean", "film_mean", "film_off"):
            value = summaries[task]["geometry"][mode]
            lines.append(f"| {task} | {mode} | {value['successes']}/30 | {value['reached_near_5mm']}/30 | {value['minimum_gap_mm']['median']:.3f} |")
    nut = summaries["nut_bolt_assembly"]["geometry"]
    lines += ["", "[几何结果图](geometry_outcomes.png) · [逐episode数据](episodes.csv)", "",
              f"螺母螺栓配对检查：固定FiLM丢失{nut['film_mean']['paired_vs_full']['lost_success']}个full成功，其中{nut['film_mean']['paired_vs_full']['lost_success_still_near']}个仍达到near-goal；关闭FiLM丢失{nut['film_off']['paired_vs_full']['lost_success']}个，其中{nut['film_off']['paired_vs_full']['lost_success_still_near']}个仍达到near-goal。性能下降多伴随无法接近成功几何区域，而不只是最后阈值附近失败。固定utility丢失{nut['utility_mean']['paired_vs_full']['lost_success']}个成功，其中{nut['utility_mean']['paired_vs_full']['lost_success_still_near']}个仍能接近near-goal；该扰动同时包含接近不足和近目标失败两类。此为这些配对轨迹的行为分类，不是接触原因归因。", "",
              "## 门控曝光量：用于决定下一轮分区域实验", "", "| 任务 | 动作前曾处于near的episode | near决策 / 全部成功前决策 | 两区域各≥3决策的episode |", "| --- | --- | --- | --- |"]
    for task in TASKS:
        exposure = summaries[task]["decision_gate_exposure"]
        lines.append(f"| {task} | {exposure['episodes_with_near']}/30 | {exposure['near_decisions']}/{exposure['presuccess_decisions']} | {exposure['episodes_both_regions_at_least_three']}/30 |")
    lines += ["", "螺母螺栓有足够near决策，适合采用当前5mm几何门控；其余两任务大多在一个action chunk中越过该区域，不能将near几乎未触发的干预当作阴性机制证据。下一轮near/far闭环优先限定螺母螺栓，保留其余任务的同观测重放。", "",
              "## 同一轨迹内的阶段变化", "", "每条轨迹先计算near−far的信号均值差，再跨轨迹汇总；必须两阶段各≥3个决策。正负均报告，不能用信号变化推断因果贡献。", "",
              "| 任务 | 信号 | 有效episode数 | near−far平均差 |", "| --- | --- | --- | --- |"]
    for task in TASKS:
        for signal in ("utility_tactile", "film_tactile", "attention_tactile"):
            value = summaries[task]["within_episode_associations"][signal]["near_minus_far"]
            mean = f"{value['mean']:+.4f}" if value['mean'] is not None else "—"
            lines.append(f"| {task} | {signal} | {value['episodes']}/30 | {mean} |")
    lines += ["", "[逐episode阶段差图](within_episode_phase_changes.png)", "", "所有full轨迹的决策时刻严格与动作前状态对齐；下一个8步chunk的gap下降≥0.5mm称为progressing，绝对变化<0.5mm称为stalled，反向变化≤−0.5mm称为regressing。这些是几何运动分类，不是接触或任务原因标签。各信号与后续chunk进展的逐episode Spearman描述也保存在summary.json，未作显著性宣称。", "", "代表轨迹固定seed910101/env0，不按成功挑选："]
    for task in TASKS:
        lines.append(f"- [{task}：几何、utility、FiLM与attention对齐]({task}_aligned_env0.png)")
    lines += ["", "## 当前证据边界", "", "成功率之外，本报告能区分策略是否接近目标几何区域、是否停滞，以及内部信号是否随状态阶段变化。它不能证明相同状态下改变utility会产生有益纠偏；该环节需要同观测、同扩散噪声的反事实重放。不同rollout同一时间步的信号差不作因果比较。", "", "FiLM残差/特征范数不能解释为模态贡献比例；attention概率不能直接解释为信任或动作贡献；归一化utility量纲不是物理收益。阶段对比还受进入near区域的轨迹子集选择影响。", "", "[完整统计与定义](summary.json)"]
    (args.output / "REPORT.md").write_text("\n".join(lines) + "\n")
    (args.output / "script_sha256.json").write_text(json.dumps({"script": str(Path(__file__).resolve()), "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "episodes": 720, "audited_steps": 360000, "geometry_success_mismatches": 0}))


if __name__ == "__main__":
    main()
