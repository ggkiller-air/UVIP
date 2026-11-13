#!/usr/bin/env python3
"""Aggregate paired-noise L1 replay by original episodes, never by video frames."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import time

import numpy as np


META = {"capture", "decision", "control_step", "environment_index", "noise_seed", "paired_seed",
        "mode", "near", "pre_success", "distance_m", "utility_swap_eligible", "donor_environment_index"}
MODE_ORDER = ["full", "full_repeat", "utility_mean", "utility_film_mean", "utility_query_mean",
              "film_mean", "film_off", "utility_swap"]
PANELS = [
    ("utility_film_applied_delta_rms", "Utility to FiLM: delta RMS", 1.),
    ("utility_query_applied_delta_rms", "Utility to query: delta RMS", 1.),
    ("film_applied_delta_rms", "Applied FiLM: delta RMS", 1.),
    ("query_delta_rms", "Attention query: delta RMS", 1.),
    ("attention_total_variation_mean_head", "Attention: mean-head total variation", 1.),
    ("conditioning_relative_delta_norm", "Conditioning: relative delta norm", 1.),
    ("action_normalized_delta_rms", "Valid normalized action: delta RMS", 1.),
    ("translation_command_delta_m_rms", "Translation command: delta RMS (mm)", 1000.),
    ("rotation_command_delta_rad_rms", "Axis-angle command: delta RMS (rad)", 1.),
]


def truth(value):
    return str(value).strip().lower() in ("true", "1")


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def completed_replays(root):
    """Use queue outputs when present, with a complete-marker discovery fallback."""
    candidates = set()
    jobs_path = root / "jobs.json"
    if jobs_path.exists():
        for job in json.loads(jobs_path.read_text()):
            if job.get("kind") == "replay" and job.get("state") == "completed":
                path = job.get("output") or job.get("result", {}).get("source")
                if path:
                    candidates.add(Path(path))
    replay_root = root / "replays"
    if replay_root.exists():
        candidates.update(p.parent for p in replay_root.rglob("COMPLETE.json"))
    return sorted(p for p in candidates if (p / "COMPLETE.json").exists())


def collect_rows(directories):
    """Load validated completed jobs and retain independent episode identity."""
    rows, audits = [], []
    duplicate_sources = set()
    for directory in directories:
        complete = json.loads((directory / "COMPLETE.json").read_text())
        protocol = json.loads((directory / "protocol.json").read_text())
        if complete.get("state") != "complete" or not complete.get("all_repeat_checks_passed"):
            raise ValueError(f"Replay lacks passed controls: {directory}")
        repeat = json.loads((directory / "repeat_audits.json").read_text())
        if not repeat or not all(item.get("full_repeat_bitwise_equal") for item in repeat):
            raise ValueError(f"Invalid full-repeat audits: {directory}")
        with (directory / "per_observation_metrics.csv").open() as stream:
            for raw in csv.DictReader(stream):
                # The directory containing captures identifies one original rollout
                # batch. Filename/env index alone would collide between seed runs.
                source = str(Path(raw["capture"]).parent.resolve())
                identity = (source, int(raw["decision"]), int(raw["environment_index"]),
                            int(raw["noise_seed"]), raw["mode"])
                if identity in duplicate_sources:
                    raise ValueError(f"Duplicate replay source sample: {identity}")
                duplicate_sources.add(identity)
                metrics = {key: float(value) for key, value in raw.items() if key not in META}
                if not all(np.isfinite(value) for value in metrics.values()):
                    raise ValueError(f"Nonfinite replay metric: {directory}")
                if raw["mode"] in ("full", "full_repeat"):
                    for key, value in metrics.items():
                        expected = 1. if key == "conditioning_cosine" else 0.
                        # Cosine of identical float vectors can differ minutely from1.
                        tolerance = 1e-5 if key == "conditioning_cosine" else 0.
                        if abs(value - expected) > tolerance:
                            raise ValueError(f"Nonzero matched control {key}: {value}")
                rows.append(dict(task=protocol["task_id"], source_run=source,
                                 environment=int(raw["environment_index"]), decision=int(raw["decision"]),
                                 control_step=int(raw["control_step"]), noise_seed=int(raw["noise_seed"]),
                                 mode=raw["mode"], near=truth(raw["near"]),
                                 pre_success=truth(raw["pre_success"]),
                                 swap_eligible=truth(raw["utility_swap_eligible"]), metrics=metrics))
        native = []
        for path in sorted(directory.glob("capture*/audit.json")):
            data = json.loads(path.read_text())
            if "native_reconstruction" in data:
                native.append(dict(source=data["source"], original_device=data.get("original_device"),
                                   replay_device=protocol["device"], errors=data["native_reconstruction"]))
        audits.append(dict(directory=str(directory), task=protocol["task_id"],
                           captures=complete["captures"], repeat_checks=len(repeat),
                           full_repeat_bitwise_equal=True, native_reconstruction=native))
    return rows, audits


def aggregate(rows):
    """Noise mean -> captured-decision mean -> episode mean -> equal run mean."""
    decisions = defaultdict(list)
    for row in rows:
        if not row["pre_success"] or (row["mode"] == "utility_swap" and not row["swap_eligible"]):
            continue
        for region in ("all", "near" if row["near"] else "far"):
            key = (row["task"], row["mode"], region, row["source_run"], row["environment"], row["decision"])
            decisions[key].append(row["metrics"])
    episodes = defaultdict(list)
    for key, values in decisions.items():
        metric_names = set(values[0])
        if any(set(v) != metric_names for v in values):
            raise ValueError("Metric schema differs within a repeated observation")
        mean = {name: float(np.mean([v[name] for v in values])) for name in sorted(metric_names)}
        episodes[key[:-1]].append(dict(metrics=mean, noise_rows=len(values)))
    episode_rows = []
    runs = defaultdict(list)
    for key, captures in sorted(episodes.items()):
        task, mode, region, source, environment = key
        means = {name: float(np.mean([c["metrics"][name] for c in captures])) for name in captures[0]["metrics"]}
        row = dict(task=task, mode=mode, region=region, source_run=source, environment=environment,
                   captured_decisions=len(captures), noise_rows=sum(c["noise_rows"] for c in captures), metrics=means)
        episode_rows.append(row)
        runs[(task, mode, region, source)].append(row)
    run_rows = []
    groups = defaultdict(list)
    for key, ep in sorted(runs.items()):
        task, mode, region, source = key
        means = {name: float(np.mean([e["metrics"][name] for e in ep])) for name in ep[0]["metrics"]}
        row = dict(task=task, mode=mode, region=region, source_run=source,
                   episodes=len(ep), captured_decisions=sum(e["captured_decisions"] for e in ep),
                   noise_rows=sum(e["noise_rows"] for e in ep), metrics=means)
        run_rows.append(row)
        groups[(task, mode, region)].append(row)
    group_rows = []
    for (task, mode, region), values in sorted(groups.items()):
        metrics = {}
        for name in values[0]["metrics"]:
            x = np.asarray([r["metrics"][name] for r in values])
            metrics[name] = dict(mean=float(x.mean()), min_run_mean=float(x.min()),
                                 max_run_mean=float(x.max()),
                                 run_mean_sd=float(x.std(ddof=1)) if len(x) > 1 else None)
        group_rows.append(dict(task=task, mode=mode, region=region, runs=len(values),
                               episodes=sum(r["episodes"] for r in values),
                               captured_decisions=sum(r["captured_decisions"] for r in values),
                               noise_rows=sum(r["noise_rows"] for r in values), metrics=metrics))
    return episode_rows, run_rows, group_rows


def write_csv(path, rows):
    if not rows:
        return
    flat = []
    for row in rows:
        value = {k: v for k, v in row.items() if k != "metrics"}
        value.update(row["metrics"])
        flat.append(value)
    fields = sorted(set().union(*(set(row) for row in flat)))
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat)


def plots(destination, groups, expected_runs=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    tasks = sorted({r["task"] for r in groups})
    for task in tasks:
        lookup = {(row["mode"], row["region"]): row for row in groups if row["task"] == task}
        modes = [m for m in MODE_ORDER if m not in ("full", "full_repeat") and (m, "all") in lookup]
        if not modes:
            continue
        cohort = lookup[("full", "all")]
        status = "PARTIAL" if cohort["runs"] < expected_runs else "COMPLETE TASK COHORT"
        coverage = (f"{status}: {cohort['runs']}/{expected_runs} runs; "
                    f"{cohort['episodes']} original episodes (eligible donor subsets may be smaller)")
        fig, axes = plt.subplots(3, 3, figsize=(15, 12), constrained_layout=True)
        colors = ["#426b9a" if "utility" in m else "#ad6946" for m in modes]
        for ax, (metric, title, scale) in zip(axes.flat, PANELS):
            values = [lookup[(mode, "all")]["metrics"][metric]["mean"] * scale for mode in modes]
            ax.barh(modes, values, color=colors)
            ax.invert_yaxis()
            ax.set_title(title, fontsize=10)
            ax.tick_params(axis="y", labelsize=8)
            ax.set_xlabel("Mean across run means; episodes weighted equally within run", fontsize=7)
        fig.suptitle(f"{task}: same-observation, paired-noise policy interventions\n"
                     f"{coverage}\n"
                     "Separate panel units; magnitudes indicate sensitivity, not improvement", fontsize=12)
        path = destination / f"{task}_mechanism_chain"
        fig.savefig(path.with_suffix(".png"), dpi=160)
        fig.savefig(path.with_suffix(".pdf"))
        plt.close(fig)
        paths.append(path.with_suffix(".png"))
        fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
        for ax, (metric, title, scale) in zip(axes, [PANELS[2], PANELS[5], PANELS[6]]):
            positions = np.arange(len(modes))
            for i, region in enumerate(("far", "near")):
                values = [lookup[(mode, region)]["metrics"][metric]["mean"] * scale
                          if (mode, region) in lookup else np.nan for mode in modes]
                ax.barh(positions + (i - .5) * .35, values, height=.35, label=region)
            ax.set_yticks(positions)
            ax.set_yticklabels(modes, fontsize=8)
            ax.invert_yaxis()
            ax.set_title(title, fontsize=10)
            ax.legend()
        fig.suptitle(f"{task}: geometric-region descriptions on captured full-policy states\n"
                     f"{coverage}\n"
                     "Regions contain different observations/episodes; this comparison is not a phase causal effect", fontsize=11)
        path = destination / f"{task}_geometry_regions"
        fig.savefig(path.with_suffix(".png"), dpi=160)
        fig.savefig(path.with_suffix(".pdf"))
        plt.close(fig)
        paths.append(path.with_suffix(".png"))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    destination = args.output_dir or args.root / "replay_summary"
    destination.mkdir(parents=True, exist_ok=True)
    directories = completed_replays(args.root)
    rows, audits = collect_rows(directories)
    episodes, runs, groups = aggregate(rows)
    protocol_path = args.root / "protocol.json"
    protocol = json.loads(protocol_path.read_text()) if protocol_path.exists() else {}
    planned = protocol.get("planned_replay_jobs")
    expected_runs = len(protocol.get("seeds", [])) or 3
    report = dict(updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  completed_replay_jobs=len(directories), planned_replay_jobs=planned,
                  complete=planned is not None and len(directories) == planned,
                  aggregation="Filter pre-success (swap also eligible); mean noise repeats within captured decision; mean captures within episode; mean episodes within source run; equal source-run means. Near/far are descriptive state subsets, not randomized phases.",
                  independent_episode_key="capture directory + environment_index; recapture does not create a new independent episode",
                  audits=audits, groups=groups,
                  limitations=["One trained checkpoint; fixed previously analyzed rollout seeds",
                               "Action changes are commanded deltas, not realized physical movement or better actions",
                               "Internal sensitivity demonstrates policy dependence, not correct utility labels",
                               "Near/far states and donor-eligible states differ in composition; counts must accompany comparisons",
                               "No population significance tests, no independent-noise/frame sample counting"])
    atomic_json(destination / "summary.json", report)
    write_csv(destination / "episode_metrics.csv", episodes)
    write_csv(destination / "run_metrics.csv", runs)
    figures = plots(destination, groups, expected_runs=expected_runs) if groups else []
    lines = ["# L1同状态反事实重放：内部变化到动作变化", "",
             f"更新时间：{report['updated_utc']}。已完成重放任务：{len(directories)}/{planned or '未指定'}；状态：{'全部完成' if report['complete'] else '部分结果/等待'}。", "",
             "每个对照固定原始观测、batch布局及扩散噪声。先平均同一观测的噪声重复，再在原rollout环境内平均采样决策，之后逐run内环境等权、跨run等权。成功后观测排除；utility_swap还排除没有合格donor的观测。", "",
             "以下是内部路径与动作敏感度，数值较大不代表动作更好；translation/rotation是控制命令变化，不是实现的位移/旋转。full-repeat为确定性检查。", "",
             "| 任务 | 模式 | run / episode | ΔU→FiLM RMS | ΔU→query RMS | ΔFiLM RMS | Δquery RMS | conditioning相对变化 | action归一化ΔRMS | translation ΔRMS（mm） |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in sorted((r for r in groups if r["region"] == "all"), key=lambda r: (r["task"], MODE_ORDER.index(r["mode"]))):
        metrics = row["metrics"]
        keys = ["utility_film_applied_delta_rms", "utility_query_applied_delta_rms", "film_applied_delta_rms",
                "query_delta_rms", "conditioning_relative_delta_norm", "action_normalized_delta_rms"]
        cells = [f"{metrics[k]['mean']:.5f}" for k in keys]
        cells.append(f"{metrics['translation_command_delta_m_rms']['mean'] * 1000:.5f}")
        lines.append(f"| {row['task']} | {row['mode']} | {row['runs']} / {row['episodes']} | " + " | ".join(cells) + " |")
    if not groups:
        lines += ["", "尚无通过完整审计的重放任务，不填内部效应数值。"]
    lines += ["", "## 几何区域样本覆盖", "",
              "| 任务 | 模式 | 区域 | run | episode | 采样决策 | 噪声重复行（非独立样本） |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in groups:
        if row["region"] != "all" and row["mode"] not in ("full", "full_repeat"):
            lines.append(f"| {row['task']} | {row['mode']} | {row['region']} | {row['runs']} | {row['episodes']} | {row['captured_decisions']} | {row['noise_rows']} |")
    total_repeat = sum(a["repeat_checks"] for a in audits)
    native = [c for a in audits for c in a["native_reconstruction"]]
    native_exact = sum(all(v["bitwise_equal"] for v in c["errors"].values()) for c in native)
    lines += ["", f"full-repeat逐位一致检查通过：{total_repeat}组。使用捕获generator state复原原始rollout动作：{native_exact}/{len(native)}个capture逐位一致（若跨GPU或不同核路径，误差另见JSON，不能与full-repeat混同）。", "",
              "## 图与复算数据", ""]
    lines.extend(f"- [{path.stem}]({path})（同名PDF保留）。" for path in figures)
    lines += [f"- [episode级数据]({destination}/episode_metrics.csv)",
              f"- [run级数据]({destination}/run_metrics.csv)",
              f"- [完整内部指标、区域统计和审计]({destination}/summary.json)", "",
              "本报告不将attention权重称为模态贡献，不将内部变化幅度称为任务收益。与几何进展的关联及区域闭环干预需另行对照。"]
    (destination / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(dict(completed_jobs=len(directories), episode_rows=len(episodes), groups=len(groups), report=str(destination / "REPORT.md"))))


if __name__ == "__main__":
    main()
