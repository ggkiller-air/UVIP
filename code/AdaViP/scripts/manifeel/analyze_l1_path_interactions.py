#!/usr/bin/env python3
"""Describe signed utility-path action changes and nonadditivity, without inference.

This is a fixed-policy response analysis. Alignment, cancellation and residuals
must not be interpreted as outcome synergy, correctness or training benefits.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import fcntl
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.manifeel.summarize_l1_counterfactual import completed_replays


def truth(value):
    return str(value).strip().lower() in ("true", "1")


def response_metrics(delta_f, delta_q, delta_both, norm_floor=1e-6):
    """Compute per-example vector relations, rejecting undefined cosines.

Norm threshold and denominator floor use RMS rather than L2 so they do not
depend on the number of executed steps or valid action dimensions.
"""
    if norm_floor <= 0:
        raise ValueError("norm_floor must be positive")
    f, q, b = [np.asarray(x, dtype=np.float64).reshape(len(x), -1)
               for x in (delta_f, delta_q, delta_both)]
    if f.shape != q.shape or f.shape != b.shape or f.shape[1] == 0:
        raise ValueError("Response vectors need equal nonempty shapes")
    if not all(np.isfinite(x).all() for x in (f, q, b)):
        raise ValueError("Nonfinite response vectors")
    rms = lambda x: np.sqrt(np.square(x).mean(axis=-1))
    nf, nq, nb, nsum = rms(f), rms(q), rms(b), rms(f + q)
    residual = rms(b - f - q)
    denominator = np.maximum(nf + nq, norm_floor)
    eligible = (nf > norm_floor) & (nq > norm_floor)
    cosine = np.full(len(f), np.nan)
    cosine[eligible] = np.clip((f[eligible] * q[eligible]).mean(-1) /
                               (nf[eligible] * nq[eligible]), -1., 1.)
    cancellation = np.full(len(f), np.nan)
    nonzero = nf + nq > norm_floor
    cancellation[nonzero] = 1 - nsum[nonzero] / (nf[nonzero] + nq[nonzero])
    return dict(path_f_rms=nf, path_q_rms=nq, both_paths_rms=nb,
                linear_sum_rms=nsum, path_cosine=cosine,
                cosine_eligible=eligible.astype(float),
                linear_sum_attenuation=cancellation,
                interaction_residual_rms=residual,
                interaction_relative_to_path_sum=residual / denominator,
                joint_response_to_path_sum=nb / denominator)


def extract_deltas(data, field, action_dim=None):
    """Subtract the same full reference, truncating executed action dimensions."""
    values = [data[f"{mode}__{field}"] for mode in
              ("full", "utility_film_mean", "utility_query_mean", "utility_mean")]
    if action_dim is not None:
        if action_dim not in (6, 7):
            raise ValueError("Unsupported task action dimension")
        values = [x[..., :action_dim] for x in values]
    base, f, q, both = values
    return f - base, q - base, both - base


def collect(directories, norm_floor):
    rows, sources = [], []
    seen = set()
    for directory in directories:
        complete = json.loads((directory / "COMPLETE.json").read_text())
        protocol = json.loads((directory / "protocol.json").read_text())
        if complete.get("state") != "complete" or not complete.get("all_repeat_checks_passed"):
            raise ValueError(f"Replay controls not passed: {directory}")
        geometry = {}
        with (directory / "per_observation_metrics.csv").open() as stream:
            for row in csv.DictReader(stream):
                key = (row["capture"], int(row["environment_index"]))
                info = dict(near=truth(row["near"]), pre_success=truth(row["pre_success"]),
                            distance_m=float(row["distance_m"]))
                if key in geometry and geometry[key] != info:
                    raise ValueError("Geometry changed between same-state replay modes")
                geometry[key] = info
        for audit_path in sorted(directory.glob("capture*/audit.json")):
            audit = json.loads(audit_path.read_text())
            source = audit["source"]
            original_run = str(Path(source).parent.resolve())
            environments = audit["environment_indices"]
            for path in sorted(audit_path.parent.glob("noise*.npz")):
                noise_seed = int(path.stem[len("noise"):])
                with np.load(path) as data:
                    # Unaltered matched control must remain exact in cached arrays.
                    for field in ("action_normalized", "conditioning"):
                        if not np.array_equal(data[f"full__{field}"], data[f"full_repeat__{field}"]):
                            raise ValueError("Saved full-repeat control mismatch")
                    action = response_metrics(*extract_deltas(data, "action_normalized", protocol["action_dim"]),
                                              norm_floor=norm_floor)
                    conditioning = response_metrics(*extract_deltas(data, "conditioning"), norm_floor=norm_floor)
                for index, environment in enumerate(environments):
                    info = geometry[(source, environment)]
                    if not info["pre_success"]:
                        continue
                    identity = (source, environment, noise_seed)
                    if identity in seen:
                        raise ValueError(f"Duplicate replay observation: {identity}")
                    seen.add(identity)
                    metrics = {}
                    for prefix, values in (("action", action), ("conditioning", conditioning)):
                        for name, array in values.items():
                            value = float(array[index])
                            metrics[f"{prefix}_{name}"] = value if np.isfinite(value) else None
                    rows.append(dict(task=protocol["task_id"], source_run=original_run,
                                     environment=int(environment), decision=int(audit["decision"]),
                                     control_step=int(audit["control_step"]), noise_seed=noise_seed,
                                     near=info["near"], distance_m=info["distance_m"], metrics=metrics))
        sources.append(str(directory))
    return rows, sources


def nullable_mean(values):
    retained = [x for x in values if x is not None]
    return float(np.mean(retained)) if retained else None


def reduce_records(records):
    """Average defined metrics only, retaining per-metric support counts."""
    names = records[0]["metrics"]
    metrics = {name: nullable_mean([row["metrics"][name] for row in records]) for name in names}
    support = {name: sum(row["metrics"][name] is not None for row in records) for name in names}
    return metrics, support


def aggregate(rows):
    """Noise -> captured decision -> episode -> equal run means, by region."""
    decisions = defaultdict(list)
    for row in rows:
        for region in ("all", "near" if row["near"] else "far"):
            decisions[(row["task"], region, row["source_run"], row["environment"], row["decision"])].append(row)
    episodes = defaultdict(list)
    for key, values in decisions.items():
        metrics, support = reduce_records(values)
        episodes[key[:-1]].append(dict(metrics=metrics, support=support, noise_rows=len(values)))
    episode_rows, by_run = [], defaultdict(list)
    for key, values in sorted(episodes.items()):
        task, region, source, env = key
        metrics, support = reduce_records(values)
        row = dict(task=task, region=region, source_run=source, environment=env,
                   captured_decisions=len(values), noise_rows=sum(v["noise_rows"] for v in values),
                   metrics=metrics, valid_decisions_by_metric=support)
        episode_rows.append(row)
        by_run[(task, region, source)].append(row)
    run_rows, by_group = [], defaultdict(list)
    for key, values in sorted(by_run.items()):
        task, region, source = key
        metrics, support = reduce_records(values)
        row = dict(task=task, region=region, source_run=source, episodes=len(values),
                   captured_decisions=sum(v["captured_decisions"] for v in values),
                   noise_rows=sum(v["noise_rows"] for v in values), metrics=metrics,
                   valid_episodes_by_metric=support)
        run_rows.append(row)
        by_group[(task, region)].append(row)
    groups = []
    for (task, region), values in sorted(by_group.items()):
        metrics, support = reduce_records(values)
        ranges = {}
        for name in metrics:
            x = [v["metrics"][name] for v in values if v["metrics"][name] is not None]
            ranges[name] = dict(min=min(x) if x else None, max=max(x) if x else None,
                                sd=float(np.std(x, ddof=1)) if len(x) > 1 else None)
        groups.append(dict(task=task, region=region, runs=len(values), episodes=sum(v["episodes"] for v in values),
                           captured_decisions=sum(v["captured_decisions"] for v in values),
                           noise_rows=sum(v["noise_rows"] for v in values), metrics=metrics,
                           valid_runs_by_metric=support, run_ranges=ranges,
                           cosine_valid_episodes={prefix: sum(v["valid_episodes_by_metric"][f"{prefix}_path_cosine"] for v in values)
                                                  for prefix in ("action", "conditioning")}))
    return episode_rows, run_rows, groups


def write_csv(path, rows):
    if not rows:
        return
    flattened = []
    for row in rows:
        flat = {k: v for k, v in row.items() if k != "metrics" and not isinstance(v, dict)}
        flat.update(row["metrics"])
        flattened.append(flat)
    with path.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(set(r) for r in flattened))))
        writer.writeheader()
        writer.writerows(flattened)


def plots(destination, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    paths = []
    for task in sorted({row["task"] for row in groups}):
        lookup = {row["region"]: row for row in groups if row["task"] == task}
        regions = [r for r in ("all", "far", "near") if r in lookup]
        fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
        for row_index, prefix in enumerate(("action", "conditioning")):
            for column, (name, title) in enumerate((
                    ("path_cosine", "Signed path alignment (cosine)"),
                    ("interaction_residual_rms", "Nonadditivity residual RMS"),
                    ("interaction_relative_to_path_sum", "Residual / (path F RMS + path Q RMS)"))):
                ax = axes[row_index, column]
                values = [lookup[r]["metrics"][f"{prefix}_{name}"] for r in regions]
                ax.bar(regions, [v if v is not None else np.nan for v in values], color="#466e94")
                if name == "path_cosine":
                    ax.set_ylim(-1, 1)
                    ax.axhline(0, color="black", linewidth=.7)
                ax.set_title(f"{prefix}: {title}", fontsize=9)
                ax.set_xlabel("Pre-success geometric region; equal run means", fontsize=8)
                for index, region in enumerate(regions):
                    value = values[index]
                    if value is not None:
                        ax.annotate(f"{value:.3g}", (index, value), xytext=(0, 4 if value >= 0 else -12),
                                    textcoords="offset points", ha="center", fontsize=8)
        fig.suptitle(f"{task}: signed responses of utility-to-FiLM and utility-to-query paths\n"
                     "Fixed-policy mean interventions; nonadditivity does not imply outcome synergy", fontsize=11)
        stem = destination / f"{task}_path_interactions"
        fig.savefig(stem.with_suffix(".png"), dpi=160)
        fig.savefig(stem.with_suffix(".pdf"))
        plt.close(fig)
        paths.append(stem.with_suffix(".png"))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--norm-floor", type=float, default=1e-6)
    args = parser.parse_args()
    destination = args.root / "path_interactions"
    destination.mkdir(exist_ok=True)
    lock = (destination / "report.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    directories = completed_replays(args.root)
    rows, sources = collect(directories, args.norm_floor)
    episode_rows, run_rows, groups = aggregate(rows)
    report = dict(updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  completed_replays=len(sources), sources=sources, pre_success_observation_noise_rows=len(rows),
                  norm_floor_rms=args.norm_floor,
                  definitions=dict(delta_f="action(utility_film_mean)-action(full)",
                                   delta_q="action(utility_query_mean)-action(full)",
                                   delta_both="action(utility_mean)-action(full)",
                                   residual="delta_both-delta_f-delta_q",
                                   action="checkpoint-normalized executed action chunk, only valid task6/7 dimensions; response sizes measured as RMS",
                                   cosine="defined only when both individual path response RMS exceed norm_floor",
                                   relative="residual RMS / max(path F RMS + path Q RMS, norm_floor)",
                                   linear_attenuation="1-RMS(delta_f+delta_q)/(RMS(delta_f)+RMS(delta_q)), only when denominator exceeds floor"),
                  aggregation="Noise mean -> decision mean -> episode mean -> equal run mean; undefined cosine values excluded with support counts",
                  limitations="Descriptive same-state responses of a fixed trained policy; not outcome synergy, correctness, or a causal contribution decomposition; near/far are geometry, not contact",
                  groups=groups, runs=run_rows, episodes=episode_rows)
    temporary = destination / "summary.json.tmp"
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(destination / "summary.json")
    write_csv(destination / "per_observation.csv", rows)
    write_csv(destination / "per_episode.csv", episode_rows)
    write_csv(destination / "per_run.csv", run_rows)
    figures = plots(destination, groups) if groups else []
    lines = ["# Utility两条路径的同状态响应关系", "",
             f"更新时间：{report['updated_utc']}；已纳入{len(sources)}个完成的replay。", "",
             "ΔF=仅固定utility→FiLM后的动作−full；ΔQ=仅固定utility→query后的动作−full；ΔBoth=同时固定两路径后的动作−full。使用已执行action chunk的归一化有效6/7维。", "",
             f"Cosine仅在两条路径的响应RMS均>{args.norm_floor:g}时定义；不把近零向量记作零相关。非加性残差为ΔBoth−ΔF−ΔQ；相对量分母为max(RMSΔF+RMSΔQ,{args.norm_floor:g})。", "",
             "所有数据限定首次成功前。先平均同状态不同noise，再按捕获时刻、原episode及run逐层等权。near/far是几何区域，不是接触阶段。", "",
             "| 任务 | 区域 | runs / episodes | 动作路径cosine | cosine有效episodes | 动作残差RMS | 相对残差 | 线性和衰减 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    fmt = lambda value: "—" if value is None else f"{value:.4f}"
    for row in groups:
        m = row["metrics"]
        lines.append(f"| {row['task']} | {row['region']} | {row['runs']} / {row['episodes']} | "
                     f"{fmt(m['action_path_cosine'])} | {row['cosine_valid_episodes']['action']} | "
                     f"{fmt(m['action_interaction_residual_rms'])} | {fmt(m['action_interaction_relative_to_path_sum'])} | "
                     f"{fmt(m['action_linear_sum_attenuation'])} |")
    if not groups:
        lines += ["", "等待完整replay产物；不使用尚未完成的样本填表。"]
    lines += ["", "正cosine表示两条单独干预的动作变化较同向，负值表示较反向；残差表示同时干预与两个单独变化向量之和不一致。它们都不等于正确性，也不证明收益协同。相对残差在单路径变化很小时可能放大，应结合绝对残差和支持数阅读。"]
    if figures:
        lines += ["", "图表："]
        lines += [f"- [{path.stem}]({path})" for path in figures]
    lines += ["", f"[结构化结果]({destination}/summary.json) · [逐episode]({destination}/per_episode.csv) · [逐run]({destination}/per_run.csv)。"]
    (destination / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(f"Path interaction report: {len(sources)} replays, {len(rows)} observation/noise rows", flush=True)


if __name__ == "__main__":
    main()
