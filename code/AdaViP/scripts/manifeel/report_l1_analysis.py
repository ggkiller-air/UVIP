#!/usr/bin/env python3
"""Generate paired statistics and fixed-example mechanism figures from saved runs."""

import argparse
import csv
import fcntl
import io
import json
from pathlib import Path
import time

import numpy as np


MODALITIES = ["front", "side", "wrist", "left tactile", "right tactile", "state", "language"]
UTILITY_NAMES = MODALITIES + ["all vision", "all tactile"]


def plot_trace(job):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(job["output"])
    destination = directory / "mechanism_env0.png"
    if destination.exists():
        return
    with np.load(directory / "analysis_trace.npz") as data:
        utility = data["utility_raw"][:, 0]
        films = data["film_applied"][:, 0]
        residual = data["residual_norm"][:, 0]
        token_norm = data["token_norm"][:, 0]
        attention = data["attention"][:, 0]
    with np.load(directory / "rollouts.npz") as data:
        success = int(data["first_success_step"][0])
        actions = data["actions"][0]
    x = np.arange(len(utility)) * 8
    valid = x < success if success > 0 else np.ones(len(x), dtype=bool)
    # Fixed environment0, pre-success only; never select a visually favorable episode.
    x = x[valid]
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), constrained_layout=True)
    axes[0].plot(x, utility[valid])
    axes[0].legend(UTILITY_NAMES, ncol=3, fontsize=8, loc="upper left")
    axes[0].set_ylabel("Predicted utility / training RMS")
    axes[0].axhline(0, color="black", linewidth=.5)
    axes[1].plot(x, (residual / np.maximum(token_norm, 1e-8))[valid])
    axes[1].legend(MODALITIES[:5], ncol=3, fontsize=8)
    axes[1].set_ylabel("FiLM residual / token norm")
    axes[2].plot(np.arange(len(actions)), np.linalg.norm(actions[:, :3], axis=-1))
    axes[2].set_ylabel("Translation command norm")
    axes[2].set_xlim(0, max(float(x[-1]), 1))
    # Keep heads separate, not averaged into a contribution score.
    heatmap = attention[valid].transpose(1, 2, 0).reshape(28, len(x))
    plotted = axes[3].imshow(heatmap, aspect="auto", origin="upper", vmin=0, vmax=1,
                           extent=(0, max(float(x[-1]), 1), 27.5, -.5), cmap="viridis")
    axes[3].set_yticks(np.arange(28))
    axes[3].set_yticklabels([f"H{h + 1} {m}" for h in range(4) for m in MODALITIES], fontsize=6)
    fig.colorbar(plotted, ax=axes[3], label="Attention probability")
    for ax in axes:
        ax.set_xlabel("Control step (decision0 before first action)")
    fig.suptitle(f"{job['task']} | {job['mode']} | seed {job['seed']} | env0 (fixed)\n"
                 f"First success: {success if success > 0 else 'not reached'}; observational traces, not causal attribution")
    fig.savefig(destination, dpi=150)
    fig.savefig(directory / "mechanism_env0.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(5, 2, figsize=(12, 12), constrained_layout=True)
    selected = films[valid]
    limit = max(float(np.quantile(np.abs(selected), .99)), 1e-8)
    for modality in range(5):
        for component in range(2):
            values = selected[:, modality, component * 256:(component + 1) * 256].T
            ax = axes[modality, component]
            im = ax.imshow(values, aspect="auto", cmap="coolwarm", vmin=-limit, vmax=limit,
                           extent=(0, max(float(x[-1]), 1), 256, 0))
            ax.set_title(f"{MODALITIES[modality]}: {'delta gamma' if component == 0 else 'beta'}")
            ax.set_ylabel("Channel")
            ax.set_xlabel("Control step")
    fig.colorbar(im, ax=axes.ravel().tolist(), label="Applied FiLM parameter (shared 99% scale)")
    fig.suptitle(f"{job['task']} | {job['mode']} | seed {job['seed']} | fixed env0, pre-success")
    fig.savefig(directory / "film_channels_env0.png", dpi=150)
    plt.close(fig)


def conditional_pair_stats(base, changed):
    """Paired environment bootstrap, stratified within the fixed seed batches."""
    differences = np.asarray(changed, dtype=float) - np.asarray(base, dtype=float)
    rng = np.random.default_rng(20261109)
    samples = []
    for values in differences:
        indices = rng.integers(0, len(values), size=(5000, len(values)))
        samples.append(values[indices].mean(axis=1))
    bootstrap = np.stack(samples).mean(axis=0) * 100
    interval = np.quantile(bootstrap, [.025, .975])
    return dict(delta_pp=float(differences.mean() * 100),
                gained=int((differences > 0).sum()), lost=int((differences < 0).sum()),
                conditional_bootstrap95_pp=interval.tolist(), episodes=int(differences.size))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    out = args.root
    lock = (out / "report.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    cfg = json.loads((out / "protocol.json").read_text())
    jobs = json.loads((out / "jobs.json").read_text())
    status = json.loads((out / "status.json").read_text())
    lookup = {j["id"]: j for j in jobs}
    rows = []
    for job in jobs:
        if job["state"] == "completed":
            row = {k: job[k] for k in ("id", "task", "mode", "seed", "calibration")}
            row.update({k: job["result"][k] for k in ("successes", "episodes", "source")})
            rows.append(row)
            if not job["calibration"] and job["mode"] == "full":
                plot_trace(job)
    if rows:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        (out / "summary.csv").write_text(buf.getvalue())
    aggregates, pairs = {}, []
    for mode in cfg["modes"]:
        aggregates[mode] = {}
        for task in cfg["tasks"]:
            selected = [lookup[f"{task}_{seed}_{mode}"] for seed in cfg["evaluation_seeds"]]
            done = [j for j in selected if j["state"] == "completed"]
            aggregates[mode][task] = dict(successes=sum(j["result"]["successes"] for j in done),
                                          episodes=sum(j["result"]["episodes"] for j in done),
                                          complete=len(done) == len(selected))
            baseline = [lookup[f"{task}_{seed}_full"] for seed in cfg["evaluation_seeds"]]
            if mode != "full" and all(j["state"] == "completed" for j in selected + baseline):
                stats = conditional_pair_stats([j["result"]["outcomes"] for j in baseline],
                                               [j["result"]["outcomes"] for j in selected])
                pairs.append(dict(task=task, mode=mode, **stats))
    (out / "paired_statistics.json").write_text(json.dumps(pairs, indent=2) + "\n")
    lines = [f"更新时间：{status['updated_utc']}。状态：**{status['state']}**；已完成 **{status['completed_jobs']}/{status['total_jobs']}组，{status['completed_rollouts']}/{status['total_rollouts']}条**（含独立校准）。", "",
             "| 模式 | nut_bolt_assembly | peg_reorientation | peg_insertion | 三任务Avg |",
             "| --- | --- | --- | --- | --- |"]
    for mode in cfg["modes"]:
        cells, complete = [], True
        for task in cfg["tasks"]:
            data = aggregates[mode][task]
            complete &= data["complete"]
            cells.append(f"{data['successes']}/{data['episodes']}" + ("（完成）" if data["complete"] else "（进行中，目标30）")
                         if data["episodes"] else "—")
        avg = f"{sum(aggregates[mode][t]['successes'] for t in cfg['tasks']) / 90 * 100:.2f}%" if complete else "—"
        lines.append(f"| {mode} | " + " | ".join(cells) + f" | {avg} |")
    lines += ["", "完整三批完成后才计算每任务配对差及条件bootstrap区间；部分结果不填最终Avg。校准批次不计入该表。"]
    if pairs:
        lines += ["", "| 任务 | 干预 vs full | ΔSR（pp） | 新增 / 丢失成功 | 条件95%区间（pp） |",
                  "| --- | --- | --- | --- | --- |"]
        for pair in pairs:
            lo, hi = pair["conditional_bootstrap95_pp"]
            lines.append(f"| {pair['task']} | {pair['mode']} | {pair['delta_pp']:+.2f} | {pair['gained']} / {pair['lost']} | [{lo:+.2f}, {hi:+.2f}] |")
        lines += ["", "区间按固定seed批次内的配对环境重采样；仅一个训练seed，未校正多个探索比较，不用于宣称训练消融显著性。"]
    active = status["active"]
    if active:
        lines += ["", "当前运行："]
        lines.extend(f"- GPU{j['gpu']}：`{j['id']}`，PID {j['pid']}，已记录 {j.get('steps') or 0}/500步。" for j in active)
    if status["failed"]:
        lines += ["", "失败或被依赖阻断（不计作策略失败）：" + ", ".join(status["failed"])]
    figures = [j for j in jobs if not j["calibration"] and j["mode"] == "full" and j["state"] == "completed"]
    if figures:
        lines += ["", "已生成的代表轨迹（固定env0，非择优；PNG/PDF）："]
        for job in figures:
            path = Path(job["output"])
            lines.append(f"- {job['task']} / {job['seed']}：[utility、调制和attention曲线]({path}/mechanism_env0.png) · [FiLM通道热图]({path}/film_channels_env0.png)。")
    # Strength curve is emitted only after all four alpha settings are complete.
    strength_modes = ["film_off", "film_scale025", "film_scale050", "full"]
    if all(aggregates[m][t]["complete"] for m in strength_modes for t in cfg["tasks"]):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
        for task in cfg["tasks"]:
            rates = [aggregates[m][task]["successes"] / 30 * 100 for m in strength_modes]
            ax.plot([0, .25, .5, 1], rates, marker="o", label=task)
        ax.set(xlabel="FiLM strength alpha", ylabel="Success rate (%)", ylim=(0, 100),
               title="E400 inference intervention; 30 paired episodes/task")
        ax.legend()
        fig.savefig(out / "film_strength.png", dpi=180)
        fig.savefig(out / "film_strength.pdf")
        plt.close(fig)
        lines += ["", f"[调制强度—成功率曲线]({out}/film_strength.png)。"]
    lines += ["", f"[逐批CSV]({out}/summary.csv) · [配对统计]({out}/paired_statistics.json) · [实时状态]({out}/status.json) · [绘图日志]({out}/report.log)。"]
    text = "\n".join(lines) + "\n"
    (out / "REPORT.md").write_text("# ManiFeel L1+UViP分析实时结果\n\n" + text)
    root = (Path(__file__).resolve().parents[4] / "docs/archive/reports/analysis.md")
    before, tail = root.read_text().split("<!-- L1_ANALYSIS_LIVE_START -->", 1)
    _, after = tail.split("<!-- L1_ANALYSIS_LIVE_END -->", 1)
    temporary = root.with_suffix(".md.tmp")
    temporary.write_text(before + "<!-- L1_ANALYSIS_LIVE_START -->\n" + text + "<!-- L1_ANALYSIS_LIVE_END -->" + after)
    temporary.replace(root)


if __name__ == "__main__":
    main()
