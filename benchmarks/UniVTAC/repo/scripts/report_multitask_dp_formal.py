"""Summarize the seed-paired, eight-task EMA rollout comparison."""

import json
import math
import random
from pathlib import Path

from eval_hypernet_suite import ROOT, timestamp
from eval_multitask_dp_available_gpus import TASKS

EPOCHS = (300, 400, 600)


def episodes(record):
    found = {}
    for run in record['runs']:
        for directory in run.get('result_directories', []):
            path = ROOT / directory / 'metadata.json'
            if path.is_file():
                for seed, data in json.loads(path.read_text()).items():
                    if data.get('result') in ('success', 'failed'):
                        found[int(seed)] = int(data['result'] == 'success')
    return found


def common_episodes(report):
    by_key = {(r['epoch'], r['task']): episodes(r) for r in report['results']}
    paired = {}
    for task in TASKS:
        seeds = sorted(set.intersection(*(set(by_key[epoch, task]) for epoch in EPOCHS)))
        paired[task] = {seed: {epoch: by_key[epoch, task][seed] for epoch in EPOCHS}
                        for seed in seeds[:report['episodes_per_task']]}
    return paired, by_key


def exact_mcnemar(success_only_a, success_only_b):
    discordant = success_only_a + success_only_b
    if not discordant:
        return 1.0
    return min(1.0, 2 * sum(math.comb(discordant, k) for k in
                           range(min(success_only_a, success_only_b) + 1)) / 2**discordant)


def comparison(paired, reference, first=400):
    flips = {}
    for task, seeds in paired.items():
        a_only = sum(pair[first] and not pair[reference] for pair in seeds.values())
        b_only = sum(pair[reference] and not pair[first] for pair in seeds.values())
        flips[task] = dict(first_only=a_only, second_only=b_only,
                           difference=(a_only - b_only) / len(seeds) if seeds else None)
    a = sum(x['first_only'] for x in flips.values())
    b = sum(x['second_only'] for x in flips.values())
    total = sum(len(seeds) for seeds in paired.values())
    result = dict(per_task=flips, first_epoch=first, second_epoch=reference,
                  first_only=a, second_only=b,
                  paired_n=total, macro_difference=(a-b)/total if total else None,
                  mcnemar_two_sided_p=exact_mcnemar(a, b))
    if all(len(seeds) == 30 for seeds in paired.values()):
        rng = random.Random(20261021 + first * 1000 + reference)
        draws = []
        differences = [[pair[first] - pair[reference] for pair in paired[task].values()]
                       for task in TASKS]
        for _ in range(10000):
            draws.append(sum(sum(values[rng.randrange(30)] for _ in range(30)) / 30
                             for values in differences) / len(TASKS))
        draws.sort()
        result['bootstrap_95_percent_ci'] = [draws[249], draws[9750]]
    return result


def save_report(output, report):
    paired, by_key = common_episodes(report)
    report['updated_at'] = timestamp()
    report['completed_valid_rollouts'] = sum(len(values) for values in by_key.values())
    report['paired_seed_count_by_task'] = {task: len(seeds) for task, seeds in paired.items()}
    full = all(len(seeds) == report['episodes_per_task'] for seeds in paired.values())
    analysis = {}
    if full:
        for epoch in EPOCHS:
            per_task = {task: sum(pair[epoch] for pair in paired[task].values())
                        for task in TASKS}
            analysis[str(epoch)] = dict(successes_by_task=per_task,
                                        macro_sr=sum(per_task.values()) / (len(TASKS) * 30))
        analysis['e400_vs_e300'] = comparison(paired, 300)
        analysis['e400_vs_e600'] = comparison(paired, 600)
        analysis['e300_vs_e600'] = comparison(paired, 600, first=300)
        best = max(EPOCHS, key=lambda epoch: (analysis[str(epoch)]['macro_sr'], epoch == 400))
        analysis['recommended_teacher'] = f'E{best}'
        analysis['e400_supported_over_both'] = all(
            analysis[f'e400_vs_e{other}']['bootstrap_95_percent_ci'][0] > 0
            for other in (300, 600))
    report['analysis'] = analysis
    temp = output / 'summary.json.tmp'
    temp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    temp.replace(output / 'summary.json')

    lines = ['# Formal full-input EMA rollout: E300 / E400 / E600', '',
             f"- Status: **{report['status']}**; last update: {report['updated_at']}.",
             f"- Valid rollouts recorded: **{report['completed_valid_rollouts']}/720** target; "
             'final analysis uses exactly 30 common environment seeds per task.',
             '- EMA, all sensors, 100 DDPM steps, `demo` task configuration, existing step limit and success check.',
             '- Environment seeds begin at 2000000; diffusion generator seed = 1000000 + environment seed. '
             'Both are identical across checkpoints for each paired episode.',
             '', '| Task | Paired seeds | E300 SR | E400 SR | E600 SR | E400−E300 | E400−E600 | E300−E600 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for task in TASKS:
        values = paired[task]
        n = len(values)
        rates = [f"{sum(p[epoch] for p in values.values())}/{n} "
                 f"({sum(p[epoch] for p in values.values())/n:.1%})" if n else '—'
                 for epoch in EPOCHS]
        differences = [f"{sum(p[first]-p[other] for p in values.values())/n:+.1%}" if n else '—'
                       for first, other in ((400, 300), (400, 600), (300, 600))]
        lines.append(f"| {task} | {n}/30 | {' | '.join(rates + differences)} |")
    if not full:
        lines += ['', 'Cells above show paired episodes completed so far; final SR is published after all eight tasks reach 30 pairs.']
    if full:
        lines += ['', '## Final analysis', '']
        lines.append('| Checkpoint | Macro SR | Successes |')
        lines.append('| --- | ---: | ---: |')
        for epoch in EPOCHS:
            data = analysis[str(epoch)]
            lines.append(f"| E{epoch} | {data['macro_sr']:.1%} | {sum(data['successes_by_task'].values())}/240 |")
        lines += ['', '| Paired comparison | Δ macro SR | First-only / second-only successes | '
                  'Exact McNemar p | 95% paired bootstrap CI |',
                  '| --- | ---: | ---: | ---: | ---: |']
        for first, other in ((400, 300), (400, 600), (300, 600)):
            data = analysis[f'e{first}_vs_e{other}']
            lo, hi = data['bootstrap_95_percent_ci']
            lines.append(f"| E{first}−E{other} | {data['macro_difference']:+.1%} | "
                         f"{data['first_only']} / {data['second_only']} | "
                         f"{data['mcnemar_two_sided_p']:.4f} | [{lo:+.1%}, {hi:+.1%}] |")
        if analysis['e400_supported_over_both']:
            lines.append('\nE400 is supported as better than both alternatives by the two paired 95% bootstrap intervals.')
        else:
            lines.append('\nThese 30 paired episodes per task do not establish that E400 exceeds both alternatives '
                         'at the 95% interval criterion.')
        lines.append(f"\n**Unified Teacher: {analysis['recommended_teacher']}** "
                     '(highest observed Macro SR; E400 wins an exact tie).')
    lines += ['', 'Per-seed outcomes, run directories, checkpoint hashes and errors: `summary.json`.', '']
    temp = output / 'results.md.tmp'
    temp.write_text('\n'.join(lines))
    temp.replace(output / 'results.md')
