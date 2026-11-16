"""Compare raw signed E100 labels with episode-paired uncertainty and K32 diagnostics."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from adavip.manifeel.utility_label_store import atomic_json, file_hash
from scripts.manifeel.generate_usb_utility_labels import fingerprint, read_shard


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1]) if min(a.std(), b.std()) > 0 else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment
    contract = fingerprint(json.loads((root/'contract.json').read_text()))
    rates = ('00', '05', '10', '20')
    results = {}
    index = np.load(root/'drop00/window_index.npy')
    for rate in rates:
        directory = root/f'drop{rate}'
        marker = json.loads((directory/'COMPLETE.json').read_text())
        assert marker['contract'] == contract and marker['windows'] == len(index)
        for name, digest in marker['files'].items():
            assert file_hash(directory/name) == digest
        np.testing.assert_array_equal(np.load(directory/'window_index.npy'), index)
        results[rate] = {key: np.load(directory/f'{key}.npy') for key in
                         ('utility', 'weighted_losses', 'utility_variance', 'k32_utility')}
    # Verify shared draws and also estimate variance of cross-teacher differences,
    # including their common-random-number covariance rather than summing variances.
    pairs = list(itertools.combinations(rates, 2))
    difference_variance = {pair: [] for pair in pairs}
    from adavip.manifeel.usb_utility_labels import aggregate
    for start in range(0, len(index), 32):
        stop = min(start+32, len(index))
        shards = {rate: read_shard(root/f'drop{rate}/shards/{start:06d}_{stop:06d}.npz',
                                  contract, index[start:stop]) for rate in rates}
        for pair in pairs:
            a, b = (shards[r] for r in pair)
            np.testing.assert_array_equal(a['noise'], b['noise'])
            np.testing.assert_array_equal(a['timesteps'], b['timesteps'])
            difference = b['losses'].astype(np.float64)-a['losses'].astype(np.float64)
            # A common offset makes these pseudo-losses nonnegative without
            # altering any condition-minus-full delta or its variance.
            difference -= difference.min(axis=-1, keepdims=True)
            difference_variance[pair].append(aggregate(difference, a['timesteps'])['utility_variance'])
    difference_variance = {pair: np.concatenate(parts) for pair, parts in difference_variance.items()}
    distributions, comparisons = [], []
    for split, split_name in enumerate(('train', 'heldout')):
        selected = index['split'] == split
        episodes = index['episode_index'][selected]
        unique = np.unique(episodes)
        for dimension, name in enumerate(('vision', 'tactile')):
            for rate in rates:
                r = results[rate]
                u = r['utility'][selected, dimension]
                halves = r['k32_utility'][selected, :, dimension]
                distributions.append({'split': split_name, 'modality': name, 'dropout': int(rate),
                    'windows': len(u), 'episodes': len(unique), 'mean': float(u.mean()),
                    'median': float(np.median(u)), 'std': float(u.std()),
                    'p05': float(np.quantile(u, .05)), 'p95': float(np.quantile(u, .95)),
                    'negative_fraction': float((u < 0).mean()),
                    'full_loss': float(r['weighted_losses'][selected, 0].mean()),
                    'masked_loss': float(r['weighted_losses'][selected, dimension+1].mean()),
                    'mc_standard_error_rms': float(np.sqrt(r['utility_variance'][selected, dimension].mean())),
                    'k32_correlation': corr(halves[:, 0], halves[:, 1]),
                    'k32_rmse': float(np.sqrt(((halves[:, 0]-halves[:, 1])**2).mean())),
                    'k32_sign_flip_fraction': float((halves.prod(1) < 0).mean())})
            for pair in pairs:
                a, b = [results[rate]['utility'][selected, dimension] for rate in pair]
                delta = b-a
                episode_means = np.asarray([delta[episodes == episode].mean() for episode in unique])
                ci = [None, None]
                if len(unique) > 1:
                    rng = np.random.default_rng(20261115)
                    resampled = episode_means[rng.integers(len(unique), size=(5000, len(unique)))].mean(1)
                    ci = np.quantile(resampled, [.025, .975]).tolist()
                comparisons.append({'split': split_name, 'modality': name,
                    'left_dropout': int(pair[0]), 'right_dropout': int(pair[1]),
                    'mean_delta_right_minus_left': float(delta.mean()),
                    'episode_equal_mean_delta': float(episode_means.mean()),
                    'episode_bootstrap_low': ci[0], 'episode_bootstrap_high': ci[1],
                    'mae': float(np.abs(delta).mean()), 'rmse': float(np.sqrt((delta**2).mean())),
                    'pearson': corr(a, b), 'spearman': float(spearmanr(a, b).statistic) if min(a.std(), b.std()) > 0 else None,
                    'sign_flip_fraction': float((a*b < 0).mean()),
                    'paired_mc_standard_error_rms': float(np.sqrt(difference_variance[pair][selected, dimension].mean()))})
    output = root/'comparison'
    output.mkdir(exist_ok=True)
    for name, rows in (('distributions', distributions), ('pairwise', comparisons)):
        with (output/f'{name}.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    caveat = ('Utility is fixed-teacher feature-mask sensitivity, not success probability. '
              'Lower utility may reflect compensation or weaker modality use. '
              '0% masking is out of the training distribution. Train/heldout are separate; '
              'the inherited official normalizer used the whole store. Only one heldout episode; '
              'bootstrap intervals describe49training episodes, not training-seed uncertainty.')
    atomic_json(output/'report.json', {'contract': contract, 'distributions': distributions,
                'pairwise': comparisons, 'interpretation': caveat})
    lines = ['# USB paper-input E100 paired utility', '', caveat, '',
             '| Split | Dropout | Modality | Full loss | Masked loss | Mean utility | MC SE RMS | K32 correlation |',
             '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in distributions:
        lines.append('| {split} | {dropout}% | {modality} | {full_loss:.6g} | {masked_loss:.6g} | {mean:.6g} | {mc_standard_error_rms:.6g} | {k32_correlation} |'.format(**r))
    (output/'report.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for split in range(2):
        for d, name in enumerate(('Vision', 'Tactile')):
            ax = axes[split, d]
            ax.boxplot([results[r]['utility'][index['split'] == split, d] for r in rates],
                       labels=['0%', '5%', '10%', '20%'], showfliers=False)
            ax.axhline(0, color='gray', lw=.8)
            ax.set_title(f'{name}: {"train" if split == 0 else "heldout"}')
            ax.set_ylabel('Signed utility (noise MSE difference)')
    fig.tight_layout()
    fig.savefig(output/'utility_distributions.png', dpi=180)
    fig.savefig(output/'utility_distributions.pdf')
    atomic_json(output/'COMPLETE.json', {'contract': contract, 'rates': list(rates),
                'raw_draw_pairing_verified': True, 'files': sorted(p.name for p in output.iterdir())})


if __name__ == '__main__':
    main()
