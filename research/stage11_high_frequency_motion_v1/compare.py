from research._paths import resolve as _ccv2_path
"""Compare six completed saved validation results; never runs inference."""
import argparse
from collections import defaultdict
import statistics
from common import HERE, load, save, csv_write, sha

def compare(render=False):
    rows = []
    runs = {}
    for seed in (1729, 2718, 31415):
        pair = {}
        for arm in ('reference', 'enhanced'):
            folder = HERE / 'runs' / f'{arm}_seed{seed}'
            marker = load(folder / 'COMPLETE.json')
            result = load(folder / 'RESULTS.json')
            if sha(folder / 'best.pt') != marker['best_sha256']:
                raise ValueError('Best checkpoint hash mismatch')
            pair[arm] = result
            runs[seed, arm] = folder
            scores = result['metrics']
            rows.append(dict(seed=seed, arm=arm, selected_epoch=result['selected_epoch'], **{k: scores[k] for k in ['balanced_accuracy', 'accuracy', 'precision', 'recall', 'f1', 'auroc', 'log_loss', 'coverage']}))
        (a, b) = (pair['reference'], pair['enhanced'])
        for key in ['original_sha256', 'normalizer_sha256', 'preparation_seal_sha256']:
            if a['context'][key] != b['context'][key]:
                raise ValueError('Matched provenance differs')
        identities = lambda r: [(p['recording'], p['subject'], p['label'], p['probability'] is not None) for p in r['predictions']]
        if identities(a) != identities(b):
            raise ValueError('Validation cohort/coverage differs')
    csv_write(HERE / 'comparison/per_seed_results.csv', rows)
    aggregate = []
    paired = []
    metrics = ['balanced_accuracy', 'accuracy', 'precision', 'recall', 'f1', 'auroc', 'log_loss', 'coverage']
    for metric in metrics:
        for arm in ('reference', 'enhanced'):
            values = [r[metric] for r in rows if r['arm'] == arm]
            aggregate.append(dict(arm=arm, metric=metric, mean=statistics.mean(values), sample_sd=statistics.stdev(values)))
        deltas = [next((r[metric] for r in rows if r['seed'] == seed and r['arm'] == 'enhanced')) - next((r[metric] for r in rows if r['seed'] == seed and r['arm'] == 'reference')) for seed in (1729, 2718, 31415)]
        paired.append(dict(metric=metric, seed1729=deltas[0], seed2718=deltas[1], seed31415=deltas[2], mean=statistics.mean(deltas), sample_sd=statistics.stdev(deltas)))
    csv_write(HERE / 'comparison/aggregate_statistics.csv', aggregate)
    csv_write(HERE / 'comparison/paired_differences.csv', paired)
    save(HERE / 'comparison/RESULTS.json', dict(per_seed=rows, aggregate=aggregate, paired=paired, scope='Portuguese validation-selected checkpoints; no held-out claim; seed SD is not a subject confidence interval'))
    if render:
        import csv
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        (fig, axes) = plt.subplots(1, 3, figsize=(15, 4.5))
        for (ax, seed) in zip(axes, (1729, 2718, 31415)):
            for (arm, color) in [('reference', 'tab:blue'), ('enhanced', 'tab:orange')]:
                with (runs[seed, arm] / 'curves.csv').open() as f:
                    history = list(csv.DictReader(f))
                epochs = [int(r['epoch']) for r in history]
                ax.plot(epochs, [float(r['train_loss']) for r in history], '--', color=color, label=arm + ' train BCE')
                ax.plot(epochs, [float(r['validation_loss']) for r in history], color=color, label=arm + ' val log loss')
            ax.set(title=f'Seed {seed}', xlabel='Epoch', ylabel='Loss')
            ax.legend(fontsize=7)
        fig.suptitle('Stage 11: genuine saved training/validation curves')
        fig.tight_layout()
        fig.savefig(HERE / 'comparison/loss_curves.png', dpi=220)
        plt.close(fig)
        (fig, axes) = plt.subplots(3, 2, figsize=(8, 10))
        for (ax, (key, folder)) in zip(axes.flat, runs.items()):
            cm = load(folder / 'RESULTS.json')['metrics']['confusion_matrix']
            ax.imshow(cm, cmap='Blues', vmin=0)
            for y in (0, 1):
                for x in (0, 1):
                    ax.text(x, y, str(cm[y][x]), ha='center', va='center')
            ax.set(title=f'{key[1]} seed {key[0]}', xlabel='Predicted (0 NS, 1 S)', ylabel='True label', xticks=[0, 1], yticks=[0, 1])
        fig.tight_layout()
        fig.savefig(HERE / 'comparison/confusion_matrices.png', dpi=220)
        plt.close(fig)
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--render', action='store_true')
    a = p.parse_args()
    compare(a.render)
