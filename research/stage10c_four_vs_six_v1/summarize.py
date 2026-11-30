from research._paths import resolve as _ccv2_path
"""Registered six-run Portuguese validation reporting from saved outputs only."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import subprocess
from campaign import HERE, SEEDS, TASKS, upstream, write_json, verify_preparation
METRICS = ('log_loss', 'balanced_accuracy', 'auroc', 'nonscripted_recall', 'scripted_recall', 'coverage', 'complete_eligible_pairs', 'best_epoch', 'epochs', 'updates', 'training_median_envelope_fraction', 'validation_median_envelope_fraction')
PLOT_PYTHON = _ccv2_path('tool', 'python')

def pair_control(context, across_seeds=False):
    result = {k: v for (k, v) in context.items() if k not in ('arm', 'window_count')}
    result['config'] = {k: v for (k, v) in context['config'].items() if k != 'windows'}
    if across_seeds:
        result.pop('initialization')
        result['config'].pop('seed')
    return result

def validate_result(result, seed, windows):
    context = result['context']
    if result['status'] != 'PASS' or result['arm'] != f'w{windows}' or context['window_count'] != windows or (context['config']['seed'] != seed) or (context['config']['windows'] != windows) or (context['selection'] != 'original_hash'):
        raise ValueError('Registered seed/window-count result required')
    if context['parameters'] != 102017 or context['normalizer'] != upstream.NORMALIZER.read_text():
        raise ValueError('Architecture/normalizer changed')
    if context['selection_seed'] != 1729 or context['sampling_seed'] != 1729:
        raise ValueError('Selection or batch schedule seed changed')
    reference = {r['recording']: r for r in json.loads(upstream.VALIDATION_MANIFEST.read_text())}
    rows = result['best_predictions']
    if len(rows) != 20 or {r['recording'] for r in rows} != set(reference):
        raise ValueError('Exact registered Portuguese validation cohort required')
    for row in rows:
        m = reference[row['recording']]
        if (row['subject'], row['language'], row['label'], row['probability'] is not None) != (m['subject'], m['language'], m['label'], m['eligible_windows'] >= 6):
            raise ValueError('Validation identity/coverage changed')
        if len(row['windows']) != (windows if row['probability'] is not None else 0):
            raise ValueError('Selected window count mismatch')
    metrics = upstream.evaluate(rows, 0, seed)
    if metrics != result['best_validation'] or metrics['overall']['predicted'] != 18 or metrics['subject_metrics_per_language']['portuguese']['fully_predicted_pairs'] != 8:
        raise ValueError('Saved predictions and recorded metrics disagree')
    if result['normalization_refitted'] or result['portuguese_test_access'] or result['hindi_access']:
        raise ValueError('Evaluation/normalization boundary violation')
    return metrics

def read_run(path, seed, windows):
    path = Path(path)
    if not path.resolve().is_relative_to(HERE / 'runs'):
        raise PermissionError('Only the new common-cohort Stage10C runs can be compared')
    result = json.loads((path / 'RESULTS.json').read_text())
    metrics = validate_result(result, seed, windows)
    prepared = json.loads((HERE / 'CHECK_RESULTS.json').read_text())
    context = result['context']
    if context['initialization'] != prepared['initialization_hashes'][str(seed)] or context['train'] != prepared['common_train_fingerprint'] or context['validation'] != prepared['validation_fingerprint']:
        raise ValueError('Prepared initialization or common-cohort binding changed')
    if upstream.sha(path / 'best.pt') != result['best_checkpoint_sha256']:
        raise ValueError('Selected checkpoint binding changed')
    epoch = json.loads((path / f"epoch_{result['best_epoch']:03d}.json").read_text())
    if epoch['predictions'] != result['best_predictions'] or epoch['validation'] != metrics or epoch['checkpoint_sha256'] != result['best_checkpoint_sha256']:
        raise ValueError('Selected epoch reporting mismatch')
    fixed = json.loads((path / 'VALIDATION_SELECTION.json').read_text())
    fixed_rows = {r['recording']: r['selected'] for r in fixed['recordings']}
    if any((row['windows'] != fixed_rows.get(row['recording'], []) for row in result['best_predictions'])):
        raise ValueError('Fixed validation selection mismatch')
    history = list(csv.DictReader((path / 'curves.csv').open()))
    if len(history) != result['epochs'] or result['updates'] != result['epochs'] * 20 or min((float(r['validation_loss']) for r in history)) != result['best_validation_loss']:
        raise ValueError('Training history, update count or checkpoint selection mismatch')
    row = dict(seed=seed, windows=windows, status='complete', path=str(path), best_epoch=result['best_epoch'], epochs=result['epochs'], updates=result['updates'], training_registered=160, training_eligible=148, training_complete_pairs=70, validation_registered=20, validation_eligible=18, complete_eligible_pairs=8, **{key: metrics['overall'][key] for key in METRICS[:6]}, training_median_envelope_fraction=epoch['training_selection']['summary']['overall']['median_selected_envelope_fraction'], validation_median_envelope_fraction=fixed['summary']['overall']['median_selected_envelope_fraction'])
    return (row, context)

def aggregate(rows, contexts):
    differences = {}
    for seed in SEEDS:
        pair = {r['windows']: r for r in rows if r['seed'] == seed}
        if any((pair[w]['status'] != 'complete' for w in (4, 6))):
            differences[str(seed)] = None
            continue
        if pair_control(contexts[seed, 4]) != pair_control(contexts[seed, 6]):
            raise ValueError('Within-seed conditions differ beyond window count')
        differences[str(seed)] = {key: pair[6][key] - pair[4][key] for key in METRICS}
    controls = [pair_control(c, True) for c in contexts.values()]
    if controls and any((c != controls[0] for c in controls[1:])):
        raise ValueError('Scientific settings differ across seeds')
    means = None
    if all((differences[str(seed)] is not None for seed in SEEDS)):
        means = {}
        for key in METRICS:
            a = [r[key] for r in rows if r['windows'] == 4]
            b = [r[key] for r in rows if r['windows'] == 6]
            delta = [differences[str(seed)][key] for seed in SEEDS]
            means[key] = dict(four_mean=statistics.mean(a), four_sample_sd=statistics.stdev(a), six_mean=statistics.mean(b), six_sample_sd=statistics.stdev(b), paired_six_minus_four_mean=statistics.mean(delta), paired_six_minus_four_sample_sd=statistics.stdev(delta))
        means['seeds_with_lower_six_log_loss'] = sum((differences[str(seed)]['log_loss'] < 0 for seed in SEEDS))
    return dict(rows=rows, paired_six_minus_four=differences, mean_and_sample_sd=means, primary='Portuguese validation selected-checkpoint recording log loss; negative six-minus-four favors six', expected_coverage=dict(training_registered=160, training_eligible=148, training_complete_pairs=70, validation_registered=20, validation_eligible=18, validation_complete_pairs=8), interpretation='Three model seeds on the same reused Portuguese model-selection subjects; exploratory, not held-out or Hindi evidence. Sample SD is not a confidence interval.')

def build_report(campaign=None):
    (rows, contexts) = ([], {})
    for (task, (seed, windows)) in enumerate(TASKS):
        if campaign is None:
            rows.append(dict(seed=seed, windows=windows, status='pending', **{k: None for k in METRICS}))
            continue
        path = HERE / 'runs' / f'windows{windows}_seed{seed}_{campaign}_{task}'
        (row, context) = read_run(path, seed, windows)
        rows.append(row)
        contexts[seed, windows] = context
    return aggregate(rows, contexts)

def save_report(output, result, plots=False):
    output = Path(output)
    if not output.is_absolute() or not output.resolve().is_relative_to(HERE / 'comparisons'):
        raise PermissionError('New Stage10C comparison directory required')
    if output.exists():
        raise FileExistsError('Existing comparison output must not be overwritten')
    output.mkdir(parents=True)
    write_json(output / 'RESULTS.json', result)
    fields = sorted({key for row in result['rows'] for key in row})
    with (output / 'metrics.csv').open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result['rows'])
    if plots:
        if any((r['status'] != 'complete' for r in result['rows'])):
            raise ValueError('Complete new runs required for real loss curves')
        manifest = dict(synthetic_check=False, runs=[dict(seed=r['seed'], windows=r['windows'], curves=str(Path(r['path']) / 'curves.csv'), best_epoch=r['best_epoch']) for r in result['rows']])
        write_json(output / 'PLOT_INPUT.json', manifest)
        subprocess.run([PLOT_PYTHON, '-B', str(HERE / 'plot_curves.py'), '--manifest', str(output / 'PLOT_INPUT.json'), '--output', str(output / 'loss_curves')], check=True)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--campaign', type=int)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    verify_preparation()
    result = build_report(args.campaign)
    save_report(args.output, result, plots=not args.prepare)
    print(json.dumps(result['mean_and_sample_sd'], indent=2))
if __name__ == '__main__':
    main()
