from research._paths import resolve as _ccv2_path
"""Saved-prediction three-seed validation reporting; no models or payload loaders."""
import argparse
import csv
import json
from pathlib import Path
import statistics
from campaign import HERE, STAGE10A, TASKS, upstream, verify_sources, verify_preparation, write_json
SEEDS = (1729, 2718, 31415)
METRICS = ('log_loss', 'balanced_accuracy', 'auroc', 'nonscripted_recall', 'scripted_recall', 'coverage', 'validation_median_envelope_fraction')

def scientific_context(context):
    """Common scientific settings across Stage10A and the seed extension."""
    return dict(config={k: v for (k, v) in context['config'].items() if k != 'seed'}, parameters=context['parameters'], train=context['train'], validation=context['validation'], ownership=context['ownership'], normalizer=context['normalizer'], normalizer_sha256=context['normalizer_sha256'], initialization_method='fresh matching model seed', implementation=context['implementation'], stage10a_protocol_sha256=context.get('stage10a_protocol_sha256', context['protocol_sha256']), input_bindings_sha256=context['input_bindings_sha256'], python=context['python'], torch=context['torch'], selection_role=context['selection_role'])

def validate_result(result, seed, arm):
    if result['status'] != 'PASS' or result['arm'] != arm:
        raise ValueError('Complete matching arm result required')
    context = result['context']
    if context['arm'] != arm or context['config']['seed'] != seed or context['config']['selection_seed'] != 1729:
        raise ValueError('Model/selection seed or arm mismatch')
    if context['selection'] != ('original_hash' if arm == 'A' else 'four_candidate_rank_groups'):
        raise ValueError('Selection strategy changed')
    if seed != 1729 and (context['sampling_seed'] != 1729 or context['selection_seed'] != 1729):
        raise ValueError('Recording or window schedule seed changed')
    if context['normalizer'] != upstream.NORMALIZER.read_text() or context['parameters'] != 102017:
        raise ValueError('Saved normalizer or architecture changed')
    reference = {r['recording']: r for r in json.loads(upstream.VALIDATION_MANIFEST.read_text())}
    rows = result['best_predictions']
    if len(rows) != 20 or {r['recording'] for r in rows} != set(reference):
        raise ValueError('Exact registered validation cohort required')
    for r in rows:
        m = reference[r['recording']]
        if (r['subject'], r['language'], r['label'], r['probability'] is not None) != (m['subject'], m['language'], m['label'], m['eligible']):
            raise ValueError('Validation identity/eligibility changed')
    metrics = upstream.evaluate(rows, 0, seed)
    if metrics != result['best_validation'] or metrics['overall']['predicted'] != 18 or metrics['subject_metrics_per_language']['portuguese']['fully_predicted_pairs'] != 8:
        raise ValueError('Saved prediction/metric/coverage mismatch')
    if result['portuguese_test_access'] or result['hindi_access'] or result['normalization_refitted']:
        raise ValueError('Evaluation or normalization boundary violation')
    return metrics

def read_run(path, seed, arm, preparation=False):
    path = Path(path)
    allowed = STAGE10A / 'runs' if seed == 1729 else HERE / 'runs'
    if not path.resolve().is_relative_to(allowed):
        raise PermissionError('Only registered Stage10A/10B runs may be reported')
    result = json.loads((path / 'RESULTS.json').read_text())
    metrics = validate_result(result, seed, arm)
    if not preparation and upstream.sha(path / 'best.pt') != result['best_checkpoint_sha256']:
        raise ValueError('Selected checkpoint binding changed')
    selected = json.loads((path / f"epoch_{result['best_epoch']:03d}.json").read_text())
    fixed = json.loads((path / 'VALIDATION_SELECTION.json').read_text())
    if selected['predictions'] != result['best_predictions'] or selected['validation'] != metrics:
        raise ValueError('Selected epoch reporting mismatch')
    for r in result['best_predictions']:
        selected_fixed = {v['recording']: v['selected'] for v in fixed['recordings']}
        if r['windows'] != selected_fixed.get(r['recording'], []):
            raise ValueError('Fixed validation windows changed')
    row = dict(seed=seed, arm=arm, status='complete', path=str(path), best_epoch=result['best_epoch'], epochs=result['epochs'], updates=result['updates'], validation_predicted=18, validation_registered=20, complete_eligible_pairs=8, **{key: metrics['overall'][key] for key in METRICS if key != 'validation_median_envelope_fraction'}, validation_median_envelope_fraction=fixed['summary']['overall']['median_selected_envelope_fraction'], training_selected_epoch_median_envelope_fraction=selected['training_selection']['summary']['overall']['median_selected_envelope_fraction'])
    return (row, result)

def paired_summary(rows, contexts):
    deltas = {}
    for seed in SEEDS:
        pair = [r for r in rows if r['seed'] == seed]
        if len(pair) != 2 or any((r['status'] != 'complete' for r in pair)):
            deltas[str(seed)] = None
            continue
        (a, b) = sorted(pair, key=lambda r: r['arm'])
        (ca, cb) = (contexts[seed, arm] for arm in ('A', 'B'))
        if {k: v for (k, v) in ca.items() if k not in ('arm', 'selection')} != {k: v for (k, v) in cb.items() if k not in ('arm', 'selection')}:
            raise ValueError('Within-seed arms differ beyond selection')
        deltas[str(seed)] = {key: b[key] - a[key] for key in METRICS}
        deltas[str(seed)]['relative_log_loss_reduction'] = (a['log_loss'] - b['log_loss']) / a['log_loss']
    controls = [scientific_context(c) for c in contexts.values()]
    if any((c != controls[0] for c in controls[1:])):
        raise ValueError('Scientific settings differ across seeds')
    aggregate = None
    if all((deltas[str(seed)] is not None for seed in SEEDS)):
        aggregate = {}
        for key in METRICS:
            a = [r[key] for r in rows if r['arm'] == 'A']
            b = [r[key] for r in rows if r['arm'] == 'B']
            differences = [deltas[str(seed)][key] for seed in SEEDS]
            aggregate[key] = dict(A_mean=statistics.mean(a), A_sample_sd=statistics.stdev(a), B_mean=statistics.mean(b), B_sample_sd=statistics.stdev(b), paired_B_minus_A_mean=statistics.mean(differences), paired_B_minus_A_sample_sd=statistics.stdev(differences))
        aggregate['seeds_with_lower_B_log_loss'] = sum((deltas[str(seed)]['log_loss'] < 0 for seed in SEEDS))
    return dict(rows=rows, paired_B_minus_A=deltas, aggregate=aggregate, completed_seeds=[seed for seed in SEEDS if deltas[str(seed)] is not None], selection_seed=1729, sampling_seed=1729, primary='Paired B-minus-A selected-checkpoint Portuguese validation log loss; negative favors B', interpretation='Exploratory validation-only comparison with three model seeds. Mean and sample SD describe seed variability; no held-out or statistical-significance claim.')

def build_report(campaign=None):
    verify_sources()
    (rows, contexts) = ([], {})
    for seed in SEEDS:
        for arm in ('A', 'B'):
            if seed == 1729:
                task = 0 if arm == 'A' else 1
                path = STAGE10A / 'runs' / f'arm_{arm.lower()}_seed1729_17028_{task}'
            elif campaign is None:
                rows.append(dict(seed=seed, arm=arm, status='pending', **{k: None for k in METRICS}))
                continue
            else:
                task = TASKS.index((seed, arm))
                path = HERE / 'runs' / f'arm_{arm.lower()}_seed{seed}_{campaign}_{task}'
            (row, result) = read_run(path, seed, arm, preparation=campaign is None)
            rows.append(row)
            contexts[seed, arm] = result['context']
    return paired_summary(rows, contexts)

def save_report(output, report):
    output = Path(output)
    csv_path = output.with_suffix('.csv')
    if not output.is_absolute() or not output.resolve().is_relative_to(HERE / 'comparisons'):
        raise PermissionError('New Stage10B/comparisons report required')
    if output.exists() or csv_path.exists():
        raise FileExistsError('Existing comparison outputs must remain unchanged')
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in report['rows'] for key in row})
    write_json(output, report)
    with csv_path.open('x') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report['rows'])

def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--prepare', action='store_true')
    modes.add_argument('--campaign', type=int)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not args.prepare:
        verify_preparation()
    report = build_report(args.campaign)
    save_report(args.output, report)
    print(json.dumps(dict(completed_seeds=report['completed_seeds'], aggregate=report['aggregate']), indent=2))
if __name__ == '__main__':
    main()
