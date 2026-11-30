from research._paths import resolve as _ccv2_path
"""Compare only the two new runs' saved Portuguese validation predictions."""
import argparse
import json
from pathlib import Path
from bindings import HERE, evaluate, sha, write_json, verify_preparation

def compare(a_path, b_path):
    runs = []
    for (arm, path) in [('A', a_path), ('B', b_path)]:
        path = Path(path)
        if not path.resolve().is_relative_to(HERE / 'runs'):
            raise PermissionError('Only isolated Stage10A runs may be compared')
        result = json.loads((path / 'RESULTS.json').read_text())
        if result['status'] != 'PASS' or result['arm'] != arm:
            raise ValueError('Complete matching arm results required')
        if sha(path / 'best.pt') != result['best_checkpoint_sha256']:
            raise ValueError('Selected checkpoint binding changed')
        metrics = evaluate(result['best_predictions'], 0, 1729)
        if metrics != result['best_validation'] or metrics['overall']['predicted'] != 18:
            raise ValueError('Validation reporting mismatch')
        runs.append(result)
    contexts = [{k: v for (k, v) in r['context'].items() if k not in ('arm', 'selection')} for r in runs]
    if contexts[0] != contexts[1]:
        raise ValueError('Arms differ in more than window-selection methodology')
    ids = [[(r['subject'], r['recording'], r['language'], r['label'], r['probability'] is not None) for r in run['best_predictions']] for run in runs]
    if ids[0] != ids[1]:
        raise ValueError('Validation identities or abstention policy differ')
    metrics = ('log_loss', 'balanced_accuracy', 'auroc', 'nonscripted_recall', 'scripted_recall', 'coverage', 'coverage_adjusted_accuracy')
    return dict(status='PASS', seed=1729, arms={arm: dict(path=str(path), best_epoch=r['best_epoch'], epochs=r['epochs'], updates=r['updates'], validation=r['best_validation']) for (arm, path, r) in zip(('A', 'B'), (a_path, b_path), runs)}, B_minus_A={key: runs[1]['best_validation']['overall'][key] - runs[0]['best_validation']['overall'][key] for key in metrics}, primary='Portuguese validation log loss; negative B_minus_A favors distributed selection', interpretation='Exploratory one-seed validation comparison after checkpoint selection; no held-out performance claim or configuration search.')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm-a', type=Path, required=True)
    p.add_argument('--arm-b', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    verify_preparation()
    if not args.output.is_absolute() or not args.output.resolve().is_relative_to(HERE / 'comparisons'):
        raise PermissionError('New Stage10A/comparisons output required')
    result = compare(args.arm_a, args.arm_b)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print(json.dumps(result['B_minus_A'], indent=2))
if __name__ == '__main__':
    main()
