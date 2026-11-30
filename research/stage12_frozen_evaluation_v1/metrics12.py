from research._paths import resolve as _ccv2_path
"""Independent recording metrics, seed summaries and paired subject uncertainty."""
import math, statistics
from collections import defaultdict
METRICS = ('accuracy', 'balanced_accuracy', 'precision', 'recall', 'f1', 'auroc', 'log_loss')

def evaluate(rows):
    require = lambda b: None if b else (_ for _ in ()).throw(ValueError('Prediction schema/alignment'))
    require(len({r['recording'] for r in rows}) == len(rows))
    cm = [[0, 0], [0, 0]]
    loss = 0.0
    pos = []
    neg = []
    for r in rows:
        p = r['probability']
        y = r['label']
        require(y in (0, 1))
        if p is None:
            continue
        require(math.isfinite(p) and 0 <= p <= 1)
        cm[y][int(p >= 0.5)] += 1
        loss -= math.log(max(1e-07, min(1 - 1e-07, p if y else 1 - p)))
        (pos if y else neg).append(p)
    (tn, fp) = cm[0]
    (fn, tp) = cm[1]
    n = tn + fp + fn + tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else None
    cov = {str(c): dict(registered=sum((r['label'] == c for r in rows)), predicted=sum((r['label'] == c and r['probability'] is not None for r in rows))) for c in (0, 1)}
    for v in cov.values():
        v.update(coverage=v['predicted'] / v['registered'] if v['registered'] else None, abstentions=v['registered'] - v['predicted'], abstention_rate=(v['registered'] - v['predicted']) / v['registered'] if v['registered'] else None)
    by = defaultdict(list)
    for r in rows:
        by[r['subject']].append(r)
    complete = [a for a in by.values() if len(a) == 2 and {r['label'] for r in a} == {0, 1} and all((r['probability'] is not None for r in a))]
    return dict(accuracy=(tn + tp) / n if n else None, balanced_accuracy=0.5 * (tn / (tn + fp) + recall) if tn + fp and tp + fn else None, precision=precision if n else None, recall=recall, f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0 if n else None, auroc=sum(((a > b) + 0.5 * (a == b) for a in pos for b in neg)) / (len(pos) * len(neg)) if pos and neg else None, log_loss=loss / n if n else None, tn=tn, fp=fp, fn=fn, tp=tp, registered=len(rows), predicted=n, abstentions=len(rows) - n, coverage=n / len(rows) if rows else None, abstention_rate=1 - n / len(rows) if rows else None, coverage_adjusted_accuracy=(tn + tp) / len(rows) if rows else None, class_coverage=cov, subjects=len(by), registered_complete_pairs=sum((len(a) == 2 and {r['label'] for r in a} == {0, 1} for a in by.values())), eligible_subjects=sum((any((r['probability'] is not None for r in a)) for a in by.values())), complete_eligible_pairs=len(complete), complete_pair_accuracy=sum((all(((r['probability'] >= 0.5) == r['label'] for r in a)) for a in complete)) / len(complete) if complete else None)

def summarize(perseed):
    result = []
    for arm in ('reference', 'enhanced'):
        for metric in METRICS:
            a = [r[metric] for r in perseed if r['arm'] == arm]
            result.append(dict(arm=arm, metric=metric, mean=statistics.mean(a) if all((x is not None for x in a)) else None, sample_sd=statistics.stdev(a) if len(a) > 1 and all((x is not None for x in a)) else None))
    return result

def paired(perseed):
    return [dict(seed=seed, metric=k, enhanced_minus_reference=b[k] - a[k] if a[k] is not None and b[k] is not None else None) for seed in sorted({r['seed'] for r in perseed}) for a in perseed if a['seed'] == seed and a['arm'] == 'reference' for b in perseed if b['seed'] == seed and b['arm'] == 'enhanced' for k in METRICS]

def uncertainty(predictions, draws):
    """Shared subject draws across seeds/arms; average metrics, never pool seed rows."""
    import numpy as np
    by = {key: defaultdict(list) for key in predictions}
    for (key, rows) in predictions.items():
        for r in rows:
            by[key][r['subject']].append(r)
    values = defaultdict(list)
    undefined = defaultdict(int)
    for draw in draws:
        scores = {}
        for (key, people) in by.items():
            rr = [dict(r, recording=f'{i}|' + r['recording'], subject=str(i)) for (i, s) in enumerate(draw) for r in people[s]]
            scores[key] = evaluate(rr)
        for metric in (*METRICS, 'coverage', 'coverage_adjusted_accuracy'):
            for arm in ('reference', 'enhanced'):
                a = [s[metric] for ((ar, seed), s) in scores.items() if ar == arm]
                key = (arm, metric)
                if all((x is not None for x in a)):
                    values[key].append(statistics.mean(a))
                else:
                    undefined[key] += 1
            key = ('enhanced_minus_reference', metric)
            if all((s[metric] is not None for s in scores.values())):
                values[key].append(statistics.mean((s[metric] for ((ar, seed), s) in scores.items() if ar == 'enhanced')) - statistics.mean((s[metric] for ((ar, seed), s) in scores.items() if ar == 'reference')))
            else:
                undefined[key] += 1
    return [dict(arm=arm, metric=metric, low=float(np.quantile(values[arm, metric], 0.025)) if values[arm, metric] else None, high=float(np.quantile(values[arm, metric], 0.975)) if values[arm, metric] else None, valid_resamples=len(values[arm, metric]), undefined_resamples=undefined[arm, metric], total_resamples=len(draws), unit='paired subject; mean across fixed three seeds') for arm in ('reference', 'enhanced', 'enhanced_minus_reference') for metric in (*METRICS, 'coverage', 'coverage_adjusted_accuracy')]
