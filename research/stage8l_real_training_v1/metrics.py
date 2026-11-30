from research._paths import resolve as _ccv2_path
"""Recording metrics and paired subject-cluster bootstrap; no fitting."""
import math
import random
from collections import defaultdict

def core(rows):
    predicted = [r for r in rows if r['probability'] is not None]
    for r in rows:
        p = r['probability']
        if r['label'] not in (0, 1) or (p is not None and (not math.isfinite(p) or not 0 <= p <= 1)):
            raise ValueError('Invalid prediction')
    recalls = []
    for label in (0, 1):
        a = [r for r in predicted if r['label'] == label]
        recalls.append(sum(((r['probability'] >= 0.5) == label for r in a)) / len(a) if a else None)
    pos = [r['probability'] for r in predicted if r['label'] == 1]
    neg = [r['probability'] for r in predicted if r['label'] == 0]
    auc = sum(((a > b) + 0.5 * (a == b) for a in pos for b in neg)) / (len(pos) * len(neg)) if pos and neg else None
    correct = sum(((r['probability'] >= 0.5) == r['label'] for r in predicted))
    loss = sum((-(r['label'] * math.log(max(1e-07, min(1 - 1e-07, r['probability']))) + (1 - r['label']) * math.log(max(1e-07, min(1 - 1e-07, 1 - r['probability'])))) for r in predicted))
    return dict(recordings=len(rows), predicted=len(predicted), abstentions=len(rows) - len(predicted), coverage=len(predicted) / len(rows) if rows else 0.0, class_coverage={str(c): sum((r['label'] == c and r['probability'] is not None for r in rows)) / sum((r['label'] == c for r in rows)) if any((r['label'] == c for r in rows)) else None for c in (0, 1)}, accuracy=correct / len(predicted) if predicted else None, coverage_adjusted_accuracy=correct / len(rows) if rows else None, balanced_accuracy=sum(recalls) / 2 if all((v is not None for v in recalls)) else None, nonscripted_recall=recalls[0], scripted_recall=recalls[1], auroc=auc, log_loss=loss / len(predicted) if predicted else None)
SCORES = ('balanced_accuracy', 'auroc', 'nonscripted_recall', 'scripted_recall', 'log_loss', 'coverage', 'coverage_adjusted_accuracy')

def aggregate(rows):
    by = defaultdict(list)
    for r in rows:
        by[r['language']].append(r)
    per = {lang: core(a) for (lang, a) in sorted(by.items())}
    macro = {k: sum((v[k] for v in per.values())) / len(per) if per and all((v[k] is not None for v in per.values())) else None for k in SCORES}
    return dict(overall=core(rows), per_language=per, equal_language_macro=macro)

def evaluate(rows, bootstrap=1000, seed=1729):
    if not rows:
        raise ValueError('Empty evaluation set')
    if len({r['recording'] for r in rows}) != len(rows):
        raise ValueError('Duplicate evaluation predictions')
    subjects = defaultdict(list)
    for r in rows:
        subjects[r['subject']].append(r)
    for a in subjects.values():
        if len(a) != 2 or {r['label'] for r in a} != {0, 1} or len({r['language'] for r in a}) != 1:
            raise ValueError('Evaluation requires one paired recording per subject in one target language')
    result = aggregate(rows)
    pools = defaultdict(list)
    for (sid, a) in subjects.items():
        pools[a[0]['language']].append(sid)
    rng = random.Random(seed)
    samples = defaultdict(list)
    if bootstrap < 0:
        raise ValueError('Negative bootstrap count')
    for _ in range(bootstrap):
        sampled = []
        for lang in sorted(pools):
            people = sorted(pools[lang])
            for sid in rng.choices(people, k=len(people)):
                sampled.extend(subjects[sid])
        a = aggregate(sampled)
        blocks = {'overall': a['overall'], 'macro': a['equal_language_macro']}
        blocks.update({f'language:{k}': v for (k, v) in a['per_language'].items()})
        for (block, v) in blocks.items():
            for metric in SCORES:
                if v[metric] is not None:
                    samples[block, metric].append(v[metric])
    intervals = {}
    blocks = ['overall', 'macro'] + [f'language:{k}' for k in sorted(pools)]
    for block in blocks:
        intervals[block] = {}
        for metric in SCORES:
            a = sorted(samples[block, metric])

            def percentile(q):
                ix = (len(a) - 1) * q
                lo = int(ix)
                hi = math.ceil(ix)
                return a[lo] + (a[hi] - a[lo]) * (ix - lo)
            intervals[block][metric] = dict(low=percentile(0.025) if a else None, high=percentile(0.975) if a else None, valid_resamples=len(a), undefined_resamples=bootstrap - len(a))
    result.update(subjects=len(subjects), bootstrap_repetitions=bootstrap, bootstrap_seed=seed, confidence_intervals=intervals, definition='Class metrics conditional on prediction; abstentions remain in coverage denominators. Bootstrap resamples paired subjects within language.')
    return result
