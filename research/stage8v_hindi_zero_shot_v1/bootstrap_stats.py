from research._paths import resolve as _ccv2_path
"""Paired subject-cluster bootstrap; fixed seeds are never independent subjects."""
from collections import defaultdict
import math
import numpy as np
from eval_common import ROOT
from metrics import core as legacy_core
METRICS = ('accuracy', 'balanced_accuracy', 'auroc', 'log_loss', 'nonscripted_recall', 'scripted_recall', 'coverage', 'nonscripted_coverage', 'scripted_coverage', 'coverage_adjusted_accuracy', 'coverage_adjusted_nonscripted_recall', 'coverage_adjusted_scripted_recall', 'subject_mean_accuracy', 'both_recordings_correct')

def point(rows):
    result = legacy_core(rows)
    result['nonscripted_coverage'] = result['class_coverage']['0']
    result['scripted_coverage'] = result['class_coverage']['1']
    for (c, name) in [(0, 'nonscripted'), (1, 'scripted')]:
        selected = [r for r in rows if r['label'] == c]
        correct = sum((r['probability'] is not None and (r['probability'] >= 0.5) == c for r in selected))
        result['coverage_adjusted_' + name + '_recall'] = correct / len(selected) if selected else None
    by = defaultdict(list)
    for r in rows:
        by[r['subject']].append(r)
    (means, both) = ([], [])
    for records in by.values():
        active = [r for r in records if r['probability'] is not None]
        correct = [int((r['probability'] >= 0.5) == r['label']) for r in active]
        if correct:
            means.append(sum(correct) / len(correct))
        if len(correct) == 2:
            both.append(int(all(correct)))
    result.update(subject_mean_accuracy=sum(means) / len(means) if means else None, both_recordings_correct=sum(both) / len(both) if both else None, registered_subjects=len(by), subjects_with_prediction=len(means), fully_predicted_pairs=len(both))
    return result

def bootstrap_values(rows, people, draws):
    """Vectorized multiplicity weights exactly represent resampling whole paired subjects."""
    if len({r['recording'] for r in rows}) != len(rows):
        raise ValueError('Duplicate canonical prediction')
    lookup = {s: i for (i, s) in enumerate(people)}
    by = defaultdict(list)
    for r in rows:
        by[r['subject']].append(r)
    if set(by) != set(people) or any((len(a) != 2 or {r['label'] for r in a} != {0, 1} for a in by.values())):
        raise ValueError('Both registered condition rows per bootstrap subject required')
    counts = np.zeros((len(draws), len(people)), dtype=np.float64)
    for (i, sample) in enumerate(draws):
        if len(sample) != len(people):
            raise ValueError('Cluster draw size')
        for s in sample:
            counts[i, lookup[s]] += 1
    rows = sorted(rows, key=lambda r: (r['subject'], r['label']))
    weights = counts[:, [lookup[r['subject']] for r in rows]]
    y = np.array([r['label'] for r in rows], dtype=bool)
    active = np.array([r['probability'] is not None for r in rows])
    p = np.array([r['probability'] if r['probability'] is not None else 0.5 for r in rows], dtype=np.float64)
    correct = ((p >= 0.5) == y) & active
    w = weights * active

    def divide(a, b):
        return np.divide(a, b, out=np.full_like(np.asarray(a, dtype=float), np.nan), where=b != 0)
    predicted = w.sum(1)
    registered = weights.sum(1)
    (c0, c1) = (w[:, ~y].sum(1), w[:, y].sum(1))
    rec0 = divide((weights[:, ~y] * correct[~y]).sum(1), c0)
    rec1 = divide((weights[:, y] * correct[y]).sum(1), c1)
    pair_scores = (p[y, None] > p[None, ~y]) + 0.5 * (p[y, None] == p[None, ~y])
    auc = divide(np.einsum('bi,ij,bj->b', w[:, y], pair_scores, w[:, ~y], optimize=True), c0 * c1)
    lp = np.clip(p, 1e-07, 1 - 1e-07)
    ln = np.clip(1 - p, 1e-07, 1 - 1e-07)
    losses = -(y * np.log(lp) + ~y * np.log(ln))
    result = dict(accuracy=divide((weights * correct).sum(1), predicted), balanced_accuracy=(rec0 + rec1) / 2, auroc=auc, log_loss=divide((w * losses).sum(1), predicted), nonscripted_recall=rec0, scripted_recall=rec1, coverage=divide(predicted, registered), nonscripted_coverage=divide(c0, weights[:, ~y].sum(1)), scripted_coverage=divide(c1, weights[:, y].sum(1)), coverage_adjusted_accuracy=divide((weights * correct).sum(1), registered), coverage_adjusted_nonscripted_recall=divide((weights[:, ~y] * correct[~y]).sum(1), weights[:, ~y].sum(1)), coverage_adjusted_scripted_recall=divide((weights[:, y] * correct[y]).sum(1), weights[:, y].sum(1)))
    (subject_means, pair_correct, has_score, full_pair) = ([], [], [], [])
    for s in people:
        a = by[s]
        usable = [r for r in a if r['probability'] is not None]
        cc = [int((r['probability'] >= 0.5) == r['label']) for r in usable]
        subject_means.append(sum(cc) / len(cc) if cc else 0.0)
        pair_correct.append(int(len(cc) == 2 and all(cc)))
        has_score.append(bool(cc))
        full_pair.append(len(cc) == 2)
    result['subject_mean_accuracy'] = divide(counts @ np.array(subject_means), counts @ np.array(has_score))
    result['both_recordings_correct'] = divide(counts @ np.array(pair_correct), counts @ np.array(full_pair))
    return result

def interval(values):
    a = np.asarray(values, dtype=float)
    good = a[np.isfinite(a)]
    return dict(low=float(np.quantile(good, 0.025, method='linear')) if len(good) else None, high=float(np.quantile(good, 0.975, method='linear')) if len(good) else None, valid_resamples=len(good), undefined_resamples=len(a) - len(good))
