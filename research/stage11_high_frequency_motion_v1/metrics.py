from research._paths import resolve as _ccv2_path
"""Saved-prediction development metrics; abstentions remain in coverage."""
import importlib.util
from common import ROOT
spec = importlib.util.spec_from_file_location('_stage11_original_metrics', ROOT / 'stage8l_real_training_v1/metrics.py')
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)

def evaluate(rows):
    metrics = original.core(rows)
    cm = [[0, 0], [0, 0]]
    for r in rows:
        if r['probability'] is not None:
            cm[r['label']][int(r['probability'] >= 0.5)] += 1
    (tn, fp) = cm[0]
    (fn, tp) = cm[1]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    metrics.update(precision=precision, recall=recall, f1=2 * precision * recall / (precision + recall) if precision + recall else 0.0, confusion_matrix=cm, positive_class='scripted', threshold=0.5)
    return metrics
