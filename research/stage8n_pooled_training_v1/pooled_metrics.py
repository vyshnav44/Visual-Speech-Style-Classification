from research._paths import resolve as _ccv2_path
"""Recording metrics plus explicit conditional subject denominators."""
from collections import defaultdict
from shared import recording_metrics

def evaluate(rows, bootstrap=0, seed=1729):
    result = recording_metrics(rows, bootstrap, seed)
    by_language = defaultdict(lambda : defaultdict(list))
    for r in rows:
        by_language[r['language']][r['subject']].append(r)
    summaries = {}
    for (language, subjects) in by_language.items():
        means = []
        paired = []
        for records in subjects.values():
            usable = [r for r in records if r['probability'] is not None]
            correct = [int((r['probability'] >= 0.5) == r['label']) for r in usable]
            if correct:
                means.append(sum(correct) / len(correct))
            if len(correct) == 2:
                paired.append(int(all(correct)))
        summaries[language] = dict(registered_subjects=len(subjects), subjects_with_prediction=len(means), fully_predicted_pairs=len(paired), conditional_subject_mean_accuracy=sum(means) / len(means) if means else None, conditional_both_recordings_correct=sum(paired) / len(paired) if paired else None)
    result['subject_metrics_per_language'] = summaries
    result['study'] = 'exploratory Indonesian-pilot/Portuguese'
    return result
