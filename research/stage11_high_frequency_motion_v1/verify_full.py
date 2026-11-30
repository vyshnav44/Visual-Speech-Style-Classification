from research._paths import resolve as _ccv2_path
"""CPU-only gate over actual full-cohort tensors; no classifier inference.

This adds execution verification, not new features or experimental arms.
"""
import csv
import math
from pathlib import Path
import torch
from common import HERE, ROOT, NEW_FEATURES, load, save, sha, require_compute
from dataset import load_original, motion_artifacts, fit_motion, batch

def require(condition, message):
    if not condition:
        raise ValueError(message)

def verify_tensors(reference, enhanced, targets_reference, targets_enhanced):
    require(reference.ndim == 4 and reference.shape[1:] == (4, 25, 19), 'Reference dimensions')
    require(enhanced.shape == (*reference.shape[:-1], 51), 'Enhanced dimensions')
    require(reference.dtype == enhanced.dtype == torch.float32, 'Input dtype')
    require(bool(torch.isfinite(reference).all() and torch.isfinite(enhanced).all()), 'Nonfinite normalized input')
    require(torch.equal(reference, enhanced[..., :19]), 'Original 19-channel prefix changed')
    require(torch.equal(targets_reference, targets_enhanced), 'Matched targets changed')
    masks = torch.cat((enhanced[..., 9:19], enhanced[..., 35:]), -1)
    require(bool(((masks == 0) | (masks == 1)).all()), 'Nonbinary masks/support')
    support = enhanced[..., 18].bool()
    require(not bool((enhanced[..., 35:].bool() & ~support[..., None]).any()), 'Motion outside original support')
    require(bool((enhanced[..., 19:35][~enhanced[..., 35:].bool()] == 0).all()), 'Invalid motion not zeroed')

def coverage_checks(records, artifacts, quality_rows, summary):
    expected = {r['recording']: r for r in records if r['selected']}
    require(set(expected) == set(artifacts), 'Matched eligible cohort differs')
    index = {}
    for row in quality_rows:
        key = (row['recording'], row['feature'])
        require(key not in index, 'Duplicate feature coverage row')
        index[key] = row
    require(len(index) == len(expected) * 16, 'Incomplete feature coverage table')
    totals = {}
    for (name, r) in expected.items():
        a = artifacts[name]
        require([w['window_index'] for w in a['windows']] == r['selected'], 'Selected windows differ')
        for (j, feature) in enumerate(NEW_FEATURES):
            row = index[name, feature]
            require(row['phase'] == 'FULL_DEVELOPMENT', 'Pilot coverage cannot authorize training')
            require(all((str(row[k]) == str(r[k]) for k in ('subject', 'language', 'split', 'label'))), 'Coverage identity mismatch')
            actual = sum((bool(mask[j]) for w in a['windows'] for mask in w['validity']))
            require(int(row['valid_bins']) == actual and int(row['total_bins']) == 100, 'Coverage count mismatch')
            require(math.isclose(float(row['valid_fraction']), actual / 100, abs_tol=1e-12), 'Coverage fraction mismatch')
            key = (r['split'], r['label'], feature)
            prior = totals.get(key, (0, 0))
            totals[key] = (prior[0] + actual, prior[1] + 100)
    require(summary['phase'] == 'full', 'Full-cohort missingness summary required')
    require(len(summary['by_class']) == 32, 'Incomplete class-wise missingness summary')
    seen = set()
    for row in summary['by_class']:
        key = (row['split'], row['feature'])
        require(key not in seen, 'Duplicate class summary')
        seen.add(key)
        for label in (0, 1):
            (valid, total) = totals[row['split'], label, row['feature']]
            require(math.isclose(row['class_valid_fraction'][str(label)], valid / total, abs_tol=1e-12), 'Class missingness mismatch')
        fractions = row['class_valid_fraction']
        require(math.isclose(row['scripted_minus_nonscripted'], fractions['1'] - fractions['0'], abs_tol=1e-12), 'Missingness difference mismatch')
    for group in (NEW_FEATURES[:4], NEW_FEATURES[4:10], NEW_FEATURES[10:]):
        require(any((totals['train', label, feature][0] > 0 for label in (0, 1) for feature in group)), 'Entire added behavioral group unobserved in training')
    return dict(recordings=len(expected), feature_rows=len(index), class_summaries=len(seen), class_dependent_missingness='Measured and cross-checked; no unregistered exclusion threshold applied')

def run():
    require_compute()
    torch.set_num_threads(2)
    from preflight import verify_static
    verify_static()
    payload = load_original()
    records = payload['records']
    artifacts = motion_artifacts(records)
    require(len(records) == 180 and len(artifacts) == 167, 'Incomplete registered cohort')
    train = [r for r in records if r['split'] == 'train']
    val = [r for r in records if r['split'] == 'validation']
    require(len(train) == 160 and len(val) == 20, 'Registered partitions changed')
    require(sum((bool(r['selected']) for r in train)) == 149 and sum((bool(r['selected']) for r in val)) == 18, 'Eligible partitions changed')
    require(not {r['subject'] for r in train} & {r['subject'] for r in val}, 'Subject overlap')
    normal = load(HERE / 'motion_normalizer.json')
    recomputed = fit_motion(train, artifacts)
    require(normal['features'] == list(NEW_FEATURES), 'Normalization feature order')
    for key in ('training_only', 'fit_recordings', 'fit_subjects', 'feature_hashes', 'original_cache_sha256', 'features_with_training_observations'):
        require(normal[key] == recomputed[key], 'Training-only normalization binding differs: ' + key)
    for key in ('mean', 'scale'):
        require(len(normal[key]) == 16 and all((math.isfinite(x) for x in normal[key])), 'Nonfinite normalization state')
        require(all((math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for (a, b) in zip(normal[key], recomputed[key]))), 'Normalization cannot be reproduced from training alone')
    require(all((x > 0 for x in normal['scale'])), 'Nonpositive normalization scale')
    require(sha(HERE / 'original_normalizer.json') == sha(ROOT / 'stage8n_pooled_training_v1/verification_v1/POOLED_NORMALIZATION.json'), 'Original normalization changed')
    for start in range(0, len(records), 8):
        rr = records[start:start + 8]
        (a, ya) = batch(rr, {}, None, False)
        (b, yb) = batch(rr, artifacts, normal, True)
        verify_tensors(a, b, ya, yb)
    with (HERE / 'FEATURE_QUALITY.csv').open() as f:
        quality = list(csv.DictReader(f))
    summary = load(HERE / 'FEATURE_VALIDITY_SUMMARY.json')
    coverage = coverage_checks(records, artifacts, quality, summary)
    previous = load(HERE / 'submission/PREVIOUSLY_UNPROBED.json')
    for name in previous:
        require(name in artifacts, 'Previously unprobed video missing')
        rate = artifacts[name]['media']['native_avg_fps']
        require(math.isfinite(rate) and rate > 0, 'Previously unprobed video FPS unavailable')
    with (HERE / 'NATIVE_FPS_SUMMARY.csv').open() as f:
        fps = list(csv.DictReader(f))
    require(len(fps) == 180 and all((r['native_avg_fps'] for r in fps)), 'Full native FPS coverage required')
    by_name = {r['recording']: r for r in fps}
    for (name, a) in artifacts.items():
        require(by_name[name]['status'] == 'FULL_EXTRACTION_NATIVE_PROBE', 'Full extraction probe not recorded')
        require(math.isclose(float(by_name[name]['native_avg_fps']), a['media']['native_avg_fps'], rel_tol=1e-12), 'FPS artifact mismatch')
    rates = [float(r['native_avg_fps']) for r in fps]
    save(HERE / 'NATIVE_FPS_DISTRIBUTION.json', dict(registered=180, probe_verified=180, unknown=0, actual_pts_verified_recordings=167, minimum=min(rates), maximum=max(rates), below25=sum((v < 25 for v in rates)), from25_to30=sum((25 <= v <= 30 for v in rates)), above30_capped=sum((v > 30 for v in rates)), previously_unprobed_checked=previous, limitations='Average container FPS is not constant PTS spacing. Native low-FPS observations are retained without interpolation; no verified blink-event claim.'))
    report = dict(status='PASS', registered_recordings=180, eligible_training=149, eligible_validation=18, validation_abstentions=2, normalized_recordings_checked=180, finite_tensors=True, matched_cohorts=True, original_19_channel_prefix='BITWISE_EQUAL', selected_windows='EXACT_MATCH', subject_disjoint=True, normalization='REPRODUCED_FROM_TRAINING_ONLY', coverage=coverage, previously_unprobed_checked=previous, input_sha256={name: sha(HERE / name) for name in ['PREPARATION_SEAL.json', 'original_records.json.gz', 'original_normalizer.json', 'motion_normalizer.json', 'FEATURE_QUALITY.csv', 'FEATURE_VALIDITY_SUMMARY.json', 'NATIVE_FPS_SUMMARY.csv']}, feature_sha256={name: sha(HERE / 'features' / (Path(name).stem + '.json.gz')) for name in artifacts}, classifier_forward_or_training_performed=False)
    save(HERE / 'FULL_COHORT_VERIFICATION.json', report)
    print(__import__('json').dumps(report, indent=2), flush=True)
if __name__ == '__main__':
    run()
