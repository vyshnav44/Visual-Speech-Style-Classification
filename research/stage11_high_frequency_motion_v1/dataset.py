from research._paths import resolve as _ccv2_path
"""Identical fixed original channels and windows; appended mask-aware motion."""
from collections import Counter
from pathlib import Path
import math
from common import HERE, NEW_FEATURES, BASE_FEATURES, load, save, sha

def load_original():
    provenance = load(HERE / 'ORIGINAL_TENSOR_PROVENANCE.json')
    if sha(HERE / 'original_records.json.gz') != provenance['cache_sha256']:
        raise ValueError('Original cache changed')
    payload = load(HERE / 'original_records.json.gz')
    train = {r['subject'] for r in payload['records'] if r['split'] == 'train'}
    val = {r['subject'] for r in payload['records'] if r['split'] == 'validation'}
    if train & val:
        raise ValueError('Subject leakage')
    registration = {r['recording']: r for r in load(HERE / 'REGISTRATION.json')['records']}
    for r in payload['records']:
        ref = registration[r['recording']]
        if r['selected'] != ref['fixed_window_indices']:
            raise ValueError('Original window mismatch')
        if (r['subject'], r['split'], r['label']) != (ref['subject'], ref['split'], ref['label']):
            raise ValueError('Identity mismatch')
    return payload

def motion_artifacts(records, folder=None):
    from common import implementation_hash
    folder = Path(folder or HERE / 'features')
    result = {}
    for r in records:
        if not r['selected']:
            continue
        stem = Path(r['recording']).stem
        path = folder / (stem + '.json.gz')
        marker = load(folder / (stem + '.COMPLETE.json'))
        if marker['artifact_sha256'] != sha(path):
            raise ValueError('Motion artifact hash mismatch')
        if marker['registration_sha256'] != sha(HERE / 'REGISTRATION.json') or marker['implementation_sha256'] != implementation_hash():
            raise ValueError('Extraction/code/registration provenance mismatch')
        a = load(path)
        if any((a[k] != r[k] for k in ('recording', 'subject', 'split', 'language', 'label'))):
            raise ValueError('Motion recording identity/split mismatch')
        if a['pilot'] or a['features'] != list(NEW_FEATURES):
            raise ValueError('Full-cohort feature contract required')
        if [w['window_index'] for w in a['windows']] != r['selected']:
            raise ValueError('Selected window mismatch')
        result[r['recording']] = a
    return result

def fit_motion(records, artifacts):
    if not records or any((r['split'] != 'train' for r in records)):
        raise PermissionError('Training-only normalization')
    eligible = [r for r in records if r['selected']]
    cells = Counter(((r['language'], r['label']) for r in eligible))
    means = [0.0] * 16
    total = [0.0] * 16
    observed = []
    for r in eligible:
        a = artifacts[r['recording']]
        if a['split'] != 'train' or a['subject'] != r['subject']:
            raise PermissionError('Normalizer identity/split')
        weight = 1 / (len(cells) * cells[r['language'], r['label']])
        columns = [[] for _ in range(16)]
        for w in a['windows']:
            for (vals, masks) in zip(w['values'], w['validity']):
                for j in range(16):
                    if masks[j]:
                        if not math.isfinite(vals[j]):
                            raise ValueError('Nonfinite normalizer input')
                        columns[j].append(vals[j])
        observed.append((columns, weight))
        for (j, column) in enumerate(columns):
            if column:
                means[j] += weight * sum(column) / len(column)
                total[j] += weight
    means = [value / weight if weight else 0.0 for (value, weight) in zip(means, total)]
    variances = [0.0] * 16
    for (columns, weight) in observed:
        for (j, column) in enumerate(columns):
            if column:
                variances[j] += weight * sum(((v - means[j]) ** 2 for v in column)) / len(column)
    scale = [math.sqrt(v / w) if w and v / w > 1e-16 else 1.0 for (v, w) in zip(variances, total)]
    return dict(features=list(NEW_FEATURES), mean=means, scale=scale, features_with_training_observations=[bool(x) for x in total], fit_recordings=sorted((r['recording'] for r in eligible)), fit_subjects=sorted({r['subject'] for r in eligible}), training_only=True, original_cache_sha256=sha(HERE / 'original_records.json.gz'), feature_hashes={r['recording']: sha(HERE / 'features' / (Path(r['recording']).stem + '.json.gz')) for r in eligible if (HERE / 'features' / (Path(r['recording']).stem + '.json.gz')).exists()})

def batch(records, artifacts, state, enhanced):
    import torch
    original = load(HERE / 'original_normalizer.json')
    if original['features'] != list(BASE_FEATURES):
        raise ValueError('Original normalization feature order')
    count = len(records)
    base = torch.zeros(count, 4, 25, 19, dtype=torch.float32)
    extra = torch.zeros(count, 4, 25, 32, dtype=torch.float32)
    for (n, r) in enumerate(records):
        if not r['selected']:
            continue
        if len(r['selected']) != 4:
            raise ValueError('Four original windows required')
        vals = torch.tensor(r['values'], dtype=torch.float32)
        valid = torch.tensor(r['validity'], dtype=torch.bool)
        support = torch.tensor(r['support'], dtype=torch.bool)
        if vals.shape != (4, 25, 9) or support.shape != (4, 25):
            raise ValueError('Base tensor dimensions')
        clean = vals.masked_fill(~valid, 0)
        norm = ((clean - torch.tensor(original['mean'])) / torch.tensor(original['scale'])).masked_fill(~valid, 0)
        base[n] = torch.cat((norm, valid.float(), support[..., None].float()), -1)
        if enhanced:
            a = artifacts[r['recording']]
            if a['features'] != list(NEW_FEATURES) or [w['window_index'] for w in a['windows']] != r['selected']:
                raise ValueError('Motion feature/window ordering')
            vals = torch.tensor([w['values'] for w in a['windows']], dtype=torch.float32)
            mask = torch.tensor([w['validity'] for w in a['windows']], dtype=torch.bool)
            if vals.shape != (4, 25, 16) or mask.shape != vals.shape:
                raise ValueError('Motion tensor dimensions')
            if (mask & ~support[..., None]).any() or not torch.isfinite(vals[mask]).all():
                raise ValueError('Motion validity/support')
            if state['features'] != list(NEW_FEATURES):
                raise ValueError('Motion normalization ordering')
            normalized = ((vals.masked_fill(~mask, 0) - torch.tensor(state['mean'])) / torch.tensor(state['scale'])).masked_fill(~mask, 0)
            extra[n] = torch.cat((normalized, mask.float()), -1)
    x = torch.cat((base, extra), -1) if enhanced else base
    if not torch.isfinite(x).all():
        raise ValueError('Nonfinite model inputs')
    return (x, torch.tensor([r['label'] for r in records], dtype=torch.float32))
