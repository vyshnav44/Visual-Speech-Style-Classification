from research._paths import resolve as _ccv2_path
"""New raw-only batch wrapper; old load_pilot() and its guards remain unchanged."""
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import batch_io as bio
import common as c

def assemble(eyes, heads, eye_windows, head_windows, manifest, splits, fingerprints=()):
    return c.sequences._assemble(eyes, heads, eye_windows, head_windows, manifest, splits, fingerprints)

def load_batch(directory):
    from validate_batch import validate_directory
    (_, selection, manifest, splits) = bio.check_sources()
    return validate_directory(Path(directory), selection, manifest, splits, check_hashes=True)['data']

def save_raw_masks(directory, data):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    fields = ['sequence_index', 'position', 'support'] + ['value_' + f for f in c.sequences.FEATURES] + ['mask_' + f for f in c.sequences.FEATURES]

    def rows():
        for i in range(len(data.metadata)):
            for j in range(25):
                row = dict(sequence_index=i, position=j, support=bool(data.support_mask[i, j]))
                row.update({'value_' + f: data.values[i, j, k] for (k, f) in enumerate(c.sequences.FEATURES)})
                row.update({'mask_' + f: bool(data.feature_mask[i, j, k]) for (k, f) in enumerate(c.sequences.FEATURES)})
                yield row
    c.write_csv(directory / 'raw_masked_slots.csv', rows(), fields)
    with (directory / 'window_sidecars.jsonl').open('x') as f:
        for m in data.metadata:
            f.write(json.dumps(asdict(m), sort_keys=True, allow_nan=False) + '\n')
    statuses = [dict(view=view, **status) for view in c.sequences.VIEWS for status in data.statuses(view)]
    c.write_csv(directory / 'window_status.csv', statuses, list(statuses[0]))
    summary = dict(raw_values_shape=list(data.values.shape), mask_shape=list(data.feature_mask.shape), support_shape=list(data.support_mask.shape), observed=int(data.support_mask.sum()), padding=int((~data.support_mask).sum()), valid_per_feature=dict(zip(c.sequences.FEATURES, [int(v) for v in data.feature_mask.sum(axis=(0, 1))])), all_missing_windows={v: sum((s['all_missing'] for s in data.statuses(v))) for v in c.sequences.VIEWS}, partial_tails=sum((s['partial_tail'] for s in data.statuses())), normalization_fitted=False, normalized_tensors_exported=False, raw_slots='raw_masked_slots.csv; NaNs retained; numeric fields are not normalized', sidecars='window_sidecars.jsonl; labels, IDs and timestamps excluded from numeric feature channels')
    (directory / 'report.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    return summary

def check_raw_masks(directory, data):
    directory = Path(directory)
    with (directory / 'raw_masked_slots.csv').open(newline='') as f:
        reader = c.csv.DictReader(f)
        count = 0
        expected = ['sequence_index', 'position', 'support'] + ['value_' + f for f in c.sequences.FEATURES] + ['mask_' + f for f in c.sequences.FEATURES]
        if reader.fieldnames != expected:
            raise ValueError('Wrong saved raw-mask schema')
        for row in reader:
            (i, j) = divmod(count, 25)
            if i >= len(data.metadata) or int(row['sequence_index']) != i or int(row['position']) != j:
                raise ValueError('Duplicate/out-of-order raw slots')
            if c.sequences.boolean(row['support']) != data.support_mask[i, j]:
                raise ValueError('Support mask changed')
            for (k, name) in enumerate(c.sequences.FEATURES):
                if c.sequences.boolean(row['mask_' + name]) != data.feature_mask[i, j, k] or not c.equivalent(row['value_' + name], data.values[i, j, k]):
                    raise ValueError('Saved raw value/mask mismatch')
            count += 1
    if count != len(data.metadata) * 25:
        raise ValueError('Missing raw slots')
    sidecars = [json.loads(line) for line in (directory / 'window_sidecars.jsonl').read_text().splitlines()]
    if sidecars != [json.loads(json.dumps(asdict(m))) for m in data.metadata]:
        raise ValueError('Saved sidecar mismatch')
    (_, statuses) = bio.read_csv(directory / 'window_status.csv')
    expected = [dict(view=v, **s) for v in c.sequences.VIEWS for s in data.statuses(v)]
    c.compare_tables(statuses, expected)
    report = json.loads((directory / 'report.json').read_text())
    if report.get('normalization_fitted') is not False or report.get('normalized_tensors_exported') is not False:
        raise ValueError('Unexpected normalization/tensor export')
    for (field, shape) in [('raw_values_shape', data.values.shape), ('mask_shape', data.feature_mask.shape), ('support_shape', data.support_mask.shape)]:
        if report[field] != list(shape):
            raise ValueError('Raw report shape mismatch')
