from research._paths import resolve as _ccv2_path
"""Training-only adapter over the unchanged, sealed Indonesian saved-feature loader."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'stage8l_real_training_v1'))
import torch
from data import Recording, FEATURES, WindowPolicy, validate
from experiments.training40_masked_loader_v1.saved import load_training40

def load():
    (raw, evidence) = load_training40()
    assert tuple(FEATURES) == tuple(raw.feature_order)
    registry = dict(raw.registry)
    with (ROOT / 'indonesian_subject_splits.csv').open() as f:
        assert registry == {r['subject_id']: r['split'] for r in csv.DictReader(f)}
    with (ROOT / 'indonesian_paired_manifest.csv').open() as f:
        metadata = {r['video_name']: r for r in csv.DictReader(f) if r['split'] == 'train'}
    grouped = defaultdict(list)
    for (i, w) in enumerate(raw.metadata):
        assert registry[w.subject_id] == 'train'
        grouped[w.video_name].append(i)
    assert set(grouped) == set(metadata)
    records = []
    for (name, indices) in sorted(grouped.items()):
        indices.sort(key=lambda i: raw.metadata[i].window_index)
        m = metadata[name]
        records.append(Recording(m['subject_id'], name, 'indonesian', 'train', int(m['condition'] == 'scripted'), float(m['duration_sec']), torch.tensor(raw.values[indices].copy(), dtype=torch.float32), torch.tensor(raw.feature_mask[indices].copy(), dtype=torch.bool), torch.tensor(raw.support_mask[indices].copy(), dtype=torch.bool), tuple((raw.metadata[i].window_index for i in indices)), 'ccv2:verified:' + raw.source_digest))
    validate(records, registry, 'train')
    return (records, registry, evidence)

def main():
    (records, registry, evidence) = load()
    policy = WindowPolicy()
    rows = []
    for r in records:
        candidates = policy.eligible(r)
        rows.append(dict(subject_id=r.subject, video_name=r.recording, condition='scripted' if r.label else 'nonscripted', split=r.split, raw_windows=len(r.values), eligible_windows=len(candidates), independently_eligible=len(candidates) >= 4, eligible_window_indices=json.dumps([r.window_indices[i] for i in candidates]), fixed_evaluation_window_indices=json.dumps([r.window_indices[i] for i in policy.select(r)])))
    usable = [r for r in rows if r['independently_eligible']]
    people = Counter((r['subject_id'] for r in usable))
    result = dict(status='VERIFIED_TRAINING_ONLY', verification=evidence, registered_subjects=40, registered_recordings=len(rows), raw_windows=sum((r['raw_windows'] for r in rows)), eligible_windows=sum((r['eligible_windows'] for r in rows)), eligible_windows_in_eligible_recordings=sum((r['eligible_windows'] for r in usable)), independently_eligible_recordings=len(usable), eligible_class_counts=dict(Counter((r['condition'] for r in usable))), subjects_with_eligible_recordings=len(people), subjects_with_both=sum((n == 2 for n in people.values())), subjects_with_one=sum((n == 1 for n in people.values())), subjects_with_none=sorted((s for (s, split) in registry.items() if split == 'train' and s not in people)), ineligible_recordings=[r for r in rows if not r['independently_eligible']], heldout_payloads_loaded=False, normalization_fitted=False, optimizer_updates=0, source_sha256=records[0].source.removeprefix('ccv2:verified:'), representation=list(FEATURES) + ['mask_' + f for f in FEATURES] + ['support'])
    with (HERE / 'INDONESIAN_TRAIN_INVENTORY.csv').open('x') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (HERE / 'INDONESIAN_SUMMARY.json').open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps({k: v for (k, v) in result.items() if k != 'verification'}, indent=2))
if __name__ == '__main__':
    main()
