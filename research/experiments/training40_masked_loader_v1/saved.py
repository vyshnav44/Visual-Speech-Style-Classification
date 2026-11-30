from research._paths import resolve as _ccv2_path
"""Read only the pinned compact archive; verify then reuse frozen table assembly.

No media access, extraction, detector, head-pose fitting or normalizer fitting.
"""
from dataclasses import asdict
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
import types
import numpy as np
from .core import FEATURES, RawDataset, Window, require
HERE = Path(__file__).resolve().parent
ARCHIVE_SHA256 = 'e3dd88d29e6f0912326dcd7985547fb7c215a0dc2f62b036b9e84e70235d1504'
PILOT = dict(eye='pilot/features_5fps/eye_features_v2.csv', head='pilot/head_pose_v2_experiment_v1/pilot_001/C/frames.csv', eye_windows='pilot/temporal_features_5fps/pilot_v2_temporal_v1/windows.csv', head_windows='pilot/head_pose_v2_experiment_v1/pilot_001/C/windows.csv')
BATCH = dict(eye='eye_v2/frames.csv', head='head_pose_C_v1/frames.csv', eye_windows='temporal_eye_v1/windows.csv', head_windows='head_pose_C_v1/windows.csv')
SEQUENCE = ('raw_masked_slots.csv', 'window_sidecars.jsonl', 'window_status.csv', 'report.json')

def sha(data):
    return hashlib.sha256(data).hexdigest()

def seal_entries(text):
    entries = {}
    for line in text.splitlines():
        (h, n) = line.split('  ', 1)
        require(len(h) == 64 and all((c in '0123456789abcdef' for c in h)) and (n not in entries), 'Invalid checksum manifest')
        require(not PurePosixPath(n).is_absolute() and '..' not in PurePosixPath(n).parts, 'Unsafe checksum path')
        entries[n] = h
    return entries

def verify_implementation():
    entries = seal_entries((HERE / 'IMPLEMENTATION_SHA256SUMS').read_text())
    expected = {p.name for p in HERE.iterdir() if p.is_file() and p.suffix in ('.py',)} | {'sources.json', 'HISTORICAL_BASELINE.json', 'README.md'}
    require(set(entries) == expected, 'Implementation seal inventory mismatch')
    for (n, h) in entries.items():
        require(Path(n).name == n and (not (HERE / n).is_symlink()) and (sha((HERE / n).read_bytes()) == h), 'Loader implementation checksum mismatch: ' + n)
    return entries

def csv_rows(data):
    rd = csv.DictReader(io.StringIO(data.decode('utf-8'), newline=''))
    rows = list(rd)
    require(rd.fieldnames and len(rd.fieldnames) == len(set(rd.fieldnames)), 'Duplicate CSV columns')
    require(all((None not in r and all((v is not None for v in r.values())) for r in rows)), 'Malformed CSV row')
    return (rd.fieldnames, rows)

def wanted():
    names = {'SHA256SUMS', 'project/experiments/pilot_sequence_loader_v1/loader.py', 'project/experiments/pilot_sequence_loader_v1/sources.json', 'project/indonesian_paired_manifest.csv', 'project/indonesian_subject_splits.csv', 'project/campaign_status/status.json', 'project/pilot/audits/pilot_sequence_loader_v1/validation.json'}
    names.update(('project/' + n for n in PILOT.values()))
    for i in range(1, 11):
        root = f'results/batch_{i:03}/'
        names.update((root + n for n in BATCH.values()))
        names.update((root + 'sequence_validation/' + n for n in SEQUENCE))
        names.update([root + 'provenance.json', root + 'validation/report.md'])
    return names

def read_verified_archive(path, expected_hash=ARCHIVE_SHA256):
    path = Path(path)
    require(path.is_file() and (not any((p.is_symlink() for p in (path, *path.parents)))), 'Unsafe archive path')
    kept = {}
    observed = {}
    need = wanted()
    with path.open('rb') as f:
        before = (path.stat().st_ino, path.stat().st_size, path.stat().st_mtime_ns)
        h = hashlib.sha256()
        for b in iter(lambda : f.read(2 ** 20), b''):
            h.update(b)
        require(h.hexdigest() == expected_hash, 'Archive checksum mismatch')
        f.seek(0)
        with tarfile.open(fileobj=f, mode='r|gz') as t:
            for member in t:
                n = member.name
                p = PurePosixPath(n)
                require(member.isfile() and (not p.is_absolute()) and ('..' not in p.parts) and ('\\' not in n) and (str(p) == n) and (n not in observed), 'Unsafe/duplicate archive member')
                require(p.suffix.lower() not in ('.jpg', '.jpeg', '.mp4', '.zip'), 'Unexpected media in compact archive')
                stream = t.extractfile(member)
                digest = hashlib.sha256()
                parts = []
                for b in iter(lambda : stream.read(2 ** 20), b''):
                    digest.update(b)
                    if n in need:
                        parts.append(b)
                observed[n] = digest.hexdigest()
                if n in need:
                    kept[n] = b''.join(parts)
        require(before == (path.stat().st_ino, path.stat().st_size, path.stat().st_mtime_ns), 'Archive changed during read')
    require(need <= set(kept), 'Missing saved sidecar or required scientific artifact: ' + str(need - set(kept)))
    expected = seal_entries(kept['SHA256SUMS'].decode())
    require({n: h for (n, h) in observed.items() if n != 'SHA256SUMS'} == expected, 'Archive member checksum/inventory mismatch')
    return (kept, dict(archive_sha256=expected_hash, verified_members=len(observed), required_members=len(need), raw_media_accessed=False))

def frozen_sequences(blobs):
    name = '_ccv2_training40_frozen_sequences_v1'
    module = types.ModuleType(name)
    module.__file__ = str(HERE / 'archive_frozen_loader.py')
    sys.modules[name] = module
    exec(compile(blobs['project/experiments/pilot_sequence_loader_v1/loader.py'], module.__file__, 'exec'), module.__dict__)
    require(tuple(module.FEATURES) == FEATURES, 'Frozen feature order mismatch')
    return module

def check_saved_sequence(blobs, root, data):
    (names, rows) = csv_rows(blobs[root + 'sequence_validation/raw_masked_slots.csv'])
    require(names == ['sequence_index', 'position', 'support'] + ['value_' + f for f in FEATURES] + ['mask_' + f for f in FEATURES], 'Saved feature order mismatch')
    require(len(rows) == len(data.metadata) * 25, 'Saved slot count mismatch')
    for (count, row) in enumerate(rows):
        (i, j) = divmod(count, 25)
        require(row['sequence_index'] == str(i) and row['position'] == str(j), 'Duplicate/out-of-order saved slots')
        require(row['support'] in ('True', 'False') and (row['support'] == 'True') == bool(data.support_mask[i, j]), 'Saved support mismatch')
        for (k, f) in enumerate(FEATURES):
            require(row['mask_' + f] in ('True', 'False') and (row['mask_' + f] == 'True') == bool(data.feature_mask[i, j, k]), 'Saved mask mismatch')
            v = float(row['value_' + f])
            e = data.values[i, j, k]
            require(np.isnan(v) and np.isnan(e) or v == e, 'Saved numerical feature mismatch')
    sidecars = [json.loads(line) for line in blobs[root + 'sequence_validation/window_sidecars.jsonl'].decode().splitlines()]
    require(sidecars == json.loads(json.dumps([asdict(m) for m in data.metadata])), 'Saved sidecar mismatch')
    (_, statuses) = csv_rows(blobs[root + 'sequence_validation/window_status.csv'])
    expected = [dict(view=v, **s) for v in ('eye', 'head', 'combined') for s in data.statuses(v)]
    require(statuses == [{k: str(v) for (k, v) in r.items()} for r in expected], 'Saved window-status mismatch')
    report = json.loads(blobs[root + 'sequence_validation/report.json'])
    require(report['raw_values_shape'] == list(data.values.shape) and report['mask_shape'] == list(data.feature_mask.shape) and (report['support_shape'] == list(data.support_mask.shape)), 'Saved shape report mismatch')
    require(report['observed'] == int(data.support_mask.sum()) and report['padding'] == int((~data.support_mask).sum()), 'Saved support counts mismatch')
    require(report['valid_per_feature'] == dict(zip(FEATURES, map(int, data.feature_mask.sum(axis=(0, 1))))), 'Saved per-feature counts mismatch')
    require(report['all_missing_windows'] == {v: sum((s['all_missing'] for s in data.statuses(v))) for v in ('eye', 'head', 'combined')}, 'Saved all-missing count mismatch')
    require(report['partial_tails'] == sum((s['partial_tail'] for s in data.statuses())), 'Saved partial-tail count mismatch')
    require(report['normalization_fitted'] is False and report['normalized_tensors_exported'] is False, 'Unexpected normalization')

def recording_flags(data):
    flags = {}
    for video in sorted({w.video_name for w in data.metadata}):
        inds = [i for (i, w) in enumerate(data.metadata) if w.video_name == video]
        n = sum((int(data.support_mask[i].sum()) for i in inds))
        counts = dict(face=sum((sum((x is True for x in data.metadata[i].detected)) for i in inds)), eye=sum((int(data.feature_mask[i, :, :6].all(axis=1).sum()) for i in inds)), head_C=sum((int(data.feature_mask[i, :, 6:].all(axis=1).sum()) for i in inds)), complete_nine=sum((int(data.feature_mask[i].all(axis=1).sum()) for i in inds)))
        flags[video] = tuple((k + '_below_90_percent' for (k, v) in counts.items() if v / n < 0.9))
    return flags

def validate_complete_inventory(data, paired, expected):
    train = {s for (s, t) in data.registry if t == 'train'}
    wanted_records = {r['video_name']: (r['subject_id'], r['condition']) for r in paired if r['split'] == 'train'}
    seen = {w.video_name: (w.subject_id, w.condition) for w in data.metadata}
    require(seen == wanted_records and {w.subject_id for w in data.metadata} == train, 'Training inventory omissions or unexpected recordings')
    pairs = [(s, c) for (s, c) in seen.values()]
    require(len(pairs) == len(set(pairs)) == 80, 'Duplicate/missing subject-condition recording')
    actual = dict(subjects=len(train), recordings=len(seen), frames=int(data.support_mask.sum()), windows=len(data), complete_nine_frames=int(data.feature_mask.all(axis=2).sum()), all_missing_windows=int((~data.feature_mask.any(axis=(1, 2))).sum()))
    require(actual == expected, 'Stage 6E inventory mismatch: ' + str(actual))
    return actual

def load_training40(archive_path=None):
    """Return (immutable RawDataset, verification evidence), retaining ALL windows."""
    verify_implementation()
    spec = json.loads((HERE / 'sources.json').read_text())
    require(tuple(spec['features']) == FEATURES and spec['archive_sha256'] == ARCHIVE_SHA256, 'Loader source specification changed')
    (blobs, evidence) = read_verified_archive(archive_path or spec['archive_path'])
    for (n, h) in spec['pinned_members'].items():
        require(sha(blobs[n]) == h, 'Pinned member mismatch: ' + n)
    frozen = frozen_sequences(blobs)
    (_, registry) = csv_rows(blobs['project/indonesian_subject_splits.csv'])
    (_, paired) = csv_rows(blobs['project/indonesian_paired_manifest.csv'])
    splits = {r['subject_id']: r['split'] for r in registry}
    require(len(splits) == len(registry) == 60 and [list(splits.values()).count(s) for s in ('train', 'validation', 'test')] == [40, 10, 10], 'Frozen registry duplicates/counts')
    require(len(paired) == len({r['video_name'] for r in paired}) == 120 and len({(r['subject_id'], r['condition']) for r in paired}) == 120, 'Paired recording duplicates')
    campaign = json.loads(blobs['project/campaign_status/status.json'])
    require(campaign['status'] == 'PASS' and all((v['status'] == 'PASS' for v in campaign['batches'].values())), 'Campaign validation not PASS')
    values = []
    masks = []
    supports = []
    metadata = []
    parity = {}
    seen_subjects = set()
    for bid in ['pilot'] + [f'batch_{i:03}' for i in range(1, 11)]:
        root = 'project/' if bid == 'pilot' else f'results/{bid}/'
        tables = {k: csv_rows(blobs[root + n])[1] for (k, n) in (PILOT if bid == 'pilot' else BATCH).items()}
        data = frozen._assemble(tables['eye'], tables['head'], tables['eye_windows'], tables['head_windows'], paired, registry)
        subjects = {w.subject_id for w in data.metadata}
        require(not subjects & seen_subjects, 'Subject duplicated across preprocessing batches')
        seen_subjects |= subjects
        if bid != 'pilot':
            check_saved_sequence(blobs, root, data)
            require(b'PASS' in blobs[root + 'validation/report.md'], 'Missing structural validation PASS')
            provenance = json.loads(blobs[root + 'provenance.json'])
            require(provenance.get('normalization_fitted') is False, 'Historical batch unexpectedly normalized')
            selected = {r['video_name'] for r in provenance['selection']}
            require(selected == {w.video_name for w in data.metadata}, 'Provenance selection mismatch')
        else:
            spec_p = json.loads(blobs['project/experiments/pilot_sequence_loader_v1/sources.json'])
            for (key, path) in PILOT.items():
                require(sha(blobs['project/' + path]) == spec_p['sources'][key]['sha256'], 'Pilot historical source mismatch')
            require(len(data.metadata) == 89 and int(data.support_mask.sum()) == 2146, 'Pilot count mismatch')
        qc = recording_flags(data)
        for w in data.metadata:
            metadata.append(Window(batch_id=bid, **{name: getattr(w, name) for name in w.__dataclass_fields__}, recording_qc_flags=qc[w.video_name]))
        if bid in campaign['batches']:
            q = campaign['batches'][bid]['evidence']['qc']['recordings']
            require(set(q) == set(qc) and all((tuple(q[n]['review_flags']) == qc[n] for n in q)), 'Campaign QC flag mismatch')
        parity[bid] = dict(windows=len(data.metadata), observed_frames=int(data.support_mask.sum()), comparison='saved raw values/masks/support/sidecars/statuses and frozen table assembly' if bid != 'pilot' else 'hash-pinned saved tables through unchanged frozen assembler')
        values.append(data.values)
        masks.append(data.feature_mask)
        supports.append(data.support_mask)
    raw = RawDataset(np.concatenate(values), np.concatenate(masks), np.concatenate(supports), tuple(metadata), tuple(sorted(splits.items())), ARCHIVE_SHA256)
    actual = validate_complete_inventory(raw, paired, spec['expected'])
    evidence.update(inventory=actual, scientific_parity=parity, normalization_fitted=False, pilot_persisted_raw_sidecars_available=False, pilot_sidecars_reconstructed_by_unchanged_frozen_assembler=True)
    return (raw, evidence)
